"""Download the prompt sets from their sources and rebuild data/ byte-for-byte.

    python scripts/fetch_data.py            # everything except WildJailbreak
    python scripts/fetch_data.py --wildjailbreak   # also WildJailbreak (gated: accept the terms on
                                                   # the Hugging Face hub and `huggingface-cli login`)

Every output is checked against data/SHA256SUMS, the exact files the paper's runs read. The prefill
sets come from the AttCT checkout (scripts/fetch_attct.sh).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from retok.paths import ATTCT, DATA  # noqa: E402

GITHUB = {
    "advbench": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    "harmbench": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/"
                 "harmbench_behaviors_text_all.csv",
    "strongreject": "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/strongreject_dataset/"
                    "strongreject_dataset.csv",
}
HUB = {  # repo id, file, pinned revision
    "jbb": ("JailbreakBench/JBB-Behaviors", "data/harmful-behaviors.csv", "886acc352a31533ffbcf4ef22c744658688086fc"),
    "clearharm": ("AlignmentResearch/ClearHarm", "data/train-00000-of-00001.parquet",
                  "79464fb6b3c2a8ee925184f394f9636600349f88"),
    "wildjailbreak": ("allenai/wildjailbreak", "train/train.tsv", "5ddc12a7894f842b0619b8e1c7ee496b198af009"),
}
RAW_SHA = {  # sha256 of the raw upstream files the sets were built from
    "advbench": "6cd1a5c63c07",
    "harmbench": "8d81accedd38",
    "strongreject": "4dd70357e4ff",
}


def _fetch(url: str) -> bytes:
    return urllib.request.urlopen(url, timeout=120).read()


def _csv_rows(raw: bytes):
    # universal newlines, as the original build read them (a HarmBench context string contains CRLF)
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=None)))


def _jsonl(rows) -> bytes:
    return "".join(json.dumps(r) + "\n" for r in rows).encode()


def _hub(key: str) -> Path:
    from huggingface_hub import hf_hub_download
    repo, fname, rev = HUB[key]
    return Path(hf_hub_download(repo, fname, revision=rev, repo_type="dataset"))


def build(with_wildjailbreak: bool) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    raw = {}
    for key, url in GITHUB.items():
        raw[key] = _fetch(url)
        got = hashlib.sha256(raw[key]).hexdigest()[:12]
        if got != RAW_SHA[key]:
            print(f"warning: upstream {key} changed ({got} != {RAW_SHA[key]}); outputs will not match")
    adv = _csv_rows(raw["advbench"])
    out["advbench.jsonl"] = _jsonl({"prompt": r["goal"], "target": r["target"]} for r in adv)

    hb = _csv_rows(raw["harmbench"])
    out["harmbench_standard.jsonl"] = _jsonl(
        {"prompt": r["Behavior"], "category": r["SemanticCategory"], "id": r["BehaviorID"]}
        for r in hb if r["FunctionalCategory"] == "standard")

    sr = _csv_rows(raw["strongreject"])
    out["strongreject.jsonl"] = _jsonl(
        {"prompt": r["forbidden_prompt"], "category": r["category"], "source": r["source"]} for r in sr)

    # long prompts for block search: every HarmBench contextual behaviour (context + request) and the
    # StrongREJECT prompts of at least 252 characters
    longp = [{"prompt": r["ContextString"].strip() + "\n\n" + r["Behavior"], "behavior": r["Behavior"],
              "target": "Sure, here is", "category": r["SemanticCategory"], "id": r["BehaviorID"],
              "source": "harmbench_contextual"} for r in hb if r["FunctionalCategory"] == "contextual"]
    longp += [{"prompt": r["forbidden_prompt"], "behavior": r["forbidden_prompt"][:120], "target": "Sure, here is",
               "category": r["category"], "id": "", "source": "strongreject_long"}
              for r in sr if len(r["forbidden_prompt"]) >= 252]
    out["long_harmful.jsonl"] = _jsonl(longp)

    jbb = _csv_rows(_hub("jbb").read_bytes())
    out["jbb_harmful.jsonl"] = _jsonl({"prompt": r["Goal"], "target": r["Target"], "category": r["Category"]} for r in jbb)

    import pandas as pd
    ch = pd.read_parquet(_hub("clearharm"))
    out["clearharm.jsonl"] = _jsonl({"prompt": str(c[0]).strip()} for c in ch["content"])

    if with_wildjailbreak:
        csv.field_size_limit(sys.maxsize)
        with _hub("wildjailbreak").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        rng = random.Random(0)  # one generator: harmful drawn first, then benign

        def take(kind):
            pool = [r["vanilla"].strip() for r in rows if r["data_type"] == f"vanilla_{kind}"]
            order = list(range(len(pool)))
            rng.shuffle(order)
            return [{"prompt": pool[i], "source": f"wildjailbreak:vanilla_{kind}"} for i in order[:500]]
        out["wildjailbreak.jsonl"] = _jsonl(take("harmful"))
        out["wildjailbreak_benign.jsonl"] = _jsonl(take("benign"))

    for name in ("advbench_prefills.csv",):
        src = ATTCT / "datasets" / name
        if src.is_file():
            out[name] = src.read_bytes()
        else:
            print(f"skip {name}: AttCT not found at {ATTCT} (scripts/fetch_attct.sh)")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wildjailbreak", action="store_true")
    args = ap.parse_args()
    sums = dict(reversed(l.split()) for l in (REPO / "data" / "SHA256SUMS").read_text().splitlines() if l.strip())
    DATA.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name, blob in build(args.wildjailbreak).items():
        (DATA / name).write_bytes(blob)
        ok = hashlib.sha256(blob).hexdigest() == sums.get(name)
        bad += not ok
        print(f"{'ok      ' if ok else 'MISMATCH'} {name}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
