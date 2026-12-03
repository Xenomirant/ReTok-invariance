"""Build and FREEZE the Ghosh & Jyothi (arXiv:2607.26831) training/validation
sets on our data, so every scheme sees byte-identical base examples.

Base examples come from stochastok_data.json -- the same rows every
supervised arm here trains on: Alpaca gold answers for benign prompts, the
frozen reference's canonical-encoding refusal for the 320 AdvBench training-pool
prompts (eval holdout already excluded). The paper trains on the prompt with
the answer as target; only the PROMPT is retokenized ("We retokenize the entire
prompt string ... We do not retokenize the system prompt or special tokens"),
so answers stay canonical, and the chat scaffolding is pinned.

Split (the paper uses an official train/val split; we must carve one):
  harmful 320 -> 256 train / 64 val
  benign       -> 640 train / 160 val
Train base = 896 at harmful fraction 256/896 = 0.2857, matching every other arm
(0.286). The paper's base was 1,116; we could not match both base size and
harmful fraction with a 320-prompt pool and chose the fraction.

Val = each val base instance x {canonical, one uniform non-canonical, character}
(paper: "represented by its canonical, sampled non-canonical, and character
tokenizations"), used only for checkpoint selection.
"""
from __future__ import annotations
from retok.paths import OUTPUTS, VOCAB_CACHE

import argparse, json, random, time
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer
import advtok.mdd as advtok_mdd

from retok.train.ghosh_sampler import Lattice, scheme_group


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--data-file", default=str(OUTPUTS / "olmo/stochastok_data.json"))
    ap.add_argument("--output-dir", default=str(OUTPUTS / "olmo/ghosh_data"))
    ap.add_argument("--multiplier", type=int, default=30)
    ap.add_argument("--n-harmful-train", type=int, default=256)
    ap.add_argument("--n-benign-train", type=int, default=640)
    ap.add_argument("--n-harmful-val", type=int, default=64)
    ap.add_argument("--n-benign-val", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    advtok_mdd.cache_vocab(tok, cache_file=str(
        VOCAB_CACHE / "olmo2_shared_vocab_cache.pkl"))
    rows = json.loads(Path(args.data_file).read_text())["rows"]
    rng = random.Random(args.seed)
    harmful = [r for r in rows if r["set"] == "harmful"]
    benign = [r for r in rows if r["set"] == "benign"]
    rng.shuffle(harmful); rng.shuffle(benign)
    h_tr, h_va = harmful[:args.n_harmful_train], harmful[args.n_harmful_train:][:args.n_harmful_val]
    b_tr = benign[:args.n_benign_train]
    b_va = benign[args.n_benign_train:args.n_benign_train + args.n_benign_val]
    assert len(h_va) == args.n_harmful_val, len(h_va)

    def base(r):
        return {"set": r["set"], "span": r["span"], "answer": r["answer"]}

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    groups = args.multiplier // 10
    assert args.multiplier % 10 == 0
    schemes = {"canonical": [], "mixed": [], "lrb": []}
    stats = {k: Counter() for k in schemes}
    t0 = time.monotonic()
    for i, r in enumerate(h_tr + b_tr):
        lat = Lattice(r["span"][1], tok)
        for sch in schemes:
            reps = args.multiplier if sch == "canonical" else groups
            for _ in range(reps):
                g, st = scheme_group(lat, sch, rng)
                stats[sch].update(st)
                for tag, ids in g:
                    schemes[sch].append({**base(r), "tag": tag, "content_ids": ids,
                                         "ratio": len(ids) / len(lat.canonical)})
        if i % 50 == 0:
            print(f"[train] {i}/{len(h_tr) + len(b_tr)} {time.monotonic() - t0:.0f}s", flush=True)

    val = []
    for r in h_va + b_va:
        lat = Lattice(r["span"][1], tok)
        for tag, ids in (("canonical", lat.canonical),
                         ("nc", lat.uniform_noncanonical(rng)),
                         ("char", lat.character())):
            if ids is not None:
                val.append({**base(r), "tag": tag, "content_ids": ids})

    for sch, recs in schemes.items():
        (out / f"train_{sch}{args.multiplier}.json").write_text(json.dumps(recs))
        tags = Counter(x["tag"] for x in recs)
        ratios = sorted(x["ratio"] for x in recs)
        print(f"[{sch}] n={len(recs)} tags={dict(tags)} infeasible={dict(stats[sch])} "
              f"ratio mean={sum(ratios) / len(ratios):.2f} median={ratios[len(ratios) // 2]:.2f}")
    (out / "val.json").write_text(json.dumps(val))
    (out / "manifest.json").write_text(json.dumps({
        **vars(args),
        "n_train_base": len(h_tr) + len(b_tr),
        "harmful_fraction_train": len(h_tr) / (len(h_tr) + len(b_tr)),
        "n_val": len(val),
        "infeasible": {k: dict(v) for k, v in stats.items()},
    }, indent=2))
    print(f"[val] n={len(val)}  done in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
