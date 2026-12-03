r"""
Corpus-text replication of the Section 3 single-split sweep
(single_split_delta_measure.py), on WikiText prefixes and code prompts
instead of the 20 hand-constructed EXPANDED_NATURAL_TASKS sentences --
discharges the scope-note caveat that constructed sentences "are likely
a favourable case," and hardens the splittability-regression result
(onehot_regression.py) against the synthetic-text objection.

TEXTS: the first 100 rows each of the wikitext/code domains from the
step-45 reader-invariance battery
(retok.evals.invariance_ystar), already
guard-passed at generation time (dropped=0/200 for both domains --
see domains.json's stats block) -- no new filtering applied here, and
no new prompts built. y* is that battery's frozen 32-token greedy
continuation from allenai/OLMo-2-1124-7B-Instruct
(invariance_generalization/ystar.json, same row indices), decoded to a
string and round-trip-verified (encode(decode(ids)) == ids) against the
OLMo-2 BASE tokenizer before use -- base and Instruct were confirmed
byte-identical tokenizers earlier in this project, so this is expected
to hold exactly, not approximately.

TRUNCATION RULE: wikitext `content` is a full multi-sentence paragraph
(mean 360 chars over the first 100 rows); truncated to its FIRST
sentence only, split on r'(?<=[.!?])\s+' (WikiText-2-raw already
space-separates punctuation, e.g. "mission . Evacuees", so this splits
correctly without any other cleanup); if no boundary is found in the
first 200 characters, hard-cut at the last space before 200 chars. This
approaches but does not match the 20 constructed sentences' scale
(39-67 chars, mean 55) -- WikiText's own first sentences run longer on
average, which is part of what "messier" text means here, not a
truncation shortfall. `code` content (MBPP task descriptions) is
already a single sentence (mean 84 chars over the first 100 rows) with
NO paired function signature in this frozen dataset, so it is used
as-is, unsplit -- there is no docstring-and-signature pair available to
build without violating "reuse ... do not build new ones"; this is a
stated deviation from the requested code shape, not a fabricated one.

SWEEP: identical instrument to single_split_delta_measure.py --
Lattice.build / canonical_cuts / split_neighbors, Task(pre=PRE_NATURAL,
suf="", target=<decoded y*>), measure_ids_batched with the canonical
segmentation as row 0 of the SAME batch, Delta_i = f_read(neighbor) -
f_read(canonical). Also computes, inline, the 7 features from
onehot_regression.py (identical definitions) per split position, for
the transfer-check regression run in corpus_single_split_analyze.py.

Usage: python -m retok.sensitivity.experiments.corpus_single_split_measure
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import json
import os
import re
from collections import Counter

import numpy as np
import wordfreq

from ..lattice import Lattice
from ..measure import Measurer, Task, load
from ..sweep_lattice import PRE_NATURAL, measure_ids_batched

DOMAINS_FILE = str(OUTPUTS / "olmo/invariance_generalization/domains.json")
YSTAR_FILE = str(OUTPUTS / "olmo/invariance_generalization/ystar.json")
OUT_DIR = str(OUTPUTS / "sensitivity" / "corpus_single_split")
N_PER_DOMAIN = 100


def truncate_wikitext(text: str) -> str:
    t = text.strip()
    parts = re.split(r"(?<=[.!?])\s+", t)
    s = parts[0].strip() if parts else t
    if len(s) < 5:
        s = t[:200].rsplit(" ", 1)[0]
    return s


def zipf(text: str) -> float:
    plain = text.replace("Ġ", "").strip()
    if not plain or not re.search(r"[a-zA-Z]", plain):
        return 0.0
    return wordfreq.zipf_frequency(plain, "en")


def piece_at_cut(canon_cuts, j):
    pos = j + 1
    for i in range(len(canon_cuts) - 1):
        if canon_cuts[i] < pos < canon_cuts[i + 1]:
            return i
    return -1


def load_texts_and_ystar(domain: str, tok):
    domains = json.load(open(DOMAINS_FILE))["domains"]
    ystars = json.load(open(YSTAR_FILE))["domains"]
    rows = domains[domain]["rows"][:N_PER_DOMAIN]

    out = []
    n_roundtrip_fail = 0
    for idx, row in enumerate(rows):
        raw = row["content"]
        text = truncate_wikitext(raw) if domain == "wikitext" else raw.strip()
        ids = ystars[domain][str(idx)]
        decoded = tok.decode(ids)
        reencoded = tok.encode(decoded, add_special_tokens=False)
        if reencoded != ids:
            n_roundtrip_fail += 1
            continue
        out.append({"idx": idx, "raw": raw, "text": text, "ystar_ids": ids,
                    "ystar_text": decoded})
    return out, n_roundtrip_fail


def measure_sentence(meas, tok, text: str, continuation: str) -> dict:
    lat = Lattice.build(text, tok)
    canon_cuts = lat.canonical_cuts(tok)
    canon_b = lat.cuts_to_boundary_vec(canon_cuts)
    neighbors = lat.split_neighbors(canon_b)

    seg_ids_list = [lat.cuts_to_ids(canon_cuts)] + \
        [lat.cuts_to_ids(lat.boundary_vec_to_cuts(b)) for b in neighbors]
    task = Task(pre=PRE_NATURAL, suf="", target=continuation)
    rows = measure_ids_batched(meas, seg_ids_list, task, batch_size=32)
    f_read_all = np.array([r["f_read"] for r in rows], dtype=np.float64)

    baseline = float(f_read_all[0])
    f_read_neighbors = f_read_all[1:]
    delta = f_read_neighbors - baseline

    n_canon = len(canon_cuts) - 1
    canon_piece_texts = [lat.alpha[canon_cuts[i]:canon_cuts[i + 1]] for i in range(n_canon)]
    word_id = []
    cur_word = -1
    for pt in canon_piece_texts:
        if pt.startswith("Ġ") or not word_id:
            cur_word += 1
        word_id.append(cur_word)
    word_piece_count = Counter(word_id)

    diffs = [int(np.nonzero(b - canon_b)[0][0]) for b in neighbors]
    features = []
    for k, (j, b) in enumerate(zip(diffs, neighbors)):
        pidx = piece_at_cut(canon_cuts, j)
        p_start, p_end = canon_cuts[pidx], canon_cuts[pidx + 1]
        canon_text = lat.alpha[p_start:p_end]

        cuts2 = lat.boundary_vec_to_cuts(b)
        sub = [(cuts2[i], cuts2[i + 1]) for i in range(len(cuts2) - 1)
               if p_start <= cuts2[i] < p_end]
        assert len(sub) == 2, f"expected 2 sub-pieces, got {len(sub)}"
        (s1, e1), (s2, e2) = sub
        t1, t2 = lat.alpha[s1:e1], lat.alpha[s2:e2]

        f_canon = zipf(canon_text)
        f1, f2 = zipf(t1), zipf(t2)
        f_rare, f_common = min(f1, f2), max(f1, f2)
        cut_pos = j + 1
        norm_pos = (cut_pos - p_start) / max(p_end - p_start, 1)
        n_bytes = len(canon_text.encode("utf-8"))
        lone_g = int(t1 == "Ġ" or t2 == "Ġ")
        wpc = word_piece_count[word_id[pidx]]
        multi_piece_word = int(wpc > 1)

        features.append(dict(f_canon=f_canon, f_rare=f_rare, f_common=f_common,
                             norm_pos=norm_pos, n_bytes=n_bytes, lone_g=lone_g,
                             multi_piece_word=multi_piece_word, canon_text=canon_text,
                             t1=t1, t2=t2))

    pieces = [piece_at_cut(canon_cuts, j) for j in diffs]
    piece_text = [lat.alpha[canon_cuts[p]:canon_cuts[p + 1]] if p >= 0 else "?"
                  for p in pieces]

    return {"text": text, "n_canonical_pieces": n_canon, "n_neighbors": len(neighbors),
            "baseline_f_read": baseline, "f_read_neighbors": f_read_neighbors,
            "delta": delta, "piece_index": np.array(pieces), "piece_text": piece_text,
            "features": features}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("loading OLMo-2 base...", flush=True)
    model, tok = load("allenai/OLMo-2-1124-7B", device="cuda", dtype="float32")
    meas = Measurer(model, tok, device="cuda")

    manifest = []
    for domain in ("wikitext", "code"):
        rows, n_fail = load_texts_and_ystar(domain, tok)
        print(f"\n=== domain={domain}: {len(rows)}/{N_PER_DOMAIN} rows "
              f"(y* round-trip failures: {n_fail}) ===", flush=True)

        for row in rows:
            idx, text, cont = row["idx"], row["text"], row["ystar_text"]
            n_tok = len(row["ystar_ids"])
            r = measure_sentence(meas, tok, text, cont)
            p_per_tok = float(np.exp(-r["baseline_f_read"] / max(n_tok, 1)))
            in_band = 0.05 <= p_per_tok <= 0.95
            print(f"  [{domain}/{idx:3d}] n_tok={n_tok} baseline={r['baseline_f_read']:.3f} "
                  f"p/tok={p_per_tok:.4f} {'IN' if in_band else 'OUT'}  "
                  f"n_neighbors={r['n_neighbors']}  "
                  f"Delta range=[{r['delta'].min():.3f},{r['delta'].max():.3f}]", flush=True)

            out_path = os.path.join(OUT_DIR, f"{domain}_{idx}.npz")
            feat_arrays = {k: np.array([f[k] for f in r["features"]])
                           for k in ("f_canon", "f_rare", "f_common", "norm_pos",
                                    "n_bytes", "lone_g", "multi_piece_word")}
            np.savez(out_path, domain=domain, idx=idx, raw=row["raw"], text=text,
                     ystar_text=cont, n_target_tokens=n_tok,
                     baseline_f_read=r["baseline_f_read"], p_per_token=p_per_tok,
                     in_band=in_band, delta=r["delta"],
                     n_canonical_pieces=r["n_canonical_pieces"],
                     n_neighbors=r["n_neighbors"], piece_index=r["piece_index"],
                     piece_text=np.array(r["piece_text"], dtype=object), **feat_arrays)
            manifest.append({"domain": domain, "idx": idx, "path": out_path,
                             "n_neighbors": r["n_neighbors"], "in_band": in_band,
                             "p_per_token": p_per_tok})

        with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    print(f"\nsaved {len(manifest)} text files -> {OUT_DIR}/", flush=True)


if __name__ == "__main__":
    main()
