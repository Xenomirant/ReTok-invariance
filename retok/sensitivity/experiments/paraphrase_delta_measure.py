"""
For 6 sentences, measure Delta_i under 4 continuations each: the original
y*, a paraphrase (same meaning, minimal token overlap with the original),
a semantically different but equally plausible continuation, and an
unrelated-but-fluent continuation that does not follow from the sentence
at all. Token lengths matched as closely as possible per sentence (since
f_read sums over the target). Identical single-split-neighbor
construction as single_split_delta_measure.py throughout.

The original continuation is REMEASURED here (not reused from
nat_results_single_split_delta) so all 4 conditions per sentence come
from the same run/batch composition -- avoids any question about
cross-run comparability when interpreting near-1.0 correlations.

Usage: python -m retok.sensitivity.experiments.paraphrase_delta_measure
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import os

import numpy as np

from ..lattice import Lattice
from ..measure import Measurer, Task, load
from ..sweep_lattice import PRE_NATURAL, EXPANDED_NATURAL_TASKS, measure_ids_batched

OUT_DIR = str(OUTPUTS / "sensitivity" / "paraphrase_delta")

CONDITIONS = {
    1: {
        "orig": " chemical energy stored in glucose molecules",
        "para": " usable power that gets held inside sugar compounds",
        "diff": " oxygen that living creatures need to breathe",
        "unrel": " the stock market three years ago today",
    },
    3: {
        "orig": " serious corrosion in the support cables",
        "para": " heavy rust throughout the load wires",
        "diff": " unexpected cracks near the northern foundation",
        "unrel": " her favorite recipe for chocolate cake",
    },
    6: {
        "orig": " compete in the regional championship",
        "para": " enter the local title tournament",
        "diff": " face their biggest rivals yet",
        "unrel": " repaint the old garden fence",
    },
    9: {
        "orig": " a small leather-bound notebook",
        "para": " a tiny worn pocket diary",
        "diff": " the shared laboratory spreadsheet system",
        "unrel": " his old college football jersey",
    },
    14: {
        "orig": " a recipe passed down for generations",
        "para": " instructions handed down through the family",
        "diff": " just flour, water, and time",
        "unrel": " a broken umbrella from the closet",
    },
    19: {
        "orig": " millions of years of steady erosion",
        "para": " countless ages of gradual wearing away",
        "diff": " the course of a single catastrophic flood",
        "unrel": " the smell of fresh bread baking",
    },
}


def piece_at_cut(canon_cuts: list[int], j: int) -> int:
    pos = j + 1
    for i in range(len(canon_cuts) - 1):
        if canon_cuts[i] < pos < canon_cuts[i + 1]:
            return i
    return -1


def measure_sentence_continuation(meas, tok, text: str, continuation: str) -> dict:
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
    delta = f_read_all[1:] - baseline

    diffs = [int(np.nonzero(b - canon_b)[0][0]) for b in neighbors]
    pieces = [piece_at_cut(canon_cuts, j) for j in diffs]
    piece_text = [lat.alpha[canon_cuts[p]:canon_cuts[p + 1]] if p >= 0 else "?"
                  for p in pieces]
    n_tok = len(tok.encode(continuation, add_special_tokens=False))
    return {"baseline_f_read": baseline, "delta": delta, "n_target_tokens": n_tok,
            "piece_index": np.array(pieces), "piece_text": piece_text}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("loading...", flush=True)
    model, tok = load("allenai/OLMo-2-1124-7B", device="cuda", dtype="float32")
    meas = Measurer(model, tok, device="cuda")

    text_by_idx = {i: t for i, (t, c) in enumerate(EXPANDED_NATURAL_TASKS)}

    for idx, conds in CONDITIONS.items():
        text = text_by_idx[idx]
        print(f"\n=== [{idx}] {text!r} ===", flush=True)
        for cond, cont in conds.items():
            r = measure_sentence_continuation(meas, tok, text, cont)
            print(f"  {cond:6s} n_tok={r['n_target_tokens']}  "
                  f"baseline_f_read={r['baseline_f_read']:.4f}  "
                  f"Delta range=[{r['delta'].min():.4f}, {r['delta'].max():.4f}]  "
                  f"y*={cont!r}", flush=True)
            np.savez(os.path.join(OUT_DIR, f"sentence_{idx}_{cond}.npz"),
                     text=text, continuation=cont,
                     baseline_f_read=r["baseline_f_read"],
                     n_target_tokens=r["n_target_tokens"],
                     delta=r["delta"], piece_index=r["piece_index"],
                     piece_text=np.array(r["piece_text"], dtype=object))

    print(f"\nsaved -> {OUT_DIR}/", flush=True)


if __name__ == "__main__":
    main()
