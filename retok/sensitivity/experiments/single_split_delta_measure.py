"""
Baseline-subtracted single-split cost, same setup/sentences as the
Section 3 sweep (single_split_fread_sweep.py), but explicitly
computing and saving the canonical baseline so every value is a genuine
difference:

    Delta_i = f_read(canonical with one split at position i) - f_read(canonical)

f_read(canonical) is ONE scalar per sentence, measured in the same
batched forward pass as its neighbors (canonical is index 0 of the batch)
so there is no cross-run inconsistency between baseline and neighbors.

Pure measurement: this script only measures and saves raw per-sentence
arrays (piece identity, Delta, the baseline scalar, and the raw
pre-subtraction f_read values for auditability). All aggregation,
quantiles, ratios, concentration, and shape analysis happens in the
separate single_split_delta_analyze.py, reading these files back from
disk -- so the raw distributions are inspectable independent of any
summary, and a bug in the analysis script can never touch the measured
data.

Usage: python -m retok.sensitivity.experiments.single_split_delta_measure
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import os

import numpy as np

from ..lattice import Lattice
from ..measure import Measurer, Task, load
from ..sweep_lattice import PRE_NATURAL, EXPANDED_NATURAL_TASKS, measure_ids_batched

OUT_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")


def piece_at_cut(canon_cuts: list[int], j: int) -> int:
    pos = j + 1
    for i in range(len(canon_cuts) - 1):
        if canon_cuts[i] < pos < canon_cuts[i + 1]:
            return i
    return -1


def measure_sentence(meas, tok, text: str, continuation: str) -> dict:
    lat = Lattice.build(text, tok)
    canon_cuts = lat.canonical_cuts(tok)
    canon_b = lat.cuts_to_boundary_vec(canon_cuts)
    neighbors = lat.split_neighbors(canon_b)

    # canonical (index 0) + every single-split neighbor, ONE batch
    seg_ids_list = [lat.cuts_to_ids(canon_cuts)] + \
        [lat.cuts_to_ids(lat.boundary_vec_to_cuts(b)) for b in neighbors]
    task = Task(pre=PRE_NATURAL, suf="", target=continuation)
    rows = measure_ids_batched(meas, seg_ids_list, task, batch_size=32)
    f_read_all = np.array([r["f_read"] for r in rows], dtype=np.float64)

    baseline = float(f_read_all[0])
    f_read_neighbors = f_read_all[1:]
    delta = f_read_neighbors - baseline

    diffs = [int(np.nonzero(b - canon_b)[0][0]) for b in neighbors]
    pieces = [piece_at_cut(canon_cuts, j) for j in diffs]
    piece_text = [lat.alpha[canon_cuts[p]:canon_cuts[p + 1]] if p >= 0 else "?"
                  for p in pieces]

    return {
        "text": text,
        "n_canonical_pieces": len(canon_cuts) - 1,
        "n_neighbors": len(neighbors),
        "baseline_f_read": baseline,
        "f_read_neighbors": f_read_neighbors,
        "delta": delta,
        "piece_index": np.array(pieces),
        "piece_text": piece_text,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("loading...", flush=True)
    model, tok = load("allenai/OLMo-2-1124-7B", device="cuda", dtype="float32")
    meas = Measurer(model, tok, device="cuda")

    manifest = []
    for idx, (text, continuation) in enumerate(EXPANDED_NATURAL_TASKS):
        print(f"\n=== [{idx}] {text!r} ===", flush=True)
        r = measure_sentence(meas, tok, text, continuation)
        print(f"  baseline f_read(canonical) = {r['baseline_f_read']:.4f} nats", flush=True)
        print(f"  {r['n_neighbors']} single-split neighbors; "
              f"Delta range [{r['delta'].min():.4f}, {r['delta'].max():.4f}] nats", flush=True)
        n_nonpositive = int(np.sum(r["delta"] <= 0))
        if n_nonpositive:
            print(f"  *** {n_nonpositive} position(s) with Delta <= 0 "
                  f"(split REDUCED f_read) ***", flush=True)

        out_path = os.path.join(OUT_DIR, f"sentence_{idx}.npz")
        np.savez(
            out_path,
            text=text,
            baseline_f_read=r["baseline_f_read"],
            f_read_neighbors=r["f_read_neighbors"],
            delta=r["delta"],
            piece_index=r["piece_index"],
            piece_text=np.array(r["piece_text"], dtype=object),
        )
        manifest.append({"idx": idx, "text": text, "n_neighbors": r["n_neighbors"],
                         "baseline_f_read": r["baseline_f_read"],
                         "path": out_path})

    import json
    with open(os.path.join(OUT_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nsaved {len(manifest)} sentence files -> {OUT_DIR}/", flush=True)


if __name__ == "__main__":
    main()
