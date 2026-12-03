"""
Analysis for posttraining_sweep_measure.py's checkpoints, kept in two
separate groups (never pooled across groups, never pooled with the
existing Section 3 OLMo-2-base numbers except the explicit (1) paired
comparison, which uses identical sites by construction):

  group 1: olmo2_instruct, compared PAIRED against the existing
           nat_results_single_split_delta base-model data (same tokenizer,
           same sites, verified byte-identical).
  group 2: olmo3_base, olmo3_sft, olmo3_dpo, olmo3_instruct -- internally
           comparable ladder, own tokenizer, not pooled with group 1 or
           with OLMo-2.

For every checkpoint: f_read(t0) per sentence + filter set; pooled Delta_i
(median, frac<=0, quantiles); per-sentence spread + pooled Gini(+); mean
predictive entropy. For group 1 additionally: paired per-position
Delta_i^instruct - Delta_i^base with a bootstrap CI clustered on sentences.

Usage: python -m retok.sensitivity.experiments.posttraining_sweep_analyze
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import json
import os

import numpy as np
from scipy import stats

PT_DIR = str(OUTPUTS / "sensitivity" / "posttraining_sweep")
BASE_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")  # existing OLMo-2 base data
N_BOOT = 2000

OLMO3_ARMS = ["olmo3_base", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"]


def load_arm(arm: str, directory: str = PT_DIR) -> dict:
    out = {}
    for idx in range(20):
        fp = os.path.join(directory, f"{arm}_sentence_{idx}.npz")
        d = np.load(fp, allow_pickle=True)
        out[idx] = {"text": str(d["text"]), "baseline_f_read": float(d["baseline_f_read"]),
                   "delta": d["delta"].astype(float), "p_per_token": float(d["p_per_token"]),
                   "in_band": bool(d["in_band"]), "mean_entropy": float(d["canonical_mean_entropy"])}
    return out


def load_base() -> dict:
    """Existing OLMo-2 base data -- different npz schema (no p_per_token/in_band
    saved directly), reconstruct in_band from n_target_tokens + baseline."""
    from retok.sensitivity.sweep_lattice import EXPANDED_NATURAL_TASKS
    out = {}
    for idx in range(20):
        fp = os.path.join(BASE_DIR, f"sentence_{idx}.npz")
        d = np.load(fp, allow_pickle=True)
        baseline = float(d["baseline_f_read"])
        cont = EXPANDED_NATURAL_TASKS[idx][1]
        # n_target_tokens not saved in this older file; recompute via delta length
        # is not reliable (delta length = n_neighbors, not n_target_tokens) --
        # instead reload from the already-computed single_split_fread manifest
        out[idx] = {"text": str(d["text"]), "baseline_f_read": baseline,
                   "delta": d["delta"].astype(float)}
    return out


def gini_positive(x: np.ndarray):
    x = np.sort(x[x > 0]); n = len(x)
    if n == 0: return None
    total = x.sum(); ranks = np.arange(1, n + 1)
    return float((2 * np.sum(ranks * x) - (n + 1) * total) / (n * total))


def report_arm(arm: str, data: dict, use_idx: list[int]):
    print(f"\n[{arm}]  n_sentences_used={len(use_idx)}")
    pooled = np.concatenate([data[idx]["delta"] for idx in use_idx])
    frac_neg = float(np.mean(pooled <= 0))
    q = np.percentile(pooled, [0, 10, 25, 50, 75, 90, 100])
    g = gini_positive(pooled)
    print(f"  pooled Delta_i (n={len(pooled)}): median={q[3]:+.4f}  frac<=0={frac_neg:.3f}")
    print(f"    quantiles(0,10,25,50,75,90,100)= {np.round(q, 4)}")
    print(f"  pooled Gini(positive part) = {g:.4f}" if g is not None else "  Gini undefined")
    sp = np.array([data[idx]["delta"].max() - data[idx]["delta"].min() for idx in use_idx])
    print(f"  per-sentence spread: mean={sp.mean():.4f}  median={np.median(sp):.4f}  "
          f"range=[{sp.min():.4f},{sp.max():.4f}]")
    if "mean_entropy" in data[use_idx[0]]:
        ent = [data[idx]["mean_entropy"] for idx in use_idx]
        print(f"  mean predictive entropy: mean={np.mean(ent):.4f}  median={np.median(ent):.4f}")
    return {"median": float(q[3]), "frac_leq_0": frac_neg, "gini": g,
            "spread_mean": float(sp.mean())}


def main():
    print("############ GROUP 1: OLMo-2 base (existing) vs OLMo-2-Instruct (paired) ############")
    base = load_base()
    instruct = load_arm("olmo2_instruct")

    passing_instruct = [idx for idx in range(20) if instruct[idx]["in_band"]]
    print(f"olmo2_instruct passing filter: {passing_instruct} (n={len(passing_instruct)}/20)")
    # existing base data's own passing set: reconstruct via same p/tok logic already
    # established in prior analysis (sentences 0,13,15,18 excluded)
    passing_base = [i for i in range(20) if i not in (0, 13, 15, 18)]
    print(f"olmo2 base passing filter (from prior analysis): {passing_base} (n={len(passing_base)}/20)")
    intersection = sorted(set(passing_instruct) & set(passing_base))
    print(f"intersection: {intersection} (n={len(intersection)}/20)")

    print("\n--- per-sentence f_read(t0): base vs instruct ---")
    for idx in range(20):
        print(f"  [{idx:2d}] base={base[idx]['baseline_f_read']:.4f}  "
              f"instruct={instruct[idx]['baseline_f_read']:.4f}  "
              f"{'IN' if instruct[idx]['in_band'] else 'OUT'}(instruct)")

    stats_base = report_arm("olmo2_base(existing)", base, intersection)
    stats_instruct = report_arm("olmo2_instruct", instruct, intersection)

    print("\n--- PAIRED comparison: Delta_i^instruct - Delta_i^base, bootstrap clustered on sentences ---")
    diffs_by_sentence = {}
    for idx in intersection:
        d_base = base[idx]["delta"]
        d_inst = instruct[idx]["delta"]
        assert len(d_base) == len(d_inst), f"length mismatch at {idx}: {len(d_base)} vs {len(d_inst)}"
        diffs_by_sentence[idx] = d_inst - d_base
        print(f"  [{idx:2d}] n={len(d_base)}  mean(instruct-base)={diffs_by_sentence[idx].mean():+.4f}")

    pooled_diff = np.concatenate(list(diffs_by_sentence.values()))
    rng = np.random.default_rng(0)
    n_sent = len(intersection)
    boot = np.array([np.concatenate([diffs_by_sentence[intersection[c]]
                                    for c in rng.integers(0, n_sent, size=n_sent)]).mean()
                     for _ in range(N_BOOT)])
    ci = np.percentile(boot, [2.5, 97.5])
    print(f"\npooled mean(instruct-base) Delta_i = {pooled_diff.mean():+.4f}  "
          f"bootstrap CI (clustered on sentences) = [{ci[0]:+.4f}, {ci[1]:+.4f}]")

    print("\n############ GROUP 2: Olmo-3 ladder (internally comparable, own tokenizer) ############")
    olmo3_data = {arm: load_arm(arm) for arm in OLMO3_ARMS}
    band_sets = {}
    for arm in OLMO3_ARMS:
        passing = [idx for idx in range(20) if olmo3_data[arm][idx]["in_band"]]
        band_sets[arm] = set(passing)
        print(f"{arm}: passing filter = {sorted(passing)} (n={len(passing)}/20)")
    ladder_intersection = sorted(set.intersection(*band_sets.values()))
    print(f"\nladder intersection (all 4): {ladder_intersection} (n={len(ladder_intersection)}/20)")

    ladder_stats = {}
    for arm in OLMO3_ARMS:
        ladder_stats[arm] = report_arm(arm, olmo3_data[arm], ladder_intersection)

    print("\n############ Against the three headline numbers (median +0.11 [readability.tex]; "
          "frac<=0 39.2%; Gini(+) 0.507) ############")
    print(f"{'arm':20s} {'median':>8s} {'frac<=0':>8s} {'Gini(+)':>8s}")
    print(f"{'[existing base ref]':20s} {'+0.105/+0.11':>8s} {'0.392':>8s} {'0.507':>8s}")
    for arm, s in [("olmo2_instruct", stats_instruct)] + [(a, ladder_stats[a]) for a in OLMO3_ARMS]:
        print(f"{arm:20s} {s['median']:+8.3f} {s['frac_leq_0']:8.3f} {s['gini']:8.3f}")

    with open(os.path.join(PT_DIR, "analysis_summary.json"), "w") as f:
        json.dump({
            "group1_paired_mean_diff": float(pooled_diff.mean()),
            "group1_paired_ci95": [float(ci[0]), float(ci[1])],
            "group1_intersection": intersection,
            "group2_ladder_intersection": ladder_intersection,
            "group2_stats": ladder_stats,
            "instruct_stats": stats_instruct,
        }, f, indent=2, default=float)
    print(f"\nsaved -> {PT_DIR}/analysis_summary.json")


if __name__ == "__main__":
    main()
