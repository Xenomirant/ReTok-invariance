"""
Report-only analysis: Tulu-3/Llama-3.1 ladder, items 2/4/5 in the same
format as olmo2_ladder_report.py. Reads only already-measured data:
  nat_results_posttraining_sweep/tulu3_{base,sft,dpo,rlvr}_sentence_*.npz

All 4 arms have in_band pre-saved (unlike OLMo-2 base, which needed
recomputation) -- posttraining_sweep_measure.py computed it for every arm
here.

Usage: python -m retok.sensitivity.experiments.tulu3_ladder_report
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import json

import numpy as np

SWEEP_DIR = str(OUTPUTS / "sensitivity" / "posttraining_sweep")
OUT_JSON = str(OUTPUTS / "sensitivity" / "posttraining_sweep/tulu3_ladder_report.json")

TULU3_ARMS = ["tulu3_base", "tulu3_sft", "tulu3_dpo", "tulu3_rlvr"]


def load_arm(arm, idx):
    return np.load(f"{SWEEP_DIR}/{arm}_sentence_{idx}.npz", allow_pickle=True)


def piece_text_of(d):
    return [str(x) for x in d["piece_text"]]


def inband_sets():
    out = {}
    for arm in TULU3_ARMS:
        s = set()
        for idx in range(20):
            d = load_arm(arm, idx)
            if bool(d["in_band"]):
                s.add(idx)
        out[arm] = s
    return out


def pooled_delta(arm, sentences):
    return [load_arm(arm, idx)["delta"].astype(float) for idx in sentences]


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    b = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    a = ym - b * xm
    yhat = a + b * x
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - ym) ** 2)
    return float(a), float(b), float(r2)


def demean_per_sentence(per_sentence_list):
    return [arr - arr.mean() for arr in per_sentence_list]


def bootstrap_ci(per_sent_x, per_sent_y, seed=0, n_boot=2000):
    n_sent = len(per_sent_x)
    rng = np.random.default_rng(seed)
    boot_slope, boot_r2 = np.empty(n_boot), np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n_sent, size=n_sent)
        xb = np.concatenate([per_sent_x[i] for i in idx])
        yb = np.concatenate([per_sent_y[i] for i in idx])
        _, b, r2 = ols(xb, yb)
        boot_slope[k], boot_r2[k] = b, r2
    return (np.percentile(boot_slope, [2.5, 97.5]).tolist(),
            np.percentile(boot_r2, [2.5, 97.5]).tolist())


def regression_report(arm_x, arm_y, sentences, seed=0):
    px, py = pooled_delta(arm_x, sentences), pooled_delta(arm_y, sentences)
    x, y = np.concatenate(px), np.concatenate(py)
    a, b, r2 = ols(x, y)
    (slo, shi), (rlo, rhi) = bootstrap_ci(px, py, seed=seed)
    px_dm, py_dm = demean_per_sentence(px), demean_per_sentence(py)
    xw, yw = np.concatenate(px_dm), np.concatenate(py_dm)
    aw, bw, r2w = ols(xw, yw)
    return {"x_arm": arm_x, "y_arm": arm_y, "sentences": sentences, "n": int(len(x)),
            "pooled": {"slope": b, "intercept": a, "r2": r2,
                       "slope_ci95": [slo, shi], "r2_ci95": [rlo, rhi]},
            "within_sentence": {"slope": bw, "r2": r2w}}


def top_decile_overlap(arm_base, arm_post, sentences):
    base = np.concatenate(pooled_delta(arm_base, sentences))
    post = np.concatenate(pooled_delta(arm_post, sentences))
    n = len(base)
    k = max(1, int(np.ceil(0.10 * n)))
    base_top = set(np.argsort(-base)[:k].tolist())
    post_top = set(np.argsort(-post)[:k].tolist())
    overlap = len(base_top & post_top)
    return {"n": n, "k_decile": k, "overlap": overlap,
            "overlap_frac": overlap / k, "chance_rate": 0.10}


def frac_leq_0(arm, sentences):
    x = np.concatenate(pooled_delta(arm, sentences))
    return {"n": int(len(x)), "frac_leq_0": float(np.mean(x <= 0))}


def main():
    report = {}

    inband = inband_sets()
    report["in_band_sentences"] = {a: sorted(s) for a, s in inband.items()}
    report["in_band_counts"] = {a: len(s) for a, s in inband.items()}
    inter = sorted(set.intersection(*inband.values()))
    report["joint_intersection"] = inter
    report["joint_n_positions"] = int(sum(len(load_arm("tulu3_base", i)["delta"]) for i in inter))

    piece_mismatches = []
    for idx in range(20):
        ref = None
        for arm in TULU3_ARMS:
            pt = piece_text_of(load_arm(arm, idx))
            if ref is None:
                ref = pt
            elif pt != ref:
                piece_mismatches.append((arm, idx))
    report["piece_text_mismatches"] = piece_mismatches
    assert not piece_mismatches, f"piece_text mismatch: {piece_mismatches}"

    pairs = [("tulu3_base", "tulu3_sft"), ("tulu3_base", "tulu3_dpo"),
            ("tulu3_base", "tulu3_rlvr"), ("tulu3_sft", "tulu3_dpo"),
            ("tulu3_dpo", "tulu3_rlvr")]
    report["item2_ladder_regressions"] = [regression_report(x, y, inter) for x, y in pairs]

    report["item4_pooled_vs_within"] = [
        {"pair": f"{x}~{y}", "n": r["n"], "pooled_r2": r["pooled"]["r2"],
         "within_sentence_r2": r["within_sentence"]["r2"]}
        for (x, y), r in zip(pairs, report["item2_ladder_regressions"])
    ]

    report["item5_top_decile_overlap"] = {
        "sft_vs_base": top_decile_overlap("tulu3_base", "tulu3_sft", inter),
        "dpo_vs_base": top_decile_overlap("tulu3_base", "tulu3_dpo", inter),
        "rlvr_vs_base": top_decile_overlap("tulu3_base", "tulu3_rlvr", inter),
    }
    report["item5_frac_leq_0"] = {a: frac_leq_0(a, inter) for a in TULU3_ARMS}

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"saved -> {OUT_JSON}")

    print(f"\njoint in-band intersection: {inter} (n_sentences={len(inter)}, "
          f"n_positions={report['joint_n_positions']})")
    print(f"{'pair':22s} {'n':>5s} {'slope':>8s} {'R2':>8s} {'R2 CI':>20s} {'within R2':>10s}")
    for (x, y), r in zip(pairs, report["item2_ladder_regressions"]):
        ci = r["pooled"]["r2_ci95"]
        print(f"{x+'~'+y:22s} {r['n']:5d} {r['pooled']['slope']:8.3f} {r['pooled']['r2']:8.3f} "
              f"[{ci[0]:.3f},{ci[1]:.3f}]      {r['within_sentence']['r2']:10.3f}")
    print("\ntop-decile overlap (chance=0.10):")
    for k, v in report["item5_top_decile_overlap"].items():
        print(f"  {k}: {v['overlap_frac']:.3f}  (n={v['n']}, k={v['k_decile']})")
    print("\nfrac<=0:")
    for k, v in report["item5_frac_leq_0"].items():
        print(f"  {k}: {v['frac_leq_0']:.3f}")

    return report


if __name__ == "__main__":
    main()
