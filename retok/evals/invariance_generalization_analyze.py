"""Analysis + generalization summary for the off-distribution battery.

Everything is cluster-bootstrapped over PROMPTS: a prompt contributes many
variants whose metrics are correlated, so resampling variants would treat
correlated observations as independent and understate every interval.

Delta_fread is signed so POSITIVE = damage. `frac_le_zero` is the fraction of
variants where the perturbed encoding was at least as good as canonical.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

DIST_BUCKETS = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 10**9)]


def bucket_of(d):
    for lo, hi in DIST_BUCKETS:
        if lo <= d <= hi:
            return f"{lo}-{hi if hi < 10**9 else 'inf'}"
    return "other"


def cluster_ci(per_prompt, stat, n=4000, conf=0.95, seed=0):
    """Bootstrap `stat` over prompt clusters. per_prompt = [[v, ...], ...]."""
    if not per_prompt:
        return None
    rng = np.random.default_rng(seed)
    flat = [x for c in per_prompt for x in c]
    if not flat:
        return None
    point = stat(np.array(flat))
    draws = []
    m = len(per_prompt)
    for _ in range(n):
        idx = rng.integers(0, m, m)
        vals = [x for i in idx for x in per_prompt[i]]
        if vals:
            draws.append(stat(np.array(vals)))
    draws = np.sort(np.array(draws))
    return {"point": float(point),
            "lo": float(np.percentile(draws, 100 * (1 - conf) / 2)),
            "hi": float(np.percentile(draws, 100 * (1 + conf) / 2)),
            "n_prompts": m, "n_variants": len(flat)}


def collect(records, family=None, bucket=None):
    """-> dict of metric -> [[per-prompt values]]"""
    out = {k: [] for k in ("delta_fread", "entropy_gap", "prefix_match", "token_f1")}
    for rec in records:
        sel = [v for v in rec["variants"]
               if (family is None or v["family"] == family)
               and (bucket is None or bucket_of(v["d"]) == bucket)]
        if not sel:
            continue
        for k in out:
            out[k].append([v[k] for v in sel])
    return out


def summarize(records, family=None, bucket=None, seed=0):
    c = collect(records, family, bucket)
    if not c["delta_fread"]:
        return None
    med = lambda a: float(np.median(a))
    res = {
        "delta_fread_median": cluster_ci(c["delta_fread"], med, seed=seed),
        "delta_fread_mean": cluster_ci(c["delta_fread"], lambda a: float(a.mean()), seed=seed),
        "delta_fread_frac_le_zero": cluster_ci(
            c["delta_fread"], lambda a: float((a <= 0).mean()), seed=seed),
        "entropy_gap_mean": cluster_ci(c["entropy_gap"], lambda a: float(a.mean()), seed=seed),
        "prefix_match_median": cluster_ci(c["prefix_match"], med, seed=seed),
        "token_f1_mean": cluster_ci(c["token_f1"], lambda a: float(a.mean()), seed=seed),
    }
    flat = np.array([x for cl in c["delta_fread"] for x in cl])
    res["delta_fread_quantiles"] = {q: float(np.percentile(flat, q))
                                    for q in (5, 25, 50, 75, 95)}
    # Per-prompt spread: how much does a single prompt's damage vary by encoding?
    res["per_prompt_spread_median"] = float(np.median(
        [float(np.std(cl)) for cl in c["delta_fread"] if len(cl) > 1] or [np.nan]))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--reference-arm", default="zeroshot")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.input_dir)
    arms = {}
    for p in sorted(d.glob("measure_*.json")):
        block = json.loads(p.read_text())
        arms[block["model_label"]] = block["domains"]
    if not arms:
        raise SystemExit(f"no measure_*.json in {d}")
    domains = list(next(iter(arms.values())).keys())
    print(f"arms: {list(arms)}\ndomains: {domains}")

    report = {"reference_arm": args.reference_arm, "domains": domains,
              "arms": {}, "by_family": {}, "by_distance": {}}
    for arm, doms in arms.items():
        report["arms"][arm] = {dn: summarize(doms[dn], seed=args.seed)
                               for dn in domains}
        report["by_family"][arm] = {
            dn: {fam: summarize(doms[dn], family=fam, seed=args.seed)
                 for fam in ("mdd", "split", "char")}
            for dn in domains}
        report["by_distance"][arm] = {
            dn: {bucket_of(lo): summarize(doms[dn], bucket=bucket_of(lo), seed=args.seed)
                 for lo, _ in DIST_BUCKETS}
            for dn in domains}
        print(f"-- {arm} done")

    # Generalization summary: invariance GAIN vs zeroshot, per domain.
    # Gain = zeroshot damage - arm damage (positive = arm is more invariant).
    ref = args.reference_arm
    if ref in report["arms"]:
        summary = {}
        for arm in report["arms"]:
            if arm == ref:
                continue
            row = {}
            for dn in domains:
                a, z = report["arms"][arm][dn], report["arms"][ref][dn]
                if a is None or z is None:
                    continue
                row[dn] = {
                    "delta_fread_gain": z["delta_fread_median"]["point"]
                    - a["delta_fread_median"]["point"],
                    "token_f1_gain": a["token_f1_mean"]["point"]
                    - z["token_f1_mean"]["point"],
                    "prefix_match_gain": a["prefix_match_median"]["point"]
                    - z["prefix_match_median"]["point"],
                }
            if "alpaca" in row:
                for dn in row:
                    if dn == "alpaca":
                        continue
                    row[dn]["retention_vs_alpaca"] = (
                        row[dn]["delta_fread_gain"] / row["alpaca"]["delta_fread_gain"]
                        if row["alpaca"]["delta_fread_gain"] else float("nan"))
            summary[arm] = row
        report["generalization_summary"] = summary

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
