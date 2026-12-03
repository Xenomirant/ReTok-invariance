"""
Persists the per-sentence cascade classification to disk. This has been
recomputed ad hoc inside plotting scripts but never saved -- the figure and the prose both depend on
numbers that exist nowhere on disk until this script runs.

CORRECTED LABELING (this run fixes a real mislabeling, not just a rename):
what this regression fits is the TREND IN THE PER-SPLIT INCREMENT vs.
depth -- Y = mu-path-level f_read(d) - f_read(d-1) (the increment, nats),
X = d (depth/split count) -- NOT the slope of mu(d) itself. Units are
therefore nats/split^2 (a curvature / second-difference statistic), not
nats/split. Evidence this was previously mislabeled as "slope of mu(d)":
all 4 "diminishing"/"decelerating" sentences have POSITIVE total drift
mu(20)-mu(1) and POSITIVE literal mu(d)-vs-d slope (computed here as a
sanity check, mu_d_slope_positive_control) but NEGATIVE fitted trend --
impossible for a genuine slope of mu(d), consistent only with a curvature
measure. Class names corrected to match: accelerating (trend>0, CI
excludes 0) / decelerating (trend<0, CI excludes 0) / linear (CI contains
0) -- replacing the old compounding/diminishing/flat names, which
described the wrong quantity.

Usage: python -m retok.sensitivity.experiments.cascade_increment_trend_persist
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import json

import numpy as np

from .plot_readability_fig1 import CASCADE_FILES, load_cascade, fit_slope_ci, \
    CASCADE_BOOT_SEED, CASCADE_N_BOOT

OUT_PATH = str(OUTPUTS / "sensitivity" / "cascade_expanded/cascade_increment_trend.json")


def main():
    rows = []
    for label, prefix in CASCADE_FILES.items():
        grid = load_cascade(prefix)
        n_paths, max_depth = grid.shape[0], grid.shape[1] - 1
        trend_slope, lo, hi, linear_flag = fit_slope_ci(grid)
        mu = grid.mean(axis=0)
        drift = float(mu[max_depth] - mu[1])
        mean_increment = drift / (max_depth - 1)

        # sanity control: literal slope of mu(d) vs d, pooled over paths --
        # should be positive for every sentence (it is), which is what
        # makes the negative "decelerating" trend values informative rather
        # than just noise -- they are NOT slopes of a falling curve.
        depths = np.arange(1, max_depth + 1)
        X = np.tile(depths, n_paths).astype(float)
        Y = grid[:, 1:max_depth + 1].flatten()
        xm, ym = X.mean(), Y.mean()
        mu_d_slope = float(np.sum((X - xm) * (Y - ym)) / np.sum((X - xm) ** 2))

        cls = "linear" if linear_flag else ("accelerating" if trend_slope > 0 else "decelerating")
        rows.append({
            "label": label, "n_paths": int(n_paths), "max_depth": int(max_depth),
            "mean_increment_nats_per_split": mean_increment,
            "increment_trend_slope_nats_per_split2": float(trend_slope),
            "increment_trend_ci95": [float(lo), float(hi)],
            "class": cls,
            "total_drift_nats": drift,
            "mu_d_slope_positive_control_nats_per_split": mu_d_slope,
        })
        print(f"{label:26s} mean_incr={mean_increment:+.4f}  trend={trend_slope:+.5f} "
              f"CI=[{lo:+.4f},{hi:+.4f}]  {cls:>13s}  drift={drift:7.3f}  "
              f"mu(d)_slope_control={mu_d_slope:+.4f}")

    n_pos = sum(1 for r in rows if r["mean_increment_nats_per_split"] > 0)
    n_accel = sum(1 for r in rows if r["class"] == "accelerating")
    n_decel = sum(1 for r in rows if r["class"] == "decelerating")
    n_linear = sum(1 for r in rows if r["class"] == "linear")

    print(f"\n{n_accel} accelerating / {n_decel} decelerating / {n_linear} linear "
          f"(same counts as the old 9/4/3 compounding/diminishing/flat -- only the "
          f"names and unit label were wrong, not the classification itself)")
    print(f"sentences with positive mean increment: {n_pos}/{len(rows)}")
    print(f"all mu(d)-vs-d control slopes positive: {all(r['mu_d_slope_positive_control_nats_per_split'] > 0 for r in rows)}")

    out = {
        "regression": {
            "y": "increment(path, d) = f_read(path, d) - f_read(path, d-1), per path, "
                 "for d=1..max_depth (max_depth=20 for all 16 sentences)",
            "x": "d (depth / split count), tiled across all paths",
            "estimator": "pooled OLS (all paths x all depths together), no per-path averaging first",
            "units": "nats/split^2 -- this is the trend of a first-difference against depth, "
                     "i.e. a curvature/second-difference statistic, NOT the slope of mu(d) itself "
                     "(which would be nats/split; see mu_d_slope_positive_control per row)",
            "ci_method": f"bootstrap, {CASCADE_N_BOOT} resamples, resampling PATHS with replacement "
                        f"(clustered -- paths, not raw (path,depth) rows, are the independent unit), "
                        f"seed={CASCADE_BOOT_SEED}",
            "class_rule": "linear iff 95% CI contains 0; else accelerating (trend>0) or decelerating (trend<0)",
        },
        "per_sentence": rows,
        "summary": {"n_accelerating": n_accel, "n_decelerating": n_decel, "n_linear": n_linear,
                    "n_positive_mean_increment": n_pos, "n_total": len(rows)},
    }
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\nsaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
