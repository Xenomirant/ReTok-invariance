"""
Analysis for corpus_single_split_measure.py: applies the exact Section 3
filter/pooling recipe (single_split_delta_analyze.py, verified by
reproducing its headline numbers -- median +0.116, frac<=0 0.376,
Gini+ 0.496 on the same 16/20 in-band constructed sentences) to the
corpus-text (wikitext, code) sweep, and runs the onehot_regression.py
transfer check on whichever features cleared their CI there.

CONSTRUCTED-SENTENCE REFERENCE (single_split_delta_measure.py output,
16/20 sentences in-band under the same 0.05-0.95 p/token filter):
  pooled median Delta = +0.116 nats
  frac(Delta <= 0)    = 0.376
  Gini (positive part) = 0.496

onehot_regression.py found live predictors for:
  signed Delta_i : norm_pos (+), n_bytes (-)
  |Delta_i|      : f_canon (-), norm_pos (+), n_bytes (-), multi_piece_word (-)
  sign(Delta_i>0): NONE (no feature's CI excluded 0)
so the transfer check below re-fits the identical cluster-robust
(by-text) OLS forms on the corpus data and reports specifically whether
those five feature/target coefficients replicate in sign and CI-exclusion.

Usage: python -m retok.sensitivity.experiments.corpus_single_split_analyze
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import json
import os

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

IN_DIR = str(OUTPUTS / "sensitivity" / "corpus_single_split")

REF = {"median": 0.116, "frac_leq_0": 0.376, "gini_pos": 0.496}
FEATURES = ["f_canon", "f_rare", "f_common", "norm_pos", "n_bytes", "lone_g", "multi_piece_word"]
LIVE_PREDICTORS = {
    "delta": ["norm_pos", "n_bytes"],
    "abs_delta": ["f_canon", "norm_pos", "n_bytes", "multi_piece_word"],
}


def gini_positive(x: np.ndarray):
    x = np.sort(x[x > 0])
    n = len(x)
    if n == 0:
        return None
    total = x.sum()
    ranks = np.arange(1, n + 1)
    return float((2 * np.sum(ranks * x) - (n + 1) * total) / (n * total))


def load_domain(domain: str, manifest):
    rows = [m for m in manifest if m["domain"] == domain]
    texts = []
    for m in rows:
        d = np.load(m["path"], allow_pickle=True)
        texts.append({
            "idx": int(d["idx"]), "text": str(d["text"]), "raw": str(d["raw"]),
            "n_target_tokens": int(d["n_target_tokens"]),
            "baseline_f_read": float(d["baseline_f_read"]),
            "p_per_token": float(d["p_per_token"]), "in_band": bool(d["in_band"]),
            "delta": d["delta"].astype(float),
            "n_canonical_pieces": int(d["n_canonical_pieces"]),
            "n_neighbors": int(d["n_neighbors"]),
            "piece_index": d["piece_index"], "piece_text": [str(x) for x in d["piece_text"]],
            "features": {k: d[k] for k in FEATURES},
        })
    return texts


def domain_report(domain: str, texts: list[dict]):
    print(f"\n{'=' * 70}\ndomain = {domain}  (n_texts={len(texts)})\n{'=' * 70}")

    n_pieces = [t["n_neighbors"] for t in texts]
    print(f"splittable positions per text: mean={np.mean(n_pieces):.1f}  "
          f"median={np.median(n_pieces):.1f}  range=[{min(n_pieces)},{max(n_pieces)}]  "
          f"total={sum(n_pieces)}")

    in_band = [t for t in texts if t["in_band"]]
    out_band = [t for t in texts if not t["in_band"]]
    print(f"filter: {len(in_band)}/{len(texts)} texts IN band [0.05,0.95] "
          f"({len(out_band)} lost)")
    if out_band:
        ps = [t["p_per_token"] for t in out_band]
        print(f"  lost texts' p/tok: {[round(p, 4) for p in ps]}")

    pooled = np.concatenate([t["delta"] for t in in_band]) if in_band else np.array([])
    if len(pooled) == 0:
        print("  NO in-band texts -- cannot report pooled stats")
        return None

    q = np.percentile(pooled, [0, 10, 25, 50, 75, 90, 100])
    frac_leq0 = float(np.mean(pooled <= 0))
    gini_pos = gini_positive(pooled)
    print(f"\npooled Delta (n={len(pooled)} positions, {len(in_band)} in-band texts):")
    print(f"  quantiles: min={q[0]:.3f} p10={q[1]:.3f} p25={q[2]:.3f} median={q[3]:.3f} "
          f"p75={q[4]:.3f} p90={q[5]:.3f} max={q[6]:.3f}")
    print(f"  frac(Delta<=0) = {frac_leq0:.3f}")
    print(f"  Gini(positive part, n={int((pooled > 0).sum())}) = {gini_pos:.3f}" if gini_pos is not None
          else "  Gini(positive part) = UNDEFINED (no positive values)")

    spreads = [float(t['delta'].max() - t['delta'].min()) for t in in_band]
    print(f"\nper-text spread (max-min), n={len(spreads)}:")
    print(f"  mean={np.mean(spreads):.3f}  median={np.median(spreads):.3f}  "
          f"range=[{min(spreads):.3f},{max(spreads):.3f}]")

    print(f"\nvs constructed-sentence reference "
          f"(median={REF['median']}, frac<=0={REF['frac_leq_0']}, Gini+={REF['gini_pos']}):")
    med_dir = "LARGER" if q[3] > REF["median"] else ("SMALLER" if q[3] < REF["median"] else "EQUAL")
    frac_dir = "MORE FREQUENT" if frac_leq0 < REF["frac_leq_0"] else \
        ("LESS FREQUENT" if frac_leq0 > REF["frac_leq_0"] else "SAME FREQUENCY")
    # frac<=0 going DOWN means costs are more often positive => "more frequent" cost
    print(f"  median Delta is {med_dir} ({q[3]:+.3f} vs {REF['median']:+.3f})")
    print(f"  positive-cost frequency (1 - frac<=0) is {frac_dir} "
          f"({1 - frac_leq0:.3f} vs {1 - REF['frac_leq_0']:.3f})")
    if gini_pos is not None:
        conc_dir = "MORE CONCENTRATED" if gini_pos > REF["gini_pos"] else "LESS CONCENTRATED"
        print(f"  positive-mass concentration is {conc_dir} (Gini {gini_pos:.3f} vs {REF['gini_pos']:.3f})")

    return {"domain": domain, "n_texts": len(texts), "n_in_band": len(in_band),
            "n_lost": len(out_band), "n_positions_pooled": int(len(pooled)),
            "quantiles": {k: float(v) for k, v in zip(
                ["min", "p10", "p25", "median", "p75", "p90", "max"], q)},
            "frac_leq_0": frac_leq0, "gini_positive": gini_pos,
            "per_text_spread_mean": float(np.mean(spreads)),
            "per_text_spread_median": float(np.median(spreads)),
            "splittable_positions_per_text": {"mean": float(np.mean(n_pieces)),
                                              "median": float(np.median(n_pieces)),
                                              "min": int(min(n_pieces)), "max": int(max(n_pieces))}}


def transfer_check(domain: str, texts: list[dict]):
    print(f"\n--- transfer check ({domain}): onehot_regression.py's live predictors ---")
    rows = []
    for t in texts:
        n = len(t["delta"])
        for k in range(n):
            row = {"text_id": t["idx"], "delta": float(t["delta"][k])}
            for feat in FEATURES:
                row[feat] = t["features"][feat][k]
            rows.append(row)
    df = pd.DataFrame(rows)
    df["abs_delta"] = df["delta"].abs()

    for target, feats in LIVE_PREDICTORS.items():
        formula = f"{target} ~ " + " + ".join(FEATURES) + " + C(text_id)"
        m = smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["text_id"]})
        print(f"\n  target={target}  n={len(df)}  R2={m.rsquared:.4f}")
        for feat in feats:
            b, se = m.params[feat], m.bse[feat]
            lo, hi = b - 1.96 * se, b + 1.96 * se
            replicated = lo * hi > 0
            print(f"    {feat:18s} beta={b:+.4f}  CI=[{lo:+.4f},{hi:+.4f}]  "
                  f"{'REPLICATES' if replicated else 'does NOT replicate'}")
    return df


def main():
    manifest = json.load(open(os.path.join(IN_DIR, "manifest.json")))
    report = {}
    all_texts = {}
    for domain in ("wikitext", "code"):
        texts = load_domain(domain, manifest)
        all_texts[domain] = texts
        report[domain] = domain_report(domain, texts)
        transfer_check(domain, [t for t in texts if t["in_band"]])

    with open(os.path.join(IN_DIR, "analysis.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nsaved -> {IN_DIR}/analysis.json")


if __name__ == "__main__":
    main()
