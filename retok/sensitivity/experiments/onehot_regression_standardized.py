"""
Standardized-coefficient version of onehot_regression.py's splittability
regression: identical data and feature construction (rebuilt fresh here
since the original run's scratchpad is gone, but from the same source --
nat_results_single_split_delta/sentence_*.npz, the 526-position single-
split sweep on the 20 EXPANDED_NATURAL_TASKS sentences, OLMo-2 base), same
7 features, same cluster-robust-by-sentence OLS with sentence fixed
effects. The only change: every continuous feature AND the outcome are
z-scored (pooled mean/SD across all 526 rows) before fitting, so
coefficients are directly comparable in "SDs of y per SD of x" units
regardless of each feature's original scale (Zipf log-frequency vs.
normalized position vs. byte count vs. 0/1 indicators). Sentence fixed
effects are left as plain categorical dummies -- they are controls, not
part of the feature set being compared.

Usage: python -m retok.sensitivity.experiments.onehot_regression_standardized
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import re
from collections import Counter

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import wordfreq

from ..lattice import Lattice
from ..measure import load
from ..sweep_lattice import EXPANDED_NATURAL_TASKS

IN_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")
FEATURES = ["f_canon", "f_rare", "f_common", "norm_pos", "n_bytes", "lone_g", "multi_piece_word"]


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


def build_df(tok) -> pd.DataFrame:
    rows = []
    for idx, (text, cont) in enumerate(EXPANDED_NATURAL_TASKS):
        d = np.load(f"{IN_DIR}/sentence_{idx}.npz", allow_pickle=True)
        delta_saved = d["delta"].astype(float)

        lat = Lattice.build(text, tok)
        canon_cuts = lat.canonical_cuts(tok)
        canon_b = lat.cuts_to_boundary_vec(canon_cuts)
        neighbors = lat.split_neighbors(canon_b)
        assert len(neighbors) == len(delta_saved), f"length mismatch at sentence {idx}"

        n_canon = len(canon_cuts) - 1
        canon_piece_texts = [lat.alpha[canon_cuts[i]:canon_cuts[i + 1]] for i in range(n_canon)]
        word_id = []
        cur_word = -1
        for pt in canon_piece_texts:
            if pt.startswith("Ġ") or not word_id:
                cur_word += 1
            word_id.append(cur_word)
        word_piece_count = Counter(word_id)

        for k, b in enumerate(neighbors):
            j = int(np.nonzero(b - canon_b)[0][0])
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

            rows.append(dict(sentence=idx, delta=float(delta_saved[k]),
                             f_canon=f_canon, f_rare=f_rare, f_common=f_common,
                             norm_pos=norm_pos, n_bytes=n_bytes, lone_g=lone_g,
                             multi_piece_word=multi_piece_word))

    return pd.DataFrame(rows)


def zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def cluster_robust_ols(formula, data, cluster_col="sentence"):
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data[cluster_col]})


def report(target_label, formula, df):
    m = cluster_robust_ols(formula, df)
    print(f"\n{'=' * 74}\nstandardized OLS: {target_label} ~ z(features) + sentence FE, "
          f"cluster-robust\n{'=' * 74}")
    print(f"n={len(df)}  R^2={m.rsquared:.4f}")
    print(f"\n{'feature':18s} {'std. beta':>10s} {'se':>8s} {'95% CI':>22s} {'p':>8s}")
    for feat in FEATURES:
        col = f"z_{feat}"
        b, se = m.params[col], m.bse[col]
        lo, hi = b - 1.96 * se, b + 1.96 * se
        p = m.pvalues[col]
        sig = "*" if lo * hi > 0 else " "
        print(f"{feat:18s} {b:+10.4f} {se:8.4f} [{lo:+8.4f},{hi:+8.4f}] {p:8.4f} {sig}")
    return m


def main():
    print("loading tokenizer (cpu, no GPU needed)...", flush=True)
    _, tok = load("allenai/OLMo-2-1124-7B", device="cpu", dtype="float32")

    df = build_df(tok)
    df["abs_delta"] = df["delta"].abs()
    print(f"\nrebuilt n={len(df)} positions, {df['sentence'].nunique()} sentences "
          f"(matches original onehot_regression.py's n=526, 20 sentences)", flush=True)

    df["z_delta"] = zscore(df["delta"])
    df["z_abs_delta"] = zscore(df["abs_delta"])
    for feat in FEATURES:
        df[f"z_{feat}"] = zscore(df[feat])

    formula_delta = "z_delta ~ " + " + ".join(f"z_{f}" for f in FEATURES) + " + C(sentence)"
    formula_abs = "z_abs_delta ~ " + " + ".join(f"z_{f}" for f in FEATURES) + " + C(sentence)"

    report("z(Delta_i)", formula_delta, df)
    report("z(|Delta_i|)", formula_abs, df)

    df.to_csv(str(OUTPUTS / "sensitivity" / "single_split_delta/onehot_regression_features_standardized.csv"),
             index=False)
    print("\nsaved -> nat_results_single_split_delta/onehot_regression_features_standardized.csv")


if __name__ == "__main__":
    main()
