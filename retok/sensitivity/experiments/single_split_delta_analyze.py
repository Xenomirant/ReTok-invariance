"""
Analysis layer for single_split_delta_measure.py's saved per-sentence
Delta arrays. Pure re-analysis: loads the raw .npz files back from disk
(no dependency on anything computed in-memory during measurement), so
this can be rerun/edited without touching the GPU data.

Reports, in the order specified:
  1. absolute quantiles (division-free)
  2. sign structure (Delta <= 0 flagged explicitly, not folded into spread)
  3. ratios, conditionally (denominator checked before computing; undefined
     is a valid, explicitly-reported outcome, not a large/negative number)
  4. concentration (Gini + top-decile/quartile share of the POSITIVE mass)
  5. pooled shape: MAD-standardized, kurtosis with a sentence-level
     bootstrap CI, P99/P75 vs reference distributions, log-survival plot
  6. within-word ("plants") comparison in the same Delta units

No exponentiation anywhere below -- everything stays in nats/differences.
Every division whose denominator could approach zero is guarded and
reported as undefined-with-reason rather than computed through.

Usage: python -m retok.sensitivity.experiments.single_split_delta_analyze
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import glob
import json
import os

import numpy as np
from scipy import stats

IN_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")
OUT_DIR = IN_DIR
N_BOOT = 2000


def load_sentences():
    manifest = json.load(open(os.path.join(IN_DIR, "manifest.json")))
    sentences = []
    for m in manifest:
        d = np.load(os.path.join(IN_DIR, f"sentence_{m['idx']}.npz"), allow_pickle=True)
        sentences.append({
            "idx": m["idx"], "text": str(d["text"]),
            "baseline_f_read": float(d["baseline_f_read"]),
            "delta": d["delta"].astype(np.float64),
            "piece_index": d["piece_index"],
            "piece_text": [str(x) for x in d["piece_text"]],
        })
    return sentences


# -- 1. quantiles -------------------------------------------------------

QUANTILE_PS = [0, 10, 25, 50, 75, 90, 100]


def quantiles(delta: np.ndarray) -> dict:
    q = np.percentile(delta, QUANTILE_PS)
    return {"n": int(len(delta)),
            "min": float(q[0]), "p10": float(q[1]), "p25": float(q[2]),
            "median": float(q[3]), "p75": float(q[4]), "p90": float(q[5]),
            "max": float(q[6])}


# -- 2. sign structure ----------------------------------------------------

def sign_structure(delta: np.ndarray) -> dict:
    nonpos = delta <= 0
    n_nonpos = int(nonpos.sum())
    return {"n": int(len(delta)), "n_nonpositive": n_nonpos,
            "frac_nonpositive": float(n_nonpos / len(delta)),
            "most_negative": float(delta.min()) if n_nonpos > 0 else None,
            "flag": n_nonpos > 0}


# -- 3. conditional ratios --------------------------------------------------

def conditional_ratios(delta: np.ndarray) -> dict:
    mn, med, mx = float(delta.min()), float(np.median(delta)), float(delta.max())
    out = {"min": mn, "median": med, "max": mx}
    if mn > 0:
        out["max_over_min"] = mx / mn
        out["max_over_min_defined"] = True
    else:
        out["max_over_min"] = None
        out["max_over_min_defined"] = False
        out["max_over_min_undefined_reason"] = f"min Delta = {mn:.4f} <= 0"
    if med > 0:
        out["max_over_median"] = mx / med
        out["max_over_median_defined"] = True
    else:
        out["max_over_median"] = None
        out["max_over_median_defined"] = False
        out["max_over_median_undefined_reason"] = f"median Delta = {med:.4f} <= 0"
    return out


# -- 4. concentration -------------------------------------------------------

def gini_positive(delta: np.ndarray) -> dict:
    x = np.sort(delta[delta > 0])
    n = len(x)
    if n == 0:
        return {"n_positive": 0, "gini": None, "reason": "no positive Delta values"}
    total = float(x.sum())
    if total <= 0:
        return {"n_positive": n, "gini": None, "reason": "non-positive total mass"}
    ranks = np.arange(1, n + 1)
    gini = (2.0 * np.sum(ranks * x) - (n + 1) * total) / (n * total)
    x_desc = x[::-1]
    k10 = max(1, int(np.ceil(0.10 * n)))
    k25 = max(1, int(np.ceil(0.25 * n)))
    return {"n_positive": n, "gini": float(gini),
            "top10pct_share_of_positive_mass": float(x_desc[:k10].sum() / total),
            "top25pct_share_of_positive_mass": float(x_desc[:k25].sum() / total)}


# -- 5. pooled shape ---------------------------------------------------------

def mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def reference_ratios():
    """Exact P99/P75 ratio for standard normal and standard exponential,
    under (x - median)/MAD standardization (matching what is applied to
    the real data below) -- computed directly from the ppf, not simulated,
    so this is exact, not Monte Carlo noise."""
    p = np.linspace(1e-7, 1 - 1e-7, 4_000_001)
    out = {}
    for name, dist in [("normal", stats.norm(0, 1)), ("exponential", stats.expon(0, 1))]:
        x = dist.ppf(p)
        m = mad(x)
        med = np.median(x)
        xs = (x - med) / m
        out[name] = float(np.percentile(xs, 99) / np.percentile(xs, 75))
    return out


def pooled_shape(sentences: list[dict], rng) -> dict:
    per_sentence_std = []
    mad_report = []
    for s in sentences:
        d = s["delta"]
        m = mad(d)
        mad_report.append({"idx": s["idx"], "mad": m})
        if not np.isfinite(m) or m == 0:
            return {"halted": True,
                    "reason": f"sentence idx={s['idx']} has MAD={m}; cannot standardize "
                              f"(division by zero or non-finite scale)"}
        per_sentence_std.append((d - np.median(d)) / m)

    pooled = np.concatenate(per_sentence_std)
    kurt = float(stats.kurtosis(pooled, fisher=True))

    n_sent = len(per_sentence_std)
    boot = np.empty(N_BOOT)
    for k in range(N_BOOT):
        idx = rng.integers(0, n_sent, size=n_sent)
        boot[k] = stats.kurtosis(np.concatenate([per_sentence_std[i] for i in idx]),
                                 fisher=True)
    kurt_ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]

    p75 = float(np.percentile(pooled, 75))
    p99 = float(np.percentile(pooled, 99))
    if p75 <= 0:
        ratio_result = {"defined": False, "reason": f"pooled P75={p75:.4f} <= 0"}
    else:
        ratio_result = {"defined": True, "value": p99 / p75}

    ref = reference_ratios()

    return {"halted": False, "n_sentences": n_sent, "n_pooled": int(len(pooled)),
            "mad_per_sentence": mad_report,
            "excess_kurtosis": kurt, "excess_kurtosis_ci95": kurt_ci,
            "p75": p75, "p99": p99, "p99_over_p75": ratio_result,
            "reference_p99_over_p75": ref,
            "pooled_standardized": pooled}


def save_log_survival_plot(pooled: np.ndarray, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.sort(pooled)
    n = len(x)
    i = np.arange(1, n + 1)
    survival = 1.0 - (i - 0.5) / n  # Hazen plotting position, strictly in (0,1)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(x, survival, ".", ms=2, color="#2b6cb0")
    ax.set_yscale("log")
    ax.set_xlabel("MAD-standardized Delta (pooled across sentences)")
    ax.set_ylabel("survival probability P(X > x)  [log scale]")
    ax.set_title("Log-survival of pooled MAD-standardized single-split Delta")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -- 6. within-word comparison -----------------------------------------------

def within_word(sentences: list[dict], text_match: str, piece_match: str) -> dict:
    for s in sentences:
        if text_match in s["text"]:
            mask = np.array([pt == piece_match for pt in s["piece_text"]])
            if not mask.any():
                return {"found_sentence": True, "found_piece": False}
            word_delta = s["delta"][mask]
            full_delta = s["delta"]
            full_range = float(full_delta.max() - full_delta.min())
            word_range = float(word_delta.max() - word_delta.min())
            out = {"found_sentence": True, "found_piece": True,
                   "sentence": s["text"], "piece": piece_match,
                   "n_internal_cuts": int(mask.sum()),
                   "word_delta_values": [float(v) for v in sorted(word_delta)],
                   "word_delta_min": float(word_delta.min()),
                   "word_delta_max": float(word_delta.max()),
                   "word_delta_spread_nats": word_range,
                   "sentence_delta_full_range_nats": full_range}
            if full_range > 0:
                out["word_spread_as_fraction_of_sentence_range"] = word_range / full_range
            else:
                out["word_spread_as_fraction_of_sentence_range"] = None
                out["fraction_undefined_reason"] = f"sentence full Delta range = {full_range:.4f} <= 0"
            return out
    return {"found_sentence": False}


def main():
    sentences = load_sentences()
    rng = np.random.default_rng(0)
    report = {"per_sentence": [], "pooled": {}}

    print(f"loaded {len(sentences)} sentences\n", flush=True)

    all_delta = []
    all_ratios_defined = {"max_over_min": [], "max_over_median": []}
    for s in sentences:
        d = s["delta"]
        all_delta.append(d)
        q = quantiles(d)
        sg = sign_structure(d)
        rt = conditional_ratios(d)
        gi = gini_positive(d)
        row = {"idx": s["idx"], "text": s["text"], "quantiles": q,
               "sign_structure": sg, "ratios": rt, "concentration": gi}
        report["per_sentence"].append(row)

        print(f"[{s['idx']}] {s['text'][:45]!r}", flush=True)
        print(f"    n={q['n']}  quantiles(nats): min={q['min']:.3f} p10={q['p10']:.3f} "
              f"p25={q['p25']:.3f} median={q['median']:.3f} p75={q['p75']:.3f} "
              f"p90={q['p90']:.3f} max={q['max']:.3f}", flush=True)
        if sg["flag"]:
            print(f"    *** {sg['n_nonpositive']}/{sg['n']} positions have Delta<=0 "
                  f"(most negative: {sg['most_negative']:.4f} nats) ***", flush=True)
        else:
            print(f"    0/{sg['n']} positions have Delta<=0", flush=True)
        if rt["max_over_min_defined"]:
            print(f"    max/min = {rt['max_over_min']:.3f} (defined)", flush=True)
            all_ratios_defined["max_over_min"].append(rt["max_over_min"])
        else:
            print(f"    max/min = UNDEFINED ({rt['max_over_min_undefined_reason']})", flush=True)
        if rt["max_over_median_defined"]:
            print(f"    max/median = {rt['max_over_median']:.3f} (defined)", flush=True)
            all_ratios_defined["max_over_median"].append(rt["max_over_median"])
        else:
            print(f"    max/median = UNDEFINED ({rt['max_over_median_undefined_reason']})", flush=True)
        if gi["gini"] is not None:
            print(f"    Gini(positive part, n={gi['n_positive']}) = {gi['gini']:.3f}  "
                  f"top10%={gi['top10pct_share_of_positive_mass']:.3f}  "
                  f"top25%={gi['top25pct_share_of_positive_mass']:.3f}", flush=True)
        print(flush=True)

    # pooled quantiles / sign / concentration
    pooled_delta = np.concatenate(all_delta)
    report["pooled"]["quantiles"] = quantiles(pooled_delta)
    report["pooled"]["sign_structure"] = sign_structure(pooled_delta)
    report["pooled"]["concentration"] = gini_positive(pooled_delta)

    n_sent = len(sentences)
    n_min_def = len(all_ratios_defined["max_over_min"])
    n_med_def = len(all_ratios_defined["max_over_median"])
    print("=== pooled ratio averaging check ===", flush=True)
    print(f"max/min defined for {n_min_def}/{n_sent} sentences", flush=True)
    print(f"max/median defined for {n_med_def}/{n_sent} sentences", flush=True)
    if n_min_def == n_sent:
        report["pooled"]["mean_max_over_min"] = float(np.mean(all_ratios_defined["max_over_min"]))
        print(f"  -> all defined, mean max/min = {report['pooled']['mean_max_over_min']:.3f}", flush=True)
    else:
        report["pooled"]["mean_max_over_min"] = None
        print(f"  -> NOT all defined ({n_sent - n_min_def} undefined); no pooled average reported", flush=True)
    if n_med_def == n_sent:
        report["pooled"]["mean_max_over_median"] = float(np.mean(all_ratios_defined["max_over_median"]))
        print(f"  -> all defined, mean max/median = {report['pooled']['mean_max_over_median']:.3f}", flush=True)
    else:
        report["pooled"]["mean_max_over_median"] = None
        print(f"  -> NOT all defined ({n_sent - n_med_def} undefined); no pooled average reported", flush=True)

    print("\n=== pooled shape (MAD-standardized) ===", flush=True)
    shape = pooled_shape(sentences, rng)
    if shape["halted"]:
        print(f"HALTED: {shape['reason']}", flush=True)
        report["pooled"]["shape"] = shape
    else:
        print(f"n_sentences={shape['n_sentences']}  n_pooled={shape['n_pooled']}", flush=True)
        lo, hi = shape["excess_kurtosis_ci95"]
        print(f"excess kurtosis = {shape['excess_kurtosis']:.3f}  "
              f"95% CI (bootstrap over sentences) = [{lo:.3f}, {hi:.3f}]", flush=True)
        pr = shape["p99_over_p75"]
        if pr["defined"]:
            print(f"pooled P99/P75 = {pr['value']:.3f}", flush=True)
        else:
            print(f"pooled P99/P75 = UNDEFINED ({pr['reason']})", flush=True)
        ref = shape["reference_p99_over_p75"]
        print(f"reference P99/P75 (exact, same MAD-standardization convention): "
              f"normal={ref['normal']:.3f}  exponential={ref['exponential']:.3f}", flush=True)
        plot_path = os.path.join(OUT_DIR, "log_survival.png")
        save_log_survival_plot(shape["pooled_standardized"], plot_path)
        print(f"log-survival plot saved -> {plot_path}", flush=True)
        report["pooled"]["shape"] = {k: v for k, v in shape.items() if k != "pooled_standardized"}

    print("\n=== within-word: 'plants' ===", flush=True)
    ww = within_word(sentences, "Photosynthesis", "Ġplants")
    if not ww.get("found_piece"):
        ww_alt = within_word(sentences, "Photosynthesis", "plants")
        if ww_alt.get("found_piece"):
            ww = ww_alt
    print(json.dumps(ww, indent=2), flush=True)
    report["within_word_plants"] = ww

    with open(os.path.join(OUT_DIR, "analysis.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"\nsaved -> {OUT_DIR}/analysis.json", flush=True)


if __name__ == "__main__":
    main()
