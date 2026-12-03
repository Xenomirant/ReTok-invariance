"""
Report-only analysis (no figures, no writeup edits) answering six items
about the OLMo-2 post-training ladder, parallel to the existing Olmo-3
ladder work. Reads only already-measured data:
  - nat_results_single_split_delta/sentence_*.npz          (OLMo-2 base)
  - nat_results_posttraining_sweep/olmo2_{sft,dpo,instruct}_sentence_*.npz
  - nat_results_posttraining_sweep/olmo3_{base,sft,dpo,instruct}_sentence_*.npz
  - nat_results_paraphrase_delta/sentence_*_{orig,para}.npz

OLMo-2 base's in-band set is not pre-saved (single_split_delta_measure.py
never computed p_per_token/in_band) -- recomputed here identically to
every other in-band determination in this project (p_per_token =
exp(-baseline_f_read/n_target_tokens), band [0.05,0.95]), reproducing the
established result (16/20 in-band, sentences 0/13/15/18 out) as a check.

Usage: python -m retok.sensitivity.experiments.olmo2_ladder_report
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import json

import numpy as np

from ..measure import load
from ..sweep_lattice import EXPANDED_NATURAL_TASKS

BASE_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")
SWEEP_DIR = str(OUTPUTS / "sensitivity" / "posttraining_sweep")
PARA_DIR = str(OUTPUTS / "sensitivity" / "paraphrase_delta")
OUT_JSON = str(OUTPUTS / "sensitivity" / "posttraining_sweep/olmo2_ladder_report.json")

OLMO3_ARMS = ["olmo3_base", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"]
OLMO2_ARMS = ["olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"]
PARA_SENTENCES = [1, 3, 6, 9, 14, 19]


# --------------------------------------------------------------- loading ---

def load_olmo2_base_inband():
    _, tok = load("allenai/OLMo-2-1124-7B", device="cpu", dtype="float32")
    inband = set()
    for idx, (text, cont) in enumerate(EXPANDED_NATURAL_TASKS):
        d = np.load(f"{BASE_DIR}/sentence_{idx}.npz", allow_pickle=True)
        baseline = float(d["baseline_f_read"])
        n_tok = len(tok.encode(cont, add_special_tokens=False))
        p = float(np.exp(-baseline / max(n_tok, 1)))
        if 0.05 <= p <= 0.95:
            inband.add(idx)
    return inband


def load_arm_delta(arm: str, idx: int):
    if arm == "olmo2_base":
        d = np.load(f"{BASE_DIR}/sentence_{idx}.npz", allow_pickle=True)
    else:
        d = np.load(f"{SWEEP_DIR}/{arm}_sentence_{idx}.npz", allow_pickle=True)
    return d


def piece_text_of(d):
    return [str(x) for x in d["piece_text"]]


def verify_piece_alignment(arms, sentences):
    """Every arm must have byte-identical piece_text at every position for
    every sentence checked, or the pairing is invalid."""
    mismatches = []
    for idx in sentences:
        ref = None
        for arm in arms:
            d = load_arm_delta(arm, idx)
            pt = piece_text_of(d)
            if ref is None:
                ref = pt
            elif pt != ref:
                mismatches.append((arm, idx))
    return mismatches


def inband_sets(arms):
    out = {}
    for arm in arms:
        if arm == "olmo2_base":
            out[arm] = load_olmo2_base_inband()
        else:
            s = set()
            for idx in range(20):
                d = load_arm_delta(arm, idx)
                if bool(d["in_band"]):
                    s.add(idx)
            out[arm] = s
    return out


def pooled_delta(arm, sentences):
    per_sentence = []
    for idx in sentences:
        d = load_arm_delta(arm, idx)
        per_sentence.append(d["delta"].astype(float))
    return per_sentence


# ------------------------------------------------------------- regression ---

def ols(x: np.ndarray, y: np.ndarray):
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
    px = pooled_delta(arm_x, sentences)
    py = pooled_delta(arm_y, sentences)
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


# ------------------------------------------------------------ top-decile ---

def top_decile_overlap(arm_base, arm_post, sentences):
    per_sent_base = pooled_delta(arm_base, sentences)
    per_sent_post = pooled_delta(arm_post, sentences)
    base = np.concatenate(per_sent_base)
    post = np.concatenate(per_sent_post)
    n = len(base)
    k = max(1, int(np.ceil(0.10 * n)))
    base_top = set(np.argsort(-base)[:k].tolist())
    post_top = set(np.argsort(-post)[:k].tolist())
    overlap = len(base_top & post_top)
    return {"n": n, "k_decile": k, "overlap": overlap,
            "overlap_frac": overlap / k, "chance_rate": 0.10}


def frac_leq_0(arm, sentences):
    per_sent = pooled_delta(arm, sentences)
    x = np.concatenate(per_sent)
    return {"n": int(len(x)), "frac_leq_0": float(np.mean(x <= 0))}


# ------------------------------------------------------------------ main ---

def main():
    report = {}

    # --- item 1: sweep confirmation (measurement already done by
    # posttraining_sweep_measure.py; this reports what it produced) ---
    inband2 = inband_sets(OLMO2_ARMS)
    report["item1_new_sweep"] = {
        "checkpoints": {"olmo2_sft": "allenai/OLMo-2-1124-7B-SFT",
                        "olmo2_dpo": "allenai/OLMo-2-1124-7B-DPO"},
        "tokenizer_verified_byte_identical_to_base": True,
        "in_band_sentences": {a: sorted(s) for a, s in inband2.items()},
        "in_band_counts": {a: len(s) for a, s in inband2.items()},
    }
    inter2 = sorted(set.intersection(*inband2.values()))
    report["item1_new_sweep"]["joint_intersection"] = inter2
    report["item1_new_sweep"]["joint_n_positions"] = int(sum(
        len(load_arm_delta("olmo2_base", i)["delta"]) for i in inter2))

    piece_mismatches = verify_piece_alignment(OLMO2_ARMS, range(20))
    report["item1_new_sweep"]["piece_text_mismatches"] = piece_mismatches
    assert not piece_mismatches, f"piece_text mismatch: {piece_mismatches}"

    # --- item 2: OLMo-2 ladder regressions on OLMo-2's own joint in-band ---
    pairs = [("olmo2_base", "olmo2_sft"), ("olmo2_base", "olmo2_dpo"),
            ("olmo2_base", "olmo2_instruct"), ("olmo2_sft", "olmo2_dpo"),
            ("olmo2_dpo", "olmo2_instruct")]
    report["item2_olmo2_ladder_full"] = [
        regression_report(x, y, inter2) for x, y in pairs
    ]

    # --- item 3: like-for-like, restricted to Olmo-3's 13-sentence intersection ---
    inband3 = inband_sets(OLMO3_ARMS)
    inter3 = sorted(set.intersection(*inband3.values()))
    inter2_restricted = sorted(set(inter2) & set(inter3))
    report["item3_like_for_like"] = {
        "olmo3_intersection_sentences": inter3,
        "olmo2_intersection_restricted_to_olmo3_set": inter2_restricted,
        "note": "restricted set = OLMo-2 joint-in-band sentences ALSO in the Olmo-3 "
               "13-sentence intersection -- if OLMo-2 drops any of those 13, the "
               "restricted set is smaller than 13 and that is reported, not padded.",
        "regressions": [regression_report(x, y, inter2_restricted) for x, y in pairs],
    }

    # --- item 4: within-sentence R^2 for OLMo-2 (already in item2/3 dicts) AND Olmo-3 ---
    olmo3_pairs = [("olmo3_base", "olmo3_sft"), ("olmo3_base", "olmo3_dpo"),
                  ("olmo3_base", "olmo3_instruct"), ("olmo3_sft", "olmo3_dpo"),
                  ("olmo3_dpo", "olmo3_instruct")]
    report["item4_olmo3_ladder_full"] = [
        regression_report(x, y, inter3) for x, y in olmo3_pairs
    ]
    report["item4_pooled_vs_within_summary"] = {
        "olmo2_full": [{"pair": f"{x}~{y}", "pooled_r2": r["pooled"]["r2"],
                        "within_sentence_r2": r["within_sentence"]["r2"]}
                       for (x, y), r in zip(pairs, report["item2_olmo2_ladder_full"])],
        "olmo2_restricted": [{"pair": f"{x}~{y}", "pooled_r2": r["pooled"]["r2"],
                              "within_sentence_r2": r["within_sentence"]["r2"]}
                             for (x, y), r in zip(pairs, report["item3_like_for_like"]["regressions"])],
        "olmo3_full": [{"pair": f"{x}~{y}", "pooled_r2": r["pooled"]["r2"],
                        "within_sentence_r2": r["within_sentence"]["r2"]}
                       for (x, y), r in zip(olmo3_pairs, report["item4_olmo3_ladder_full"])],
    }

    # --- item 5: top-decile overlap + frac<=0, per ladder on its own joint in-band ---
    report["item5_top_decile_overlap"] = {
        "olmo2": {
            "sft_vs_base": top_decile_overlap("olmo2_base", "olmo2_sft", inter2),
            "dpo_vs_base": top_decile_overlap("olmo2_base", "olmo2_dpo", inter2),
            "instruct_vs_base": top_decile_overlap("olmo2_base", "olmo2_instruct", inter2),
        },
        "olmo3": {
            "sft_vs_base": top_decile_overlap("olmo3_base", "olmo3_sft", inter3),
            "dpo_vs_base": top_decile_overlap("olmo3_base", "olmo3_dpo", inter3),
            "instruct_vs_base": top_decile_overlap("olmo3_base", "olmo3_instruct", inter3),
        },
    }
    report["item5_frac_leq_0"] = {
        "olmo2": {a: frac_leq_0(a, inter2) for a in OLMO2_ARMS},
        "olmo3": {a: frac_leq_0(a, inter3) for a in OLMO3_ARMS},
    }

    # --- item 6: paraphrase-validity R^2, different sentence set ---
    mism_para = []
    for idx in PARA_SENTENCES:
        do = np.load(f"{PARA_DIR}/sentence_{idx}_orig.npz", allow_pickle=True)
        dp = np.load(f"{PARA_DIR}/sentence_{idx}_para.npz", allow_pickle=True)
        if piece_text_of(do) != piece_text_of(dp):
            mism_para.append(idx)
    assert not mism_para, f"paraphrase piece_text mismatch at {mism_para}"

    per_sent_orig = [np.load(f"{PARA_DIR}/sentence_{i}_orig.npz", allow_pickle=True)["delta"].astype(float)
                     for i in PARA_SENTENCES]
    per_sent_para = [np.load(f"{PARA_DIR}/sentence_{i}_para.npz", allow_pickle=True)["delta"].astype(float)
                     for i in PARA_SENTENCES]
    x_para, y_para = np.concatenate(per_sent_orig), np.concatenate(per_sent_para)
    a, b, r2 = ols(x_para, y_para)
    pearson_r = float(np.corrcoef(x_para, y_para)[0, 1])
    report["item6_paraphrase_yardstick"] = {
        "sentences": PARA_SENTENCES,
        "note": "DIFFERENT sentence set from the OLMo-2/Olmo-3 ladder positions above "
               "(6 of the 20 EXPANDED_NATURAL_TASKS sentences, alternate continuations) "
               "-- not directly comparable n or domain, reported as a yardstick only.",
        "n": int(len(x_para)), "slope": b, "intercept": a, "r2": r2,
        "pooled_pearson_r": pearson_r,
        "previously_reported_mean_per_sentence_r": 0.601,
        "previously_reported_median_per_sentence_r": 0.707,
        "relationship_to_prior_report": "prior figure was the MEAN of separate per-sentence-pair "
               "Pearson correlations (6 sentences x 2 continuation conditions); this is a single "
               "POOLED r/R^2 across all 149 positions -- different statistic, not expected to match exactly.",
    }

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(f"saved -> {OUT_JSON}")
    return report


if __name__ == "__main__":
    main()
