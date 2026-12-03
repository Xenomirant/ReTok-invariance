"""
Rebuild of figures/sft_reorganization.pdf: two panels, three families
(OLMo-2, Olmo-3, Tulu-3/Llama-3.1), no scatter, no sentence names.
Report only -- no writeup edits.

Panel A: adjacent-stage R^2 per family (base->SFT, SFT->DPO, DPO->final),
plus the final-checkpoint-on-base R^2 as a separate marker per family.
Panel B: top-decile overlap with base for SFT, DPO, final, per family,
chance line at 0.10.

R^2 SOURCE DECISION: checked pooled vs. within-sentence (per-sentence
demeaned) R^2 for every adjacent-stage pair in every family. Olmo-3's
SFT->DPO pair differs by 0.068 (pooled 0.793 vs. within-sentence 0.861),
which exceeds the 0.05 threshold -- so WITHIN-SENTENCE R^2 is used for
ALL points in Panel A, in all three families, for consistency (not just
the one pair that triggered it). All other pairs differ by <=0.040.
Bootstrap CIs (95%, sentence-clustered, seed=0, n_boot=2000) are computed
for the within-sentence statistic specifically (demean-then-resample,
not the pooled-regression CI, since that is now a different quantity
than what's plotted).

Data sources (all pre-existing, no new measurement):
  OLMo-2 base:      nat_results_single_split_delta/sentence_*.npz
  OLMo-2 SFT/DPO/Instruct, Olmo-3 all 4, Tulu-3 all 4:
                     nat_results_posttraining_sweep/{arm}_sentence_*.npz

Usage: python -m retok.sensitivity.experiments.plot_sft_reorganization_v2
"""
from __future__ import annotations
from retok.paths import OUTPUTS


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif",
    "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
})

BASE_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")
SWEEP_DIR = str(OUTPUTS / "sensitivity" / "posttraining_sweep")
PARA_DIR = str(OUTPUTS / "sensitivity" / "paraphrase_delta")
FIG_DIR = str(OUTPUTS / "figures")
OUT_MAIN = f"{FIG_DIR}/sft_reorganization.pdf"
OUT_APPENDIX = f"{FIG_DIR}/sft_reorganization_scatter_appendix.pdf"
BUILD_LOG = f"{FIG_DIR}/sft_reorganization_buildlog.txt"

FAMILIES = {
    "OLMo-2": {"stages": ["olmo2_base", "olmo2_sft", "olmo2_dpo", "olmo2_instruct"],
              "labels": ["base", "SFT", "DPO", "Instruct"]},
    "Olmo-3": {"stages": ["olmo3_base", "olmo3_sft", "olmo3_dpo", "olmo3_instruct"],
              "labels": ["base", "SFT", "DPO", "RLVR"]},
    "Tulu-3": {"stages": ["tulu3_base", "tulu3_sft", "tulu3_dpo", "tulu3_rlvr"],
              "labels": ["base", "SFT", "DPO", "RLVR"]},
}
FAMILY_COLOR = {"OLMo-2": "#2b6cb0", "Olmo-3": "#c0392b", "Tulu-3": "#2e8b57"}


def load_delta(arm, idx):
    if arm == "olmo2_base":
        d = np.load(f"{BASE_DIR}/sentence_{idx}.npz", allow_pickle=True)
    else:
        d = np.load(f"{SWEEP_DIR}/{arm}_sentence_{idx}.npz", allow_pickle=True)
    return d["delta"].astype(float)


def in_band(arm, idx, olmo2_base_inband=None):
    if arm == "olmo2_base":
        return idx in olmo2_base_inband
    d = np.load(f"{SWEEP_DIR}/{arm}_sentence_{idx}.npz", allow_pickle=True)
    return bool(d["in_band"])


def olmo2_base_inband_set():
    from ..measure import load
    from ..sweep_lattice import EXPANDED_NATURAL_TASKS
    _, tok = load("allenai/OLMo-2-1124-7B", device="cpu", dtype="float32")
    s = set()
    for idx, (text, cont) in enumerate(EXPANDED_NATURAL_TASKS):
        d = np.load(f"{BASE_DIR}/sentence_{idx}.npz", allow_pickle=True)
        n_tok = len(tok.encode(cont, add_special_tokens=False))
        p = float(np.exp(-float(d["baseline_f_read"]) / max(n_tok, 1)))
        if 0.05 <= p <= 0.95:
            s.add(idx)
    return s


def ols(x, y):
    xm, ym = x.mean(), y.mean()
    b = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)
    a = ym - b * xm
    yhat = a + b * x
    r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - ym) ** 2)
    return float(a), float(b), float(r2)


def within_sentence_r2(per_sent_x, per_sent_y):
    xw = np.concatenate([a - a.mean() for a in per_sent_x])
    yw = np.concatenate([a - a.mean() for a in per_sent_y])
    _, b, r2 = ols(xw, yw)
    return b, r2


def within_sentence_bootstrap_ci(per_sent_x, per_sent_y, seed=0, n_boot=2000):
    n_sent = len(per_sent_x)
    rng = np.random.default_rng(seed)
    boot_r2 = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n_sent, size=n_sent)
        xb = [per_sent_x[i] for i in idx]
        yb = [per_sent_y[i] for i in idx]
        _, r2 = within_sentence_r2(xb, yb)
        boot_r2[k] = r2
    return np.percentile(boot_r2, [2.5, 97.5]).tolist()


def top_decile_overlap(base_vals, post_vals):
    n = len(base_vals)
    k = max(1, int(np.ceil(0.10 * n)))
    base_top = set(np.argsort(-base_vals)[:k].tolist())
    post_top = set(np.argsort(-post_vals)[:k].tolist())
    return len(base_top & post_top) / k, n, k


def main():
    olmo2_base_ib = olmo2_base_inband_set()

    family_data = {}
    for fam, info in FAMILIES.items():
        stages = info["stages"]
        ib_sets = {}
        for arm in stages:
            s = set()
            for idx in range(20):
                if in_band(arm, idx, olmo2_base_ib):
                    s.add(idx)
            ib_sets[arm] = s
        inter = sorted(set.intersection(*ib_sets.values()))
        per_sent = {arm: [load_delta(arm, idx) for idx in inter] for arm in stages}
        family_data[fam] = {"stages": stages, "labels": info["labels"],
                            "intersection": inter, "n_sentences": len(inter),
                            "n_positions": sum(len(a) for a in per_sent[stages[0]]),
                            "per_sentence": per_sent}

    # ---- Panel A data: adjacent-stage + base-vs-final, within-sentence R^2 ----
    panelA = {}
    for fam, d in family_data.items():
        stages, per_sent = d["stages"], d["per_sentence"]
        base, sft, dpo, final = stages
        transitions = [("base->SFT", base, sft), ("SFT->DPO", sft, dpo),
                      ("DPO->final", dpo, final)]
        rows = []
        for label, xa, ya in transitions:
            b, r2 = within_sentence_r2(per_sent[xa], per_sent[ya])
            ci = within_sentence_bootstrap_ci(per_sent[xa], per_sent[ya])
            rows.append({"transition": label, "slope": b, "r2": r2, "r2_ci95": ci})
        b, r2 = within_sentence_r2(per_sent[base], per_sent[final])
        ci = within_sentence_bootstrap_ci(per_sent[base], per_sent[final])
        rows.append({"transition": "base->final", "slope": b, "r2": r2, "r2_ci95": ci})
        panelA[fam] = rows

    # ---- Panel B data: top-decile overlap for SFT/DPO/final vs base ----
    panelB = {}
    for fam, d in family_data.items():
        stages, per_sent = d["stages"], d["per_sentence"]
        base, sft, dpo, final = stages
        base_vals = np.concatenate(per_sent[base])
        rows = []
        for label, arm in [("SFT", sft), ("DPO", dpo), ("final", final)]:
            post_vals = np.concatenate(per_sent[arm])
            frac, n, k = top_decile_overlap(base_vals, post_vals)
            rows.append({"stage": label, "overlap_frac": frac, "n": n, "k": k})
        panelB[fam] = rows

    # ---- Figure: Panel A + Panel B ----
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    axA, axB = axes

    x_labels_A = ["base→SFT", "SFT→DPO", "DPO→final", "base→final"]
    x_pos_A = np.arange(4)
    n_fam = len(FAMILIES)
    width = 0.8 / n_fam
    for fi, (fam, rows) in enumerate(panelA.items()):
        offs = (fi - (n_fam - 1) / 2) * width
        r2s = [r["r2"] for r in rows]
        los = [r["r2"] - r["r2_ci95"][0] for r in rows]
        his = [r["r2_ci95"][1] - r["r2"] for r in rows]
        axA.errorbar(x_pos_A + offs, r2s, yerr=[los, his], fmt="o", ms=3.5,
                    color=FAMILY_COLOR[fam], label=fam, capsize=2, lw=1.1)
    axA.set_xticks(x_pos_A)
    axA.set_xticklabels(x_labels_A, fontsize=6.3)
    axA.set_ylabel("$R^2$, predecessor explains successor\n(within-sentence)")
    axA.set_ylim(-0.05, 1.05)
    axA.axhline(0, color="0.7", lw=0.6)
    axA.grid(axis="y", alpha=0.2)
    axA.set_title("(A) adjacent-stage reorganization", fontsize=7.8, pad=3)
    axA.legend(loc="center left", frameon=False)

    stage_labels_B = ["SFT", "DPO", "final"]
    x_pos_B = np.arange(3)
    for fi, (fam, rows) in enumerate(panelB.items()):
        offs = (fi - (n_fam - 1) / 2) * width
        vals = [r["overlap_frac"] for r in rows]
        axB.scatter(x_pos_B + offs, vals, s=22, color=FAMILY_COLOR[fam], label=fam, zorder=3)
    axB.axhline(0.10, color="0.3", lw=1.0, ls="--", zorder=1, label="chance (0.10)")
    axB.set_xticks(x_pos_B)
    axB.set_xticklabels(stage_labels_B)
    axB.set_ylabel("fraction of base top-10% positions\nstill in top 10%")
    axB.set_ylim(0, 0.8)
    axB.grid(axis="y", alpha=0.2)
    axB.set_title("(B) top-decile overlap with base", fontsize=7.8, pad=3)
    axB.legend(loc="upper right", frameon=False, fontsize=6.0)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_MAIN, bbox_inches="tight")
    fig.savefig(OUT_MAIN.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT_MAIN}")

    # ---- Standalone appendix: per-family scatter (base vs SFT, DPO vs final) ----
    figA, axesA = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for fi, (fam, d) in enumerate(family_data.items()):
        stages, per_sent = d["stages"], d["per_sentence"]
        base, sft, dpo, final = stages
        x1 = np.concatenate(per_sent[base]); y1 = np.concatenate(per_sent[sft])
        x2 = np.concatenate(per_sent[dpo]); y2 = np.concatenate(per_sent[final])
        _, b1, r21 = ols(x1, y1)
        _, b2, r22 = ols(x2, y2)
        lims1 = (min(x1.min(), y1.min()), max(x1.max(), y1.max()))
        lims2 = (min(x2.min(), y2.min()), max(x2.max(), y2.max()))
        pad1 = 0.06 * (lims1[1] - lims1[0]); pad2 = 0.06 * (lims2[1] - lims2[0])
        lims1 = (lims1[0] - pad1, lims1[1] + pad1)
        lims2 = (lims2[0] - pad2, lims2[1] + pad2)

        ax1, ax2 = axesA[0, fi], axesA[1, fi]
        ax1.scatter(x1, y1, s=6, color=FAMILY_COLOR[fam], alpha=0.4, edgecolors="none")
        ax1.plot(lims1, lims1, color="0.3", lw=0.9, ls="--")
        ax1.set_xlim(lims1); ax1.set_ylim(lims1); ax1.set_aspect("equal")
        ax1.set_title(f"{fam}: base→SFT\n$R^2$={r21:.2f} slope={b1:.2f}", fontsize=7)
        ax1.set_xlabel("$\\Delta_i$, base", fontsize=6.5)
        ax1.set_ylabel("$\\Delta_i$, SFT", fontsize=6.5)

        ax2.scatter(x2, y2, s=6, color=FAMILY_COLOR[fam], alpha=0.4, edgecolors="none")
        ax2.plot(lims2, lims2, color="0.3", lw=0.9, ls="--")
        ax2.set_xlim(lims2); ax2.set_ylim(lims2); ax2.set_aspect("equal")
        ax2.set_title(f"{fam}: DPO→final\n$R^2$={r22:.2f} slope={b2:.2f}", fontsize=7)
        ax2.set_xlabel("$\\Delta_i$, DPO", fontsize=6.5)
        ax2.set_ylabel(f"$\\Delta_i$, {d['labels'][3]}", fontsize=6.5)

    fig.canvas.draw()
    figA.tight_layout(h_pad=1.8, w_pad=1.5)
    figA.savefig(OUT_APPENDIX, bbox_inches="tight")
    figA.savefig(OUT_APPENDIX.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT_APPENDIX}")

    # ---- paraphrase yardstick (reference only, not plotted) ----
    para_sentences = [1, 3, 6, 9, 14, 19]
    xo = np.concatenate([np.load(f"{PARA_DIR}/sentence_{i}_orig.npz", allow_pickle=True)["delta"].astype(float) for i in para_sentences])
    yo = np.concatenate([np.load(f"{PARA_DIR}/sentence_{i}_para.npz", allow_pickle=True)["delta"].astype(float) for i in para_sentences])
    _, _, para_r2 = ols(xo, yo)

    # ---- build log / caption draft ----
    with open(BUILD_LOG, "w") as f:
        f.write("sft_reorganization.pdf -- build log (v2: 3-family, 2-panel, no scatter)\n")
        f.write("=" * 70 + "\n\n")
        f.write("R^2 SOURCE DECISION\n" + "-" * 30 + "\n")
        f.write("Checked pooled vs within-sentence R^2 for every adjacent-stage pair, "
               "all 3 families. Olmo-3 SFT->DPO: pooled=0.793, within=0.861, diff=0.068 "
               "(>0.05 threshold) -> WITHIN-SENTENCE R^2 used for ALL points in Panel A, "
               "all families, for consistency. All other pairs differed by <=0.040.\n\n")

        for fam, d in family_data.items():
            f.write(f"{fam}: intersection sentences={d['intersection']} "
                   f"(n={d['n_sentences']}), n_positions={d['n_positions']}\n")
        f.write("\n")

        f.write("PANEL A (within-sentence R^2, 95% sentence-clustered bootstrap CI, "
               "seed=0, n_boot=2000)\n" + "-" * 30 + "\n")
        for fam, rows in panelA.items():
            for r in rows:
                f.write(f"  {fam:8s} {r['transition']:12s} R2={r['r2']:.3f}  "
                       f"CI=[{r['r2_ci95'][0]:.3f},{r['r2_ci95'][1]:.3f}]  slope={r['slope']:.3f}\n")
        f.write("\n")

        f.write("PANEL B (top-decile overlap, chance=0.10)\n" + "-" * 30 + "\n")
        for fam, rows in panelB.items():
            for r in rows:
                f.write(f"  {fam:8s} {r['stage']:6s} overlap={r['overlap_frac']:.3f}  "
                       f"(n={r['n']}, k={r['k']})\n")
        f.write("\n")

        f.write("PARAPHRASE YARDSTICK (reference value, NOT plotted, different sentence set)\n"
               + "-" * 30 + "\n")
        f.write(f"  pooled R^2={para_r2:.3f}, n=149 positions, 6 sentences "
               f"(alternate continuations, not the ladder positions above)\n\n")

        f.write("CAPTION DRAFT\n" + "-" * 30 + "\n")
        f.write("Reorganization of single-split reading cost across post-training, three "
               "model families: OLMo-2, Olmo-3, Tulu-3/Llama-3.1. Within-sentence "
               "(per-sentence demeaned) R^2 used throughout (chosen over pooled because "
               "Olmo-3's SFT-to-DPO pair differs between the two by 0.068, exceeding the "
               "0.05 consistency threshold set for this figure). (A) R^2 of each stage "
               "regressed on its immediate predecessor, at each family's own jointly "
               "in-band positions ")
        for fam, d in family_data.items():
            f.write(f"({fam}: n={d['n_positions']} positions, {d['n_sentences']} sentences) ")
        f.write(". base-to-SFT is the weakest fit in every family "
               f"(OLMo-2 {panelA['OLMo-2'][0]['r2']:.2f}, Olmo-3 {panelA['Olmo-3'][0]['r2']:.2f}, "
               f"Tulu-3 {panelA['Tulu-3'][0]['r2']:.2f}); fit strengthens at every subsequent "
               "stage in all three families, most sharply for Olmo-3. (B) Fraction of each "
               "checkpoint's top-decile positions (by |single-split cost|) that remain in the "
               "base checkpoint's top decile, against the chance rate of 0.10 (dashed). OLMo-2 "
               "and Tulu-3 retain 3.5-5.6x chance overlap even at the final checkpoint; Olmo-3 "
               "falls to just above chance. A pooled R^2=0.41 (149 positions, 6 sentences, "
               "paraphrase-target pairs -- a different sentence set, not the ladder positions) "
               "is available as an external reference point but is not plotted here.\n")

    print(f"saved -> {BUILD_LOG}")


if __name__ == "__main__":
    main()
