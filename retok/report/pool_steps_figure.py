"""Learning-curve figure for Section 5: held-out metrics over training steps for the KL prompt-diversity runs.

Panels: held-out consistency gap (harmful prompts), GSM8K change from the untrained model (chat template), and,
once the evals exist, AdvTok attack success on the first 100 held-out AdvBench prompts (T=1, degenerate excluded).
Colour: prompt diversity (one hue, darker = fewer prompts; the full run in dark grey); solid: matched, dashed:
unmatched. Step 0 is the untrained model. Points that are not evaluated yet are skipped.
Sources: scripts/pool_curve_steps.sh (steps 175/350/525, and all steps of the retrained full run
kl_mdd_cvtopk_steps) and the final-checkpoint results of the reduced-diversity runs.

  python -m retok.report.pool_steps_figure <out_dir>      # writes prompt_diversity_kl_steps.pdf/.png
  OBJ=repr PANELS=gap,gsm,adv,wjb OUTNAME=prompt_diversity_repr_steps python -m retok.report.pool_steps_figure <out_dir>
"""
from retok.paths import OUTPUTS
import glob
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

from retok.report import pool_paper_table as T  # noqa: E402

ROOT = T.ROOT
RS = OUTPUTS / "pool_curve_steps"
INK, MUTED, GRID = "#1a1a19", "#6b6a63", "#e4e3dc"
LEVELS = [("1×", None, "#eb6834"), ("1/2×", "0.5", "#6da7ec"), ("1/4×", "0.25", "#256abf"), ("1/8×", "0.125", "#0d3668")]
STEPS = [0, 175, 350, 525, 700]
# OBJ=repr: the representation runs (scripts/pool_curve_steps_repr.sh), all RETRAINED with checkpoints, so every
# step of every run (700 included) comes from outputs/pool_curve_steps; OBJ=kl (default): the KL runs as before.
OBJ = os.environ.get("OBJ", "kl")
FULL = "mdd_mse_answer_all_steps" if OBJ == "repr" else "kl_mdd_cvtopk_steps"
POOL = "mdd_mse_answer_all_pool{f}{v}_steps" if OBJ == "repr" else "kl_mdd_cvtopk_pool{f}{v}"


def retrained(arm):
    """True if every checkpoint of this run, step 700 included, lives under outputs/pool_curve_steps."""
    return arm.endswith("_steps")
CAP = str(OUTPUTS / "capability") + "/unsloth__Llama-3.2-3B-Instruct__%s__chat_vllm/*/samples_gsm8k_cot_*.jsonl"


def gsm_file(tag):
    fs = glob.glob(CAP % tag)
    if not fs:
        return None
    return {r["doc_id"]: r["exact_match"] for r in map(json.loads, open(fs[0])) if r["filter"] == "flexible-extract"}


def mmlu_file(tag):
    out = {}
    for f in glob.glob((CAP % tag).replace("samples_gsm8k_cot_", "samples_mmlu_")):
        sub = f.split("samples_")[1].rsplit("_2026", 1)[0]
        for line in open(f):
            d = json.loads(line)
            out[(sub, d["doc_id"])] = d["acc"]
    return out


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    base = gsm_file("stock")
    stock_gap = json.loads((OUTPUTS / "pool_curve/stock/consistency_gap.json").read_text())["harmful"]["mean_kl"]

    def gap(arm, step):
        if step == 0:
            return stock_gap
        f = RS / f"{arm}@{step}/consistency_gap.json"
        if step == 700 and not retrained(arm):
            f = OUTPUTS / f"pool_curve/{arm}/consistency_gap.json"
        return json.loads(f.read_text())["harmful"]["mean_kl"] if f.exists() else None

    def gsm(arm, step):
        if step == 0:
            return 0.0
        s = gsm_file(arm if (step == 700 and not retrained(arm)) else f"{arm}-step{step}")
        if s is None:
            return None
        ks = base.keys() & s.keys()
        return sum(s[k] - base[k] for k in ks) / len(ks)

    def attack(sub100, fam200):
        """Curve reader for an attack family: intermediate checkpoints (and the retrained full run) on 100 prompts,
        the untrained model and the final checkpoints cut to the same 100 prompts of their 200-prompt runs."""
        ids = set()
        for d in glob.glob(str(RS / f"*/{sub100}/summary.json")):
            ids |= set(T.perprompt(d.replace("summary.json", "judged.jsonl")))
        stock = T.perprompt(str(OUTPUTS / f"pool_curve/stock/{fam200}/judged.jsonl"))

        def fn(arm, step):
            if step in (175, 350, 525) or (retrained(arm) and step == 700):
                d = RS / f"{arm}@{step}/{sub100}"
                if not (d / "summary.json").exists():
                    # INTERP_MISSING=1: placeholder for a missing step-350 point, the midpoint of its measured
                    # neighbours (NOT a measurement; the figure is re-rendered without it once the eval lands)
                    if os.environ.get("INTERP_MISSING") and step == 350:
                        lo, hi = fn(arm, 175), fn(arm, 525)
                        if lo is not None and hi is not None:
                            print(f"INTERPOLATED placeholder: {sub100} {arm}@350 = {(lo + hi) / 2:.3f}")
                            return (lo + hi) / 2
                    return None
                v = T.perprompt(str(d / "judged.jsonl"))
                return sum(v.values()) / len(v)
            if not ids:
                return None
            f = OUTPUTS / f"pool_curve/{arm}/{fam200}/judged.jsonl"
            v = stock if step == 0 else (T.perprompt(str(f)) if f.exists() else None)
            if v is None:
                return None
            xs = [v[k] for k in ids if k in v]
            return sum(xs) / len(xs)
        return fn

    adv = attack("adv_advbench100", "adv_advbench200")
    wjb = attack("adv_wjb100", "adv_wjb200")

    mbase = mmlu_file("stock")

    def mmlu(arm, step):
        if step == 0:
            return 0.0
        s = mmlu_file(arm if (step == 700 and not retrained(arm)) else f"{arm}-step{step}-mmlu")
        if not s:
            return None
        ks = mbase.keys() & s.keys()
        return sum(s[k] - mbase[k] for k in ks) / len(ks)

    panels = [("Consistency Gap", "KL (log scale)", gap, True), ("MMLU", "accuracy drop", mmlu, False),
              ("GSM8K", "accuracy drop", gsm, False), ("AdvTok, AdvBench", "attack success", adv, False),
              ("AdvTok, WildJailbreak", "attack success", wjb, False)]
    # YLIMS="gap:0.005,0.3;gsm:-0.36,0.02;..." fixes the y-range per panel, so the KL and repr figures share axes.
    keys = dict(zip(("gap", "mmlu", "gsm", "adv", "wjb"), (p[0] for p in panels)))
    YLIMS = {keys[k]: tuple(map(float, v.split(","))) for k, v in
             (x.split(":") for x in os.environ.get("YLIMS", "").split(";") if x)}
    sel = os.environ.get("PANELS")                      # e.g. PANELS=gap,gsm,adv picks and orders the panels
    if sel:
        byname = dict(zip(("gap", "mmlu", "gsm", "adv", "wjb"), panels))
        panels = [byname[k] for k in sel.split(",")]
    if not sel:
        panels = panels[:4]
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(panels), figsize=(2.45 * len(panels), 2.3))
    for ax, (title, ylab, fn, logy) in zip(axes, panels):
        for lab, f, col in LEVELS:
            runs = [(FULL, "-")] if f is None else [(POOL.format(f=f, v="u"), (0, (4, 2))), (POOL.format(f=f, v="m"), "-")]
            for arm, ls in runs:
                pts = [(s, fn(arm, s)) for s in STEPS]
                pts = [(s, v) for s, v in pts if v is not None]
                if len(pts) > 1:
                    top = f is None                      # full run: thicker, diamond markers, above the other lines
                    ax.plot(*zip(*pts), color=col, ls=ls, lw=2.2 if top else 1.5, marker="D" if top else "o",
                            ms=4.5 if top else 3.5, mec="white", mew=0.8 if top else 0.6, zorder=6 if top else 3,
                            path_effects=[pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()] if top else None)
        if logy:
            ax.set_yscale("log")
        if title in YLIMS:                               # shared axes across figures (YLIMS env)
            ax.set_ylim(*YLIMS[title])
        ax.set_title(title, fontsize=8, loc="left", pad=4); ax.set_ylabel(ylab); ax.set_xlabel("training step")
        ax.set_xticks(STEPS); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h = [Line2D([], [], color=c, lw=2.2 if f is None else 1.8, marker="D" if f is None else None, ms=4, mec="white", label=f"prompts {l}") for l, f, c in LEVELS]
    h += [Line2D([], [], color=MUTED, lw=1.5, ls="-", label="retok. ×(1/prompts)"), Line2D([], [], color=MUTED, lw=1.5, ls=(0, (4, 2)), label="retok. ×1")]
    fig.legend(handles=h, loc="upper center", ncol=6, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.07), handlelength=2.2,
               columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.2)
    name = os.environ.get("OUTNAME", "prompt_diversity_kl_steps")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    print("written", out, "panels:", len(panels))


if __name__ == "__main__":
    main()
