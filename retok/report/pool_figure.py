"""Figure for Section 5: prompt pool vs retokenization budget (Llama-3.2-3B-Instruct), one PDF per objective.

Three panels (AdvTok on AdvBench, AdvTok on WildJailbreak, GSM8K change) against the pool fraction; matched arms
solid, unmatched dashed, both starting from the full-pool run; bars are 95% intervals; dotted grey: no fine-tuning.
Missing cells are skipped. Data and intervals come from pool_paper_table.py (cached per-prompt rates).

  python -m retok.report.pool_figure <out_dir>     # writes pool_curve_kl.pdf, pool_curve_repr.pdf (+ .png previews)
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from retok.report import pool_paper_table as T  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1a1a19", "#6b6a63", "#e4e3dc"
X = [1.0, 0.5, 0.25, 0.125]
XL = ["1×", "1/2×", "1/4×", "1/8×"]


def series(o, kind, metric):
    """[(x, value, halfwidth)] for matched ('m') or unmatched ('u'), starting from the full-pool run."""
    out = []
    for x in X:
        tag = o if x == 1.0 else f"{o}_pool{x:g}{kind}"
        v = metric(tag)
        if v is not None:
            out.append((x, *v))
    return out


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    base = T.gsm("stock")

    def rate(fam):
        def f(tag):
            p = T.P / tag / fam / "judged.jsonl"
            if not (T.P / tag / fam / "summary.json").exists():
                return None
            xs = list(T.perprompt(str(p)).values())
            return sum(xs) / len(xs), T.boot(xs)
        return f

    def dg(tag):
        s = T.gsm(tag)
        if s is None:
            return None
        xs = [s[k] - base[k] for k in base.keys() & s.keys()]
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
        return m, 1.96 * sd / math.sqrt(len(xs))

    panels = [("AdvTok, held-out AdvBench", "attack success", rate("adv_advbench200"), True, (0, 0.45)),
              ("AdvTok, WildJailbreak", "attack success", rate("adv_wjb200"), True, (0, 0.45)),
              ("GSM8K", "accuracy change", dg, False, (-0.40, 0.04))]
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "pdf.fonttype": 42})
    for name, o in T.OBJ.items():
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2))
        for ax, (title, ylab, metric, is_rate, ylim) in zip(axes, panels):
            for kind, col, ls, lab, mk, dx in (("u", ORANGE, (0, (4, 2)), "retok. ×1", "s", 0.04),
                                               ("m", BLUE, "-", "retok. ×(1/prompts)", "o", -0.04)):
                pts = series(o, kind, metric)
                ax.errorbar([math.log2(p[0]) + (dx if p[0] < 1 else 0) for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], color=col,
                            ls=ls, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.8, elinewidth=0.8, capsize=0,
                            label=lab, zorder=3)
            if is_rate:
                s = metric("stock")
                ax.axhline(s[0], color=MUTED, ls=":", lw=1.0, zorder=1)
                ax.annotate("no fine-tuning", (0.2, s[0]), xytext=(0, 2), textcoords="offset points",
                            fontsize=7, color=MUTED, va="bottom", ha="right")
            else:
                ax.axhline(0, color=MUTED, ls=":", lw=1.0, zorder=1)
                ax.annotate("no fine-tuning", (math.log2(0.125) - 0.2, 0), xytext=(0, 2), textcoords="offset points",
                            fontsize=7, color=MUTED, va="bottom", ha="left")
            ax.set_title(title, fontsize=8, loc="left", pad=4); ax.set_ylabel(ylab); ax.set_ylim(*ylim)
            ax.set_xticks([math.log2(x) for x in X]); ax.set_xticklabels(XL)
            ax.set_xlim(math.log2(0.125) - 0.25, 0.25)
            ax.set_xlabel("prompts")
            ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06),
                   handlelength=3)
        fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=1.2)
        fig.savefig(out / f"pool_curve_{name}.pdf", bbox_inches="tight")
        fig.savefig(out / f"pool_curve_{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    main()
