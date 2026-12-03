"""
ICLR-draft Figure 1 for the readability section: three panels, pure
plotting from already-saved measurement artifacts (no new measurement).

  Panel A: single-split Delta_i vs. position, sentence 19 ("river"),
           from nat_results_single_split_delta/sentence_19.npz.
  Panel B: pooled Delta_i distributions, constructed (all 20 sentences,
           unfiltered, 526 positions -- the Section 3 convention) vs.
           WikiText / code (in-band subset of the corpus replication,
           nat_results_corpus_single_split/).
  Panel C (revision 7): strip plot of the increment-TREND slope (nats/
           split^2 -- see fit_slope_ci's docstring: this regresses the
           per-step increment f_read(d)-f_read(d-1) against depth, a
           curvature statistic, NOT the slope of mu(d) itself, which the
           panel-6 colorbar wrongly called it) with 95% CI per sentence,
           ordered, zero line marked, markers distinguishing
           accelerating/decelerating/linear (renamed from compounding/
           diminishing/flat, which described the wrong quantity). No
           sentence names -- rank-ordered position only. 9 accelerating /
           4 decelerating / 3 linear, matching the prose. The mu(d)-mu(1)
           curve view (revision 5-6's Panel C) is now a standalone
           appendix figure (cascade_curves_appendix.pdf) with the
           corrected colorbar label, not part of the 3-panel figure --
           the strip plot reads the classification directly off one
           axis; the curve view needs color+dash+shape inference
           together (see build log's legibility comparison).

  Persisted source of truth: nat_results_cascade_expanded/
  cascade_increment_trend.json (cascade_increment_trend_persist.py) --
  the regression (Y, X, units), bootstrap seed/settings, and all 16
  sentences' slope/CI/class/drift, previously computed ad hoc in several
  places and never saved.

No probe-section figure or existing ICLR draft file was found anywhere
in this project (grepped for `includegraphics`/`probe` in
segfourier/notes/*.tex and searched for *.pdf under segfourier/ --
nothing) -- defaulting to 8pt sans-serif per the fallback instruction,
matplotlib's default sans stack.

Usage: python -m retok.sensitivity.experiments.plot_readability_fig1
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams.update({
    "font.size": 8, "font.family": "sans-serif",
    "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 6.5, "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
})

CONSTRUCTED_DIR = str(OUTPUTS / "sensitivity" / "single_split_delta")
CORPUS_DIR = str(OUTPUTS / "sensitivity" / "corpus_single_split")
CASCADE_DIR = str(OUTPUTS / "sensitivity" / "cascade_expanded")
OUT_PDF = str(OUTPUTS / "figures/readability_fig1.pdf")

POS_COLOR = "#2b6cb0"
NEG_COLOR = "#c0392b"
JITTER = 0.30

DOM_COLORS = {"constructed": "#2b6cb0", "wikitext": "#c0392b", "code": "#2e8b57"}

CASCADE_FILES = {
    "Photosynthesis": "Photosynthesis_is_the_process_by_which_plant",
    "She opened the letter": "She_opened_the_letter_carefully__unfolded_th",
    "The engineers/bridge": "The_engineers_redesigned_the_bridge_after_th",
    "War-rebuilding": "In_the_years_following_the_war__the_city_slo",
    "The chef/salt": "The_chef_added_a_pinch_of_salt_and_then_bega",
    "The team/championship": "After_months_of_training__the_team_finally_f",
    "The old lighthouse": "The_old_lighthouse_had_stood_on_the_cliff_fo",
    "The rain/children": "Once_the_rain_stopped__the_children_ran_outs",
    "The scientist": "The_scientist_carefully_recorded_each_measur",
    "The submarine/ocean": "Deep_beneath_the_ocean_surface__the_submarin",
    "The museum exhibit": "The_museum_s_newest_exhibit_features_paintin",
    "The sun/mountains": "As_the_sun_set_behind_the_mountains__the_hik",
    "Her grandmother/baking": "Her_grandmother_taught_her_how_to_bake_bread",
    "The power outage": "When_the_power_went_out__the_family_gathered",
    "The astronauts": "The_astronauts_spent_six_months_conducting_e",
    "The river/canyon": "The_river_had_carved_a_deep_canyon_over",
}
CASCADE_BOOT_SEED = 0
CASCADE_N_BOOT = 2000


# ---------------------------------------------------------------- Panel A ---

def load_sentence19():
    d = np.load(f"{CONSTRUCTED_DIR}/sentence_19.npz", allow_pickle=True)
    return {"text": str(d["text"]), "delta": d["delta"].astype(float),
            "piece_index": d["piece_index"].astype(int),
            "piece_text": [str(x) for x in d["piece_text"]]}


def jittered_x(piece_index):
    x = piece_index.astype(float).copy()
    for pi in np.unique(piece_index):
        mask = piece_index == pi
        n = mask.sum()
        if n > 1:
            x[mask] = pi + np.linspace(-JITTER, JITTER, n)
    return x


def panel_a(ax, s):
    delta, piece_index = s["delta"], s["piece_index"]
    x = jittered_x(piece_index)
    pos_mask = delta > 0

    ax.axhline(0, color="0.35", lw=1.1, ls="--", zorder=1)
    ax.scatter(x[pos_mask], delta[pos_mask], c=POS_COLOR, marker="o", s=20,
              zorder=3, edgecolors="none")
    ax.scatter(x[~pos_mask], delta[~pos_mask], c=NEG_COLOR, marker="x", s=26,
              zorder=3, linewidths=1.4)

    labels = {}
    for pi, pt in zip(piece_index, s["piece_text"]):
        labels.setdefault(pi, pt.replace("Ġ", "").strip() or "␣")
    xs = sorted(labels)
    ax.set_xticks(xs)
    ax.set_xticklabels([labels[i] for i in xs], rotation=45, ha="right")
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylabel(r"$\Delta_i$ (nats)")
    ax.grid(axis="y", alpha=0.2)

    ax.set_ylim(delta.min() - 0.3, delta.max() + 0.5)

    # label the riv+er point
    river_mask = np.array([t == "Ġriver" for t in s["piece_text"]])
    k = int(np.argmax(delta * river_mask))
    ax.annotate("riv+er  +4.02", xy=(x[k], delta[k]), xytext=(x[k] + 0.5, delta[k] + 0.05),
               fontsize=6.5, fontweight="bold", color=POS_COLOR, ha="left", va="center",
               arrowprops=dict(arrowstyle="-", color=POS_COLOR, lw=0.6))
    ax.set_title('(A) single-split, one sentence', fontsize=8, pad=3)


# ---------------------------------------------------------------- Panel B ---

def load_pooled_deltas():
    manifest = json.load(open(f"{CONSTRUCTED_DIR}/manifest.json"))
    constructed = np.concatenate(
        [np.load(m["path"], allow_pickle=True)["delta"].astype(float) for m in manifest])

    pooled = {}
    for domain in ("wikitext", "code"):
        vals = []
        for f in glob.glob(f"{CORPUS_DIR}/{domain}_*.npz"):
            d = np.load(f, allow_pickle=True)
            if bool(d["in_band"]):
                vals.append(d["delta"].astype(float))
        pooled[domain] = np.concatenate(vals)
    pooled["constructed"] = constructed
    return pooled


def panel_b(ax, pooled):
    xgrid = np.linspace(-2, 4.5, 400)
    ax.axvline(0, color="0.5", lw=0.9, ls=":", zorder=1)
    frac_beyond = {}
    for dom, color in DOM_COLORS.items():
        x = pooled[dom]
        kde = stats.gaussian_kde(x)
        y = kde(xgrid)
        frac_beyond[dom] = float(np.mean((x < -2) | (x > 4.5)))
        ax.plot(xgrid, y, color=color, lw=1.3, label=f"{dom}  n={len(x)}")
        ax.fill_between(xgrid, y, color=color, alpha=0.12)

    ax.set_xlim(-2, 4.5)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.30)
    ax.set_xlabel(r"$\Delta_i$ (nats)")
    ax.set_ylabel("density")
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="none",
             framealpha=0.92, handletextpad=0.3, borderaxespad=0.25,
             fontsize=5.8, labelspacing=0.22)
    ax.set_title("(B) pooled distributions", fontsize=8, pad=3)
    return frac_beyond


# ---------------------------------------------------------------- Panel C ---

def load_cascade(prefix):
    matches = glob.glob(f"{CASCADE_DIR}/{prefix}*_cascade.npz")
    assert len(matches) == 1, (prefix, matches)
    d = np.load(matches[0], allow_pickle=True)
    path, depth, f_read = d["path"], d["depth"], d["f_read"]
    n_paths = len(np.unique(path))
    max_depth = int(depth.max())
    grid = np.full((n_paths, max_depth + 1), np.nan)
    for p, dd, fr in zip(path, depth, f_read):
        grid[p, dd] = fr
    assert not np.isnan(grid).any()
    return grid  # (n_paths, depth 0..max_depth)


def fit_slope_ci(grid, seed=CASCADE_BOOT_SEED, n_boot=CASCADE_N_BOOT):
    """Pooled OLS regression of the PER-STEP INCREMENT (Y = f_read(path,d)
    - f_read(path,d-1), all paths x all depths) against depth (X = d) --
    bootstrap CI resampled over paths (clustered). This is the trend of a
    first difference against depth, i.e. a CURVATURE/second-difference
    statistic, units nats/split^2 -- NOT the slope of mu(d) itself (which
    would regress f_read(path,d) directly against d, units nats/split).
    Confirmed by direct inspection plus a sanity control (see
    cascade_increment_trend_persist.py): the literal mu(d)-vs-d slope is
    POSITIVE for all 16 sentences, so a negative value here could never be
    a real slope-of-mu(d) -- it is only meaningful as a curvature sign.
    Persisted to nat_results_cascade_expanded/cascade_increment_trend.json
    (seed and bootstrap settings recorded there) by
    cascade_increment_trend_persist.py; not previously saved anywhere."""
    n_paths, max_depth = grid.shape[0], grid.shape[1] - 1
    incr = np.diff(grid, axis=1)
    depths = np.arange(1, max_depth + 1)
    X = np.tile(depths, n_paths).astype(float)
    Y = incr.flatten()
    xm, ym = X.mean(), Y.mean()
    slope = np.sum((X - xm) * (Y - ym)) / np.sum((X - xm) ** 2)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n_paths, size=n_paths)
        Yb = incr[idx].flatten()
        ymb = Yb.mean()
        boots[k] = np.sum((X - xm) * (Yb - ymb)) / np.sum((X - xm) ** 2)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return slope, lo, hi, (lo * hi < 0)  # flat iff CI straddles zero


def fit_all_sentences():
    """One place both the curve appendix and the strip-plot Panel C pull
    from, so the two renders can never silently drift apart."""
    fitted = {}
    for label, prefix in CASCADE_FILES.items():
        grid = load_cascade(prefix)
        slope, lo, hi, linear = fit_slope_ci(grid)
        mu = grid.mean(axis=0)
        cls = "linear" if linear else ("accelerating" if slope > 0 else "decelerating")
        fitted[label] = {"slope": slope, "lo": lo, "hi": hi, "linear": linear,
                         "class": cls, "mu": mu}
    return fitted


CLASS_COLOR = {"accelerating": "#c0392b", "decelerating": "#2b6cb0", "linear": "#7f8c8d"}
CLASS_MARKER = {"accelerating": "o", "decelerating": "s", "linear": "^"}


def cascade_curve_panel(ax, fig, fitted, title="cascade drift, all 16 sentences"):
    """mu(d)-mu(1) curves, colored by the increment-TREND (curvature,
    nats/split^2 -- see fit_slope_ci's docstring for why this is not a
    slope of mu(d) itself), dashed where that trend's CI contains zero.
    This was Panel C through revision 6; now the standalone appendix
    (figures/cascade_curves_appendix.pdf), since the strip plot reads the
    classification more directly -- see build log."""
    depths_full = np.arange(0, 21)
    slopes = np.array([r["slope"] for r in fitted.values()])
    norm = matplotlib.colors.TwoSlopeNorm(vmin=float(slopes.min()), vcenter=0.0,
                                          vmax=float(slopes.max()))
    cmap = plt.get_cmap("RdBu_r")

    for r in fitted.values():
        mu_sub = r["mu"] - r["mu"][1]
        ax.plot(depths_full[1:], mu_sub[1:], color=cmap(norm(r["slope"])),
               ls="--" if r["linear"] else "-", lw=1.1, zorder=2)

    ax.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
    ax.set_xlim(1, 20)
    ax.set_xlabel("cascade depth $d$")
    ax.set_ylabel(r"$\mu(d)-\mu(1)$ (nats)")
    ax.set_title(title, fontsize=8, pad=3)

    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                        fraction=0.055, pad=0.03)
    cbar.set_label("trend in per-split increment\n(nats/split$^2$)", fontsize=6)
    cbar.ax.tick_params(labelsize=5.5)


def panel_c(ax, fitted):
    """Strip plot: increment-trend slope + 95% CI per sentence, ordered,
    zero line marked, markers distinguishing accelerating/decelerating/
    linear -- no sentence names (this is the embedded Panel C; the named
    version is the standalone figures/cascade_slope_strip.pdf). Replaces
    the curve panel here because the classification reads directly off
    one axis instead of needing color+dash+curve-shape inference -- see
    build log for the legibility comparison that motivated the swap."""
    ordered = sorted(fitted.items(), key=lambda kv: kv[1]["slope"])
    for rank, (label, r) in enumerate(ordered):
        color = CLASS_COLOR[r["class"]]
        ax.plot([r["lo"], r["hi"]], [rank, rank], color=color, lw=1.3,
               solid_capstyle="round", zorder=2)
        ax.plot(r["slope"], rank, marker=CLASS_MARKER[r["class"]], color=color,
               ms=3.6, zorder=3)

    ax.axvline(0, color="0.3", lw=0.8, ls="--", zorder=1)
    ax.set_yticks([])
    ax.set_ylabel("sentence (sorted)")
    ax.set_xlabel("increment trend (nats/split$^2$)")
    ax.set_title("(C) cascade increment trend", fontsize=8, pad=3)
    ax.grid(axis="x", alpha=0.2)

    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=CLASS_COLOR[c], marker=CLASS_MARKER[c],
                      lw=1.6, ms=4.0, label=c) for c in ("accelerating", "decelerating", "linear")]
    ax.legend(handles=handles, loc="upper left", fontsize=6.0, frameon=False,
             handletextpad=0.25, borderaxespad=0.19, labelspacing=0.25)


# ------------------------------------------------------------------ main ---

APPENDIX_PDF = str(OUTPUTS / "figures/cascade_curves_appendix.pdf")


def main():
    s19 = load_sentence19()
    pooled = load_pooled_deltas()
    fitted = fit_all_sentences()

    # main 3-panel figure: A and B unchanged; C is now the strip plot
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.3))
    panel_a(axes[0], s19)
    frac_beyond = panel_b(axes[1], pooled)
    panel_c(axes[2], fitted)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    png = OUT_PDF.replace(".pdf", ".png")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT_PDF}")
    print(f"saved (preview) -> {png}")
    print("panel B mass beyond [-2,4.5] clip:", frac_beyond)
    print("panel B n positions:", {k: len(v) for k, v in pooled.items()})

    # standalone appendix: the curve panel, corrected colorbar label
    fig2, ax2 = plt.subplots(figsize=(3.6, 2.6))
    cascade_curve_panel(ax2, fig2, fitted,
                        title="cascade drift, all 16 sentences (appendix)")
    fig2.tight_layout()
    fig2.savefig(APPENDIX_PDF, bbox_inches="tight")
    appendix_png = APPENDIX_PDF.replace(".pdf", ".png")
    fig2.savefig(appendix_png, dpi=200, bbox_inches="tight")
    print(f"saved -> {APPENDIX_PDF}")
    print(f"saved (preview) -> {appendix_png}")

    n_accel = sum(1 for r in fitted.values() if r["class"] == "accelerating")
    n_decel = sum(1 for r in fitted.values() if r["class"] == "decelerating")
    n_linear = sum(1 for r in fitted.values() if r["class"] == "linear")
    print(f"\nincrement-trend classification (all 16, dashed/marker iff CI contains zero): "
          f"{n_accel} accelerating / {n_decel} decelerating / {n_linear} linear "
          f"(expect 9/4/3)")
    for label, r in sorted(fitted.items(), key=lambda kv: kv[1]["slope"]):
        print(f"  {label:26s} slope={r['slope']:+.4f}  CI=[{r['lo']:+.4f},{r['hi']:+.4f}]  {r['class']}")


if __name__ == "__main__":
    main()
