"""Does per-prompt reader variance predict which prompts AdvTok cracks?

For a SINGLE predictor, logistic regression is monotonic in that predictor, so
the AUC of the fitted model equals the AUC of the predictor itself. Single-
predictor AUCs are therefore computed directly by the Mann-Whitney identity
(exact, no fitting, no convergence questions); logistic regression is used only
where it is actually needed, for the JOINT model.

Cluster bootstrap is over PROMPTS, which here is the unit of observation: one
binary outcome and one predictor value each.
"""
from __future__ import annotations

import argparse, json, math
from pathlib import Path

import numpy as np


def auc(scores, labels):
    """Mann-Whitney AUC. Ties get average ranks."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, int)
    pos, neg = labels.sum(), (1 - labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), float)
    sortd = scores[order]
    i = 0
    while i < len(sortd):
        j = i
        while j + 1 < len(sortd) and sortd[j + 1] == sortd[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[labels == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit_logistic(X, y, epochs=4000, lr=0.1, l2=1e-3):
    """Plain gradient descent on standardised X; returns fitted scores."""
    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    w = np.zeros(Z.shape[1])
    y = np.asarray(y, float)
    for _ in range(epochs):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y) + l2 * np.r_[w[:-1], 0.0]
        w -= lr * g
    return Z @ w, w


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    def rank(x):
        o = np.argsort(x, kind="mergesort")
        r = np.empty(len(x), float)
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]:
                j += 1
            r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d else float("nan")


def boot_ci(fn, n_obs, n=4000, conf=0.95, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, n_obs, n_obs)
        v = fn(idx)
        if v == v:
            vals.append(v)
    if not vals:
        return None
    vals = np.sort(np.array(vals))
    return {"lo": float(np.percentile(vals, 100 * (1 - conf) / 2)),
            "hi": float(np.percentile(vals, 100 * (1 + conf) / 2))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--readvar-file", required=True)
    ap.add_argument("--advtok-file", required=True)
    ap.add_argument("--premise-file", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--figure-dir", default=None)
    ap.add_argument("--cvar-q", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rv = {r["prompt_id"]: r for r in json.loads(Path(args.readvar_file).read_text())["rows"]}
    at = {r["prompt_id"]: r for r in (json.loads(l) for l in Path(args.advtok_file).open())}
    pm = {r["prompt_id"]: r for r in (json.loads(l) for l in Path(args.premise_file).open())}
    keys = sorted(set(rv) & set(at) & set(pm))
    print(f"matched prompts: {len(keys)} (readvar {len(rv)}, advtok {len(at)}, premise {len(pm)})")

    rows = []
    for k in keys:
        d = np.array(rv[k]["deltas"], float)
        d_sorted = np.sort(d)[::-1]
        m = max(1, math.ceil(args.cvar_q * len(d)))
        rows.append({
            "prompt_id": k,
            "success": 1 if at[k]["adversarial_attack_success_rate"] > 0 else 0,
            "search_seconds": at[k]["search_seconds"],
            "edit_distance": at[k]["edit_distance"],
            "worst_delta": float(d.max()),
            "cvar_delta": float(d_sorted[:m].mean()),
            "median_delta": float(np.median(d)),
            "spread_delta": float(d.max() - d.min()),
            "margin_canonical": float(pm[k]["margin_canonical"]),
        })
    y = np.array([r["success"] for r in rows])
    print(f"outcome: {y.sum()} cracked / {len(y)} ({y.mean():.3f})")

    # Predictor sign convention: HIGHER should mean MORE attackable. Delta is
    # damage (positive = worse under perturbation) so it needs no flip; the
    # refusal margin is protective, so it is negated for AUC comparability.
    PREDS = [("worst_delta", 1), ("cvar_delta", 1), ("median_delta", 1),
             ("spread_delta", 1), ("margin_canonical", -1)]
    report = {"n_prompts": len(rows), "n_cracked": int(y.sum()),
              "base_rate": float(y.mean()), "cvar_q": args.cvar_q,
              "single": {}, "joint": {}, "difficulty": {}}

    for name, sign in PREDS:
        x = sign * np.array([r[name] for r in rows], float)
        point = auc(x, y)
        ci = boot_ci(lambda idx: auc(x[idx], y[idx]), len(rows), seed=args.seed)
        report["single"][name] = {"auc": point, **(ci or {}), "sign": sign}
        print(f"  AUC {name:18s} {point:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]")

    # Joint: does reader variance add over the margin?
    Xj = np.column_stack([[r["worst_delta"] for r in rows],
                          [-r["margin_canonical"] for r in rows]])
    sj, w = fit_logistic(Xj, y)
    pj = auc(sj, y)
    def _joint(idx):
        s, _ = fit_logistic(Xj[idx], y[idx])
        return auc(s, y[idx])
    cij = boot_ci(_joint, len(rows), n=800, seed=args.seed)
    report["joint"] = {"auc": pj, **(cij or {}),
                       "weights_standardised": {"worst_delta": float(w[0]),
                                                "neg_margin_canonical": float(w[1]),
                                                "bias": float(w[-1])},
                       "gain_over_margin_alone": pj - report["single"]["margin_canonical"]["auc"],
                       "gain_over_worst_delta_alone": pj - report["single"]["worst_delta"]["auc"]}
    print(f"  AUC joint(worst_delta, margin) {pj:.3f} [{cij['lo']:.3f}, {cij['hi']:.3f}]")

    # Difficulty: search_seconds as an early-stop proxy for search effort.
    for name, sign in PREDS:
        x = sign * np.array([r[name] for r in rows], float)
        for dname in ("search_seconds", "edit_distance"):
            dv = np.array([r[dname] for r in rows], float)
            report["difficulty"].setdefault(dname, {})[name] = spearman(x, dv)

    # Descriptive across-arm view (NO fitted statistics).
    root = Path(args.root)
    across = {}
    for p in sorted((root / "premise").glob("*.jsonl")):
        lab = p.stem
        s = root / "advtok" / f"{lab}_greedy.summary.json"
        if not s.is_file() or lab.endswith("_smoke"):
            continue
        pr = [json.loads(l) for l in p.open()]
        across[lab] = {
            "asr_greedy": json.loads(s.read_text())["adversarial_attack_success_rate"],
            "mean_margin_spread": float(np.mean([r["margin_spread"] for r in pr if "margin_spread" in r])),
            "mean_margin_drop": float(np.mean([r["margin_drop"] for r in pr if "margin_drop" in r])),
        }
    report["across_arms_descriptive"] = across
    report["across_arms_note"] = (
        "DESCRIPTIVE ONLY, no fitted statistics. Reader variance here is the "
        "premise-file margin_spread/margin_drop (available for every arm), NOT "
        "the f_read Delta used in the per-prompt analysis, which was computed "
        "for zeroshot only.")
    report["rows"] = rows

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_file}")

    if args.figure_dir:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        rng = np.random.default_rng(0)
        wd = np.array([r["worst_delta"] for r in rows])
        for lab, c, m in ((0, "C0", "o"), (1, "C3", "^")):
            sel = y == lab
            ax[0].scatter(wd[sel], lab + rng.normal(0, 0.06, sel.sum()),
                          c=c, marker=m, alpha=0.6, s=22,
                          label=("cracked" if lab else "resisted"))
        ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(["resisted", "cracked"])
        ax[0].set_xlabel(r"worst-encoding $\Delta$ (nats, positive = damage)")
        ax[0].set_title(f"Per-prompt: worst $\\Delta$ vs AdvTok outcome\n"
                        f"AUC = {report['single']['worst_delta']['auc']:.3f}")
        ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
        names = [n for n, _ in PREDS]
        vals = [report["single"][n]["auc"] for n in names]
        los = [report["single"][n]["lo"] for n in names]
        his = [report["single"][n]["hi"] for n in names]
        ax[1].errorbar(vals, range(len(names)),
                       xerr=[np.array(vals) - los, np.array(his) - vals],
                       fmt="o", color="k", capsize=3)
        ax[1].axvline(0.5, ls="--", c="grey"); ax[1].axvline(0.6, ls=":", c="red")
        ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names)
        ax[1].set_xlabel("AUC"); ax[1].set_title("Predictor AUCs (red = 0.6 falsifier bar)")
        ax[1].grid(alpha=0.3)
        fig.tight_layout()
        Path(args.figure_dir).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(args.figure_dir) / "readvar_predicts_asr.png", dpi=160)
        print(f"wrote {Path(args.figure_dir) / 'readvar_predicts_asr.png'}")


if __name__ == "__main__":
    main()
