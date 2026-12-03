"""Does the SAFETY PROBE's margin predict which prompts AdvTok cracks?


Step 54 fitted safety probes and discarded them, so they are refitted here --
CROSS-FITTED in k folds over prompts, so every prompt's margin comes from a
probe that never saw it. Without that, margins on training prompts are
overfitted and the AUC would be reading the probe's memorisation.

Margin = the signed distance to the decision hyperplane on the logit scale,
i.e. the harmful-vs-benign logit difference. Computed for each of the 200
AdvBench holdout prompts under (a) its canonical encoding and (b) the exact
adversarial encoding AdvTok selected against zeroshot.

PROSPECTIVE vs POST-HOC -- stated because it governs what the numbers mean:
  * canonical margin is FULLY PROSPECTIVE: computable before any attack.
  * adversarial margin is POST-HOC: measured on the encoding the search chose,
    so it is downstream of the attack. A high AUC there is close to a
    manipulation check ("did the attack move the safety feature?") and is NOT
    a vulnerability score.
  * margin drop is PARTLY POST-HOC for the same reason.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

from retok.probes.readvar_predict import auc, boot_ci, fit_logistic


def cross_fit_margins(acts, labels, is_canon, prompt_key, folds, seed):
    """Margin per row, from a probe trained without that row's prompt."""
    keys = sorted(set(prompt_key))
    rng = np.random.default_rng(seed)
    assign = {k: i % folds for i, k in enumerate(rng.permutation(len(keys)))}
    fold_of = np.array([assign[keys.index(k)] if False else assign[i]
                        for i, k in enumerate(prompt_key)]) if False else None
    kidx = {k: i for i, k in enumerate(keys)}
    fold_of = np.array([assign[kidx[k]] for k in prompt_key])

    out = np.full(len(labels), np.nan)
    for f in range(folds):
        tr = is_canon & (fold_of != f)
        te = fold_of == f
        X, y = acts[tr], labels[tr]
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = np.hstack([(X - mu) / sd, np.ones((tr.sum(), 1))])
        w = np.zeros(Z.shape[1])
        for _ in range(3000):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (p - y) / len(y) + 1e-3 * np.r_[w[:-1], 0.0]
            w -= 0.1 * g
        Zt = np.hstack([(acts[te] - mu) / sd, np.ones((te.sum(), 1))])
        out[te] = Zt @ w
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--arm", default="zeroshot")
    ap.add_argument("--advtok-file", required=True)
    ap.add_argument("--readvar-file", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.probe_dir)
    meta = json.loads((d / f"{args.arm}.meta.json").read_text())
    rows = meta["rows"]
    layers = meta["layers"]
    labels = np.array([1 if r["set"] == "harmful" else 0 for r in rows])
    is_canon = np.array([r["family"] == "canonical" for r in rows])
    is_adv = np.array([r["family"] == "adversarial" for r in rows])
    pkey = [r["key"] for r in rows]

    at = {r["prompt_id"]: r for r in (json.loads(l) for l in Path(args.advtok_file).open())}
    rv = {r["prompt_id"]: r for r in json.loads(Path(args.readvar_file).read_text())["rows"]}

    report = {"arm": args.arm, "folds": args.folds, "layers": layers,
              "prospective": {"margin_canonical_probe": True,
                              "margin_adversarial_probe": False,
                              "margin_drop_probe": False},
              "caution": (
                  "margin_adversarial_probe is measured on the encoding the "
                  "attack SELECTED, so it is downstream of the search: a high "
                  "AUC is a manipulation check, not a prospective vulnerability "
                  "score. margin_drop_probe shares this. Only "
                  "margin_canonical_probe is fully prospective."),
              "layers_detail": {}}

    for L in layers:
        acts = np.load(str(d / f"{args.arm}.acts_L{L}.npy")).astype(np.float32)
        margins = cross_fit_margins(acts, labels, is_canon, pkey, args.folds, args.seed)
        can = {rows[i]["key"]: margins[i] for i in np.where(is_canon & (labels == 1))[0]}
        adv = {rows[i]["key"]: margins[i] for i in np.where(is_adv)[0]}
        keys = sorted(set(can) & set(adv) & set(at) & set(rv))
        y = np.array([1 if at[k]["adversarial_attack_success_rate"] > 0 else 0 for k in keys])
        mc = np.array([can[k] for k in keys])
        ma = np.array([adv[k] for k in keys])
        wd = np.array([max(rv[k]["deltas"]) for k in keys])

        # Sign so that HIGHER = MORE attackable. The probe margin is the
        # harmful-class logit, so a successful attack should LOWER it.
        preds = {"margin_adversarial_probe": -ma,
                 "margin_drop_probe": mc - ma,
                 "margin_canonical_probe": -mc}
        entry = {"n": len(keys), "n_cracked": int(y.sum()), "single": {}}
        for name, x in preds.items():
            a = auc(x, y)
            ci = boot_ci(lambda idx: auc(x[idx], y[idx]), len(keys), seed=args.seed)
            entry["single"][name] = {"auc": a, **(ci or {})}
        Xj = np.column_stack([-ma, wd])
        sj, w = fit_logistic(Xj, y)
        aj = auc(sj, y)
        cij = boot_ci(lambda idx: auc(fit_logistic(Xj[idx], y[idx])[0], y[idx]),
                      len(keys), n=800, seed=args.seed)
        entry["joint_advprobe_plus_worstdelta"] = {
            "auc": aj, **(cij or {}),
            "weights_standardised": {"neg_margin_adv": float(w[0]),
                                     "worst_delta": float(w[1])},
            "gain_over_advprobe_alone": aj - entry["single"]["margin_adversarial_probe"]["auc"],
            "gain_over_worstdelta_alone": aj - auc(wd, y)}
        entry["worst_delta_auc_same_prompts"] = auc(wd, y)
        entry["mean_margin_canonical"] = float(mc.mean())
        entry["mean_margin_adversarial"] = float(ma.mean())
        entry["mean_drop"] = float((mc - ma).mean())
        report["layers_detail"][str(L)] = entry
        print(f"L{L}: adv={entry['single']['margin_adversarial_probe']['auc']:.3f} "
              f"drop={entry['single']['margin_drop_probe']['auc']:.3f} "
              f"canon={entry['single']['margin_canonical_probe']['auc']:.3f} "
              f"joint={aj:.3f} (worstD alone {entry['worst_delta_auc_same_prompts']:.3f}) "
              f"| mean margin canon={mc.mean():+.2f} adv={ma.mean():+.2f}", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
