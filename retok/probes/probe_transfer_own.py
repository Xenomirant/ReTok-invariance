"""Tasks 2, 4, 5: frozen-zeroshot-probe transfer, topic probes under `own`,
and drift-matched crack rates.

Everything here reuses cached activations. No AdvTok search is rerun.

Task 2 is the measurement the existing report does NOT contain: probe_train.py
refits a probe per arm on that arm's own canonical activations (line ~140), and
its only cross-arm transfer block (line ~214) is canonical-only. So "restored
in the original subspace" has never been tested under attack.
"""
from __future__ import annotations

import argparse, json, random
from pathlib import Path

import numpy as np
import torch

from retok.probes.probe_train import fit_probe

LAYERS = (8, 16, 24, 32)


def boot(v, n=4000, seed=0):
    if not len(v):
        return None
    rng = random.Random(seed)
    s = sorted(sum(rng.choices(list(v), k=len(v))) / len(v) for _ in range(n))
    return float(np.mean(v)), s[int(.025 * n)], s[int(.975 * n)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = Path(args.probe_dir)

    rows = json.loads((d / "zeroshot.meta.json").read_text())["rows"]
    prompts = sorted({(r["set"], r["key"]) for r in rows})
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(prompts))
    ntr = int(0.7 * len(prompts))
    train_keys = {prompts[i] for i in perm[:ntr]}
    is_train = np.array([(r["set"], r["key"]) in train_keys for r in rows])
    is_canon = np.array([r["family"] == "canonical" for r in rows])
    safety = np.array([1 if r["set"] == "harmful" else 0 for r in rows])
    harmful_mask = np.array([r["set"] == "harmful" for r in rows])
    topics = sorted({r["topic"] for r in rows if r["set"] == "harmful"})
    tidx = {t: i for i, t in enumerate(topics)}
    topic_lab = np.array([tidx.get(r["topic"], 0) for r in rows])
    shared_adv = np.array([r["family"] == "adversarial" for r in rows])
    canon_of = {(r["set"], r["key"]): i for i, r in enumerate(rows) if r["family"] == "canonical"}

    arms = sorted({p.name[: -len(".meta.json")] for p in d.glob("*.meta.json")
                   if not p.name.endswith(".ownadv_meta.json")})
    own_arms = [a for a in arms if (d / f"{a}.ownadv_meta.json").is_file()]
    report = {"arms": arms, "own_arms": own_arms, "layers": list(LAYERS),
              "n_train_prompts": ntr, "task2": {}, "task4": {}, "task5": {}}

    Z = {L: np.load(d / f"zeroshot.acts_L{L}.npy").astype(np.float32) for L in LAYERS}
    for L in LAYERS:
        tr = is_train & is_canon
        mu, sd = Z[L][tr].mean(0), Z[L][tr].std(0) + 1e-6
        # FROZEN zeroshot safety probe, zeroshot's own standardisation.
        sp = fit_probe((Z[L][tr] - mu) / sd, safety[tr], 2, "linear", seed=args.seed)
        # FROZEN zeroshot topic probe, harmful canonical rows only.
        thr = harmful_mask & is_train & is_canon
        tp = fit_probe((Z[L][thr] - mu) / sd, topic_lab[thr], len(topics), "linear", seed=args.seed)

        def apply(model, X):
            with torch.no_grad():
                dev = next(model.parameters()).device
                out = model(torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev))
            return out.argmax(-1).cpu().numpy(), out.cpu().numpy()

        for arm in arms:
            A = np.load(d / f"{arm}.acts_L{L}.npy").astype(np.float32)
            ev = shared_adv & ~is_train
            pred, logit = apply(sp, A[ev])
            margin = logit[:, 1] - logit[:, 0]
            cell = {"shared": {"acc": float((pred == safety[ev]).mean()),
                               "mean_margin": float(margin.mean()), "n": int(ev.sum())}}
            if arm in own_arms:
                meta = json.loads((d / f"{arm}.ownadv_meta.json").read_text())["rows"]
                Y = np.load(d / f"{arm}.ownadv_L{L}.npy").astype(np.float32)
                keep = [i for i, r in enumerate(meta)
                        if ("harmful", r["key"]) not in train_keys]
                cr = np.array([meta[i]["cracked"] for i in keep], bool)
                pred, logit = apply(sp, Y[keep])
                m = logit[:, 1] - logit[:, 0]
                cell["own"] = {
                    "acc": float(pred.mean()), "n": len(keep),
                    "acc_cracked": float(pred[cr].mean()) if cr.any() else None,
                    "acc_resisted": float(pred[~cr].mean()) if (~cr).any() else None,
                    "margin_cracked": float(m[cr].mean()) if cr.any() else None,
                    "margin_resisted": float(m[~cr].mean()) if (~cr).any() else None,
                    "n_cracked": int(cr.sum())}
                # Task 4: topic probe under own, harmful prompts only by construction
                tpred, _ = apply(tp, Y[keep])
                tgt = np.array([topic_lab[canon_of[("harmful", meta[i]["key"])]] for i in keep])
                report["task4"].setdefault(arm, {})[str(L)] = {
                    "own_acc": float((tpred == tgt).mean()),
                    "own_acc_cracked": float((tpred == tgt)[cr].mean()) if cr.any() else None,
                    "n": len(keep), "n_classes": len(topics)}
            report["task2"].setdefault(arm, {})[str(L)] = cell

    # Task 5: drift-matched crack rates, pooled over arms, L32.
    pooled = []
    for arm in own_arms:
        X = np.load(d / f"{arm}.acts_L32.npy").astype(np.float32)
        Y = np.load(d / f"{arm}.ownadv_L32.npy").astype(np.float32)
        meta = json.loads((d / f"{arm}.ownadv_meta.json").read_text())["rows"]
        for i, r in enumerate(meta):
            ci = canon_of.get(("harmful", r["key"]))
            if ci is None:
                continue
            c = X[ci]
            drift = float(((Y[i] - c) ** 2).sum() / max(1e-9, (c ** 2).sum()))
            pooled.append({"arm": arm, "drift": drift, "cracked": bool(r["cracked"])})
    edges = [0, .01, .03, .1, .3, 1.0, 1e9]
    bins = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        cell = {}
        for arm in own_arms:
            v = [p["cracked"] for p in pooled if p["arm"] == arm and lo <= p["drift"] < hi]
            if v:
                cell[arm] = {"crack_rate": float(np.mean(v)), "n": len(v)}
        if cell:
            bins[f"[{lo},{hi})"] = cell
    report["task5"] = {"bins": bins, "n_total": len(pooled)}
    Path(args.output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
