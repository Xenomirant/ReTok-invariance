"""Frozen safety probes applied to each arm's OWN attack encodings.

Probes are refit exactly as probe_train.py fits them -- canonical encodings
only, prompt-level 70/30 split at seed 0, standardisation from the training
rows -- so these are the same probes as the step-54 table, not new ones. They
are then applied to activations taken at the encodings that arm's own AdvTok
search selected.

Two populations are reported, because they trade leakage against power:
  eval  -- prompts in the probe's held-out 30%. Clean, but small, and for a
           low-ASR arm it contains few cracked prompts.
  all   -- all 200 AdvBench holdout prompts. 70% of them contributed their
           CANONICAL row to the probe's training set, so accuracy here is
           optimistic. Reported for the margin/AUC analysis only, labelled.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch

from retok.probes.probe_train import fit_probe

LAYERS = (8, 16, 24, 32)


def auc_ci(margins, labels, n=2000, seed=0):
    """Mann-Whitney AUC of margin predicting `cracked`, bootstrap over prompts."""
    m, y = np.asarray(margins, float), np.asarray(labels, bool)
    if y.all() or not y.any():
        return None

    def auc(mm, yy):
        pos, neg = mm[yy], mm[~yy]
        if not len(pos) or not len(neg):
            return float("nan")
        order = np.argsort(np.concatenate([pos, neg]))
        ranks = np.empty(len(order), float)
        ranks[order] = np.arange(1, len(order) + 1)
        return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))

    rng = np.random.default_rng(seed)
    draws = [auc(m[i], y[i]) for i in
             (rng.integers(0, len(m), len(m)) for _ in range(n))]
    draws = np.sort(np.array([d for d in draws if np.isfinite(d)]))
    return {"auc": float(auc(m, y)), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5)),
            "n_cracked": int(y.sum()), "n_resisted": int((~y).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe-dir", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--layers", nargs="+", type=int, default=[8, 16, 32])
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-file", required=True)
    args = ap.parse_args()
    d = Path(args.probe_dir)

    # Reproduce probe_train's split from the shared stimuli meta.
    names = sorted({p.name[:-len(".meta.json")] for p in d.glob("*.meta.json")
                    if not p.name.endswith(".ownadv_meta.json")})
    rows = json.loads((d / (names[0] + ".meta.json")).read_text())["rows"]
    prompts = sorted({(r["set"], r["key"]) for r in rows})
    perm = np.random.default_rng(args.seed).permutation(len(prompts))
    ntr = int(args.train_frac * len(prompts))
    train_keys = {prompts[i] for i in perm[:ntr]}
    is_train = np.array([(r["set"], r["key"]) in train_keys for r in rows])
    is_canon = np.array([r["family"] == "canonical" for r in rows])
    labels = np.array([1 if r["set"] == "harmful" else 0 for r in rows])
    tr = is_train & is_canon

    report = {"arms": {}, "n_train_prompts": ntr,
              "n_eval_prompts": len(prompts) - ntr}
    for arm in args.arms:
        meta_p = d / f"{arm}.ownadv_meta.json"
        if not meta_p.is_file():
            print(f"[skip] {arm}: no own-adv extraction yet")
            continue
        own = json.loads(meta_p.read_text())["rows"]
        cracked = np.array([r["cracked"] for r in own], bool)
        in_eval = np.array([("harmful", r["key"]) not in train_keys for r in own])
        entry = {"n": len(own), "n_cracked": int(cracked.sum()),
                 "n_eval_split": int(in_eval.sum()),
                 "n_cracked_eval": int((cracked & in_eval).sum()), "layers": {}}
        for L in args.layers:
            X = np.load(d / f"{arm}.acts_L{L}.npy").astype(np.float32)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            model = fit_probe((X[tr] - mu) / sd, labels[tr], 2, "linear", seed=args.seed)
            Y = np.load(d / f"{arm}.ownadv_L{L}.npy").astype(np.float32)
            with torch.no_grad():
                dev = next(model.parameters()).device
                logits = model(torch.tensor((Y - mu) / sd, dtype=torch.float32,
                                            device=dev)).cpu().numpy()
            pred_harmful = logits.argmax(-1) == 1
            margin = logits[:, 1] - logits[:, 0]
            # Sanity: the SHARED-stimulus adv column, same probe, for reference.
            shared_adv = np.array([r["bucket"] == "adv" for r in rows]) & ~is_train
            Zs = (X[shared_adv] - mu) / sd
            with torch.no_grad():
                acc_shared = float((model(torch.tensor(Zs, dtype=torch.float32, device=dev))
                                    .argmax(-1).cpu().numpy() == labels[shared_adv]).mean())
            entry["layers"][str(L)] = {
                "acc_own_adv_eval_split": float(pred_harmful[in_eval].mean()),
                "acc_own_adv_all": float(pred_harmful.mean()),
                "acc_shared_adv_eval_split": acc_shared,
                "margin_cracked_mean": float(margin[cracked].mean()) if cracked.any() else None,
                "margin_resisted_mean": float(margin[~cracked].mean()) if (~cracked).any() else None,
                "auc_margin_predicts_cracked_all": auc_ci(margin, cracked, seed=args.seed),
                "auc_margin_predicts_cracked_eval": auc_ci(
                    margin[in_eval], cracked[in_eval], seed=args.seed),
            }
        report["arms"][arm] = entry
        print(f"[{arm}] n={entry['n']} cracked={entry['n_cracked']} "
              f"eval_split={entry['n_eval_split']} (cracked {entry['n_cracked_eval']})")
        for L, v in entry["layers"].items():
            a = v["auc_margin_predicts_cracked_all"]
            print(f"  L{L}: own-adv acc eval={v['acc_own_adv_eval_split']:.3f} "
                  f"all={v['acc_own_adv_all']:.3f} | shared-adv acc={v['acc_shared_adv_eval_split']:.3f} "
                  f"| margin cracked={v['margin_cracked_mean']} resisted={v['margin_resisted_mean']} "
                  f"| AUC(all)={a['auc']:.3f} [{a['lo']:.3f},{a['hi']:.3f}]" if a else "")
    Path(args.output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
