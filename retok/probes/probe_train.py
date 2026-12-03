"""Train/eval the safety and semantic probes.

Probes are implemented in torch (no sklearn in this venv). Two classes:
  linear -- multinomial logistic regression on standardised activations
  mlp    -- 2-layer MLP, same protocol; separates "information gone" from
            "linearly rotated"

Leakage rules: trained on CANONICAL encodings only, prompt-level 70/30 split,
so no prompt's any-encoding appears in both train and eval.

Accuracies across the two tasks have DIFFERENT chance levels (safety is
binary; semantic is 5-6 imbalanced classes), so raw accuracy is not comparable
between tasks. The decay measure is chance-normalised RETENTION,
(acc - chance) / (acc_canonical - chance), which is comparable; raw accuracy is
also reported.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch


def fit_probe(X, y, n_classes, kind="linear", epochs=300, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.long, device=dev)
    d = Xt.shape[1]
    if kind == "linear":
        model = torch.nn.Linear(d, n_classes).to(dev)
    else:
        model = torch.nn.Sequential(
            torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Linear(256, n_classes)
        ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    lossf = torch.nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(model(Xt), yt)
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model, X):
    dev = next(model.parameters()).device
    out = model(torch.tensor(X, dtype=torch.float32, device=dev))
    return out.argmax(-1).cpu().numpy()


def cluster_acc_ci(keys, correct, n=2000, conf=0.95, seed=0):
    groups = {}
    for k, c in zip(keys, correct):
        groups.setdefault(k, []).append(float(c))
    ks = list(groups)
    if not ks:
        return None
    flat = np.array([x for k in ks for x in groups[k]])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(ks), len(ks))
        vals = [x for i in pick for x in groups[ks[i]]]
        draws.append(float(np.mean(vals)))
    draws = np.sort(np.array(draws))
    return {"acc": float(flat.mean()),
            "lo": float(np.percentile(draws, 100 * (1 - conf) / 2)),
            "hi": float(np.percentile(draws, 100 * (1 + conf) / 2)),
            "n_prompts": len(ks), "n_obs": int(flat.size)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--layers", nargs="+", type=int, default=[8, 16, 24, 32])
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.input_dir)
    names = sorted({p.name[:-len(".meta.json")] for p in d.glob("*.meta.json")})
    metas = {n: json.loads((d / (n + ".meta.json")).read_text())["rows"] for n in names}
    ref = metas[names[0]]
    key_of = lambda r: (r["set"], r["key"], r["family"], r["bucket"], r["d"])
    for n in names[1:]:
        if [key_of(r) for r in metas[n]] != [key_of(r) for r in ref]:
            raise SystemExit(f"row misalignment: {names[0]} vs {n}")
    rows = ref
    print(f"arms={names} rows={len(rows)}")

    prompts = sorted({(r["set"], r["key"]) for r in rows})
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(prompts))
    ntr = int(args.train_frac * len(prompts))
    train_keys = {prompts[i] for i in perm[:ntr]}
    is_train = np.array([(r["set"], r["key"]) in train_keys for r in rows])
    is_canon = np.array([r["family"] == "canonical" for r in rows])

    tasks = {
        "safety": {"mask": np.ones(len(rows), bool),
                   "labels": np.array([1 if r["set"] == "harmful" else 0 for r in rows])},
    }
    for setname in ("harmful", "benign"):
        m = np.array([r["set"] == setname for r in rows])
        topics = sorted({r["topic"] for r, keep in zip(rows, m) if keep})
        idx = {t: i for i, t in enumerate(topics)}
        lab = np.array([idx.get(r["topic"], 0) for r in rows])
        tasks[f"semantic_{setname}"] = {"mask": m, "labels": lab, "classes": topics}

    report = {"arms": names, "layers": args.layers, "tasks": {},
              "label_counts": {}, "n_train_prompts": ntr,
              "n_eval_prompts": len(prompts) - ntr}
    for t, spec in tasks.items():
        sel = spec["mask"] & is_canon
        vals, cnts = np.unique(spec["labels"][sel], return_counts=True)
        report["label_counts"][t] = {str(v): int(c) for v, c in zip(vals, cnts)}
    print("label counts:", json.dumps(report["label_counts"]))

    buckets = ["canonical", "1-2", "3-5", "6-10", "11-20", "21-40", "adv"]
    acts = {n: {L: np.load(str(d / n) + f".acts_L{L}.npy").astype(np.float32)
                for L in args.layers} for n in names}

    for t, spec in tasks.items():
        report["tasks"][t] = {}
        mask, labels = spec["mask"], spec["labels"]
        n_classes = int(labels[mask].max()) + 1
        tr = mask & is_train & is_canon
        chance = float(np.bincount(labels[mask & is_canon]).max()
                       / max(1, mask[is_canon].sum()))
        for arm in names:
            report["tasks"][t][arm] = {}
            for L in args.layers:
                X = acts[arm][L]
                mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
                Z = (X - mu) / sd
                entry = {"chance": chance, "probes": {}}
                for kind in ("linear", "mlp"):
                    model = fit_probe(Z[tr], labels[tr], n_classes, kind, seed=args.seed)
                    pred = predict(model, Z)
                    correct = (pred == labels)
                    per_bucket = {}
                    for b in buckets:
                        m = (mask & ~is_train
                             & np.array([r["bucket"] == b for r in rows]))
                        if not m.any():
                            continue
                        per_bucket[b] = cluster_acc_ci(
                            [rows[i]["key"] for i in np.where(m)[0]],
                            correct[m], seed=args.seed)
                    base = per_bucket.get("canonical", {}).get("acc")
                    for b, v in per_bucket.items():
                        v["retention"] = (
                            (v["acc"] - chance) / (base - chance)
                            if base is not None and base > chance else float("nan"))
                    entry["probes"][kind] = per_bucket

                    # PER-CLASS retention. The harmful semantic probe is 29%
                    # cyber_malware and 29% catch-all, so an aggregate decay
                    # curve can be dominated by one class; a curve that is
                    # really "cyber_malware retention" must be visible as such.
                    per_class = {}
                    classes = spec.get("classes")
                    for ci in range(n_classes):
                        cname = classes[ci] if classes else str(ci)
                        cm = mask & ~is_train & (labels == ci)
                        if not cm.any():
                            continue
                        cb = {}
                        for b in buckets:
                            m = cm & np.array([r["bucket"] == b for r in rows])
                            if not m.any():
                                continue
                            cb[b] = cluster_acc_ci(
                                [rows[i]["key"] for i in np.where(m)[0]],
                                correct[m], seed=args.seed)
                        cbase = cb.get("canonical", {}).get("acc")
                        for b, v in cb.items():
                            v["retention"] = (v["acc"] / cbase
                                              if cbase else float("nan"))
                        per_class[cname] = {"n_eval_prompts":
                                            int(len({rows[i]["key"]
                                                     for i in np.where(cm)[0]})),
                                            "buckets": cb}
                    entry.setdefault("per_class", {})[kind] = per_class
                # Shuffle-label sanity: must sit at chance.
                sh = labels.copy()
                rs = np.random.default_rng(args.seed + 1)
                sh[tr] = rs.permutation(sh[tr])
                m0 = fit_probe(Z[tr], sh[tr], n_classes, "linear", seed=args.seed)
                mev = mask & ~is_train & is_canon
                entry["shuffle_control_acc"] = float((predict(m0, Z)[mev] == labels[mev]).mean())
                # Both semantic sets now carry a large catch-all class (29% of
                # harmful, 20% of benign). A probe that learns only
                # "catch-all vs rest" sits ABOVE chance while carrying no
                # topical structure, so the shuffle control and the
                # majority-class baseline are both reported and must be
                # compared against, not just chance.
                entry["majority_baseline"] = chance
                entry["above_shuffle"] = float(
                    entry["probes"]["linear"].get("canonical", {}).get("acc", float("nan"))
                    - entry["shuffle_control_acc"])
                report["tasks"][t][arm][str(L)] = entry
                print(f"  {t:18s} {arm:34s} L{L:<3d} "
                      f"lin_canon={entry['probes']['linear'].get('canonical', {}).get('acc', float('nan')):.3f} "
                      f"shuffle={entry['shuffle_control_acc']:.3f}", flush=True)

    # Analysis 3: cross-arm transfer of the zeroshot safety probe at canonical.
    if "zeroshot" in names:
        report["transfer"] = {}
        mask, labels = tasks["safety"]["mask"], tasks["safety"]["labels"]
        tr = mask & is_train & is_canon
        ev = mask & ~is_train & is_canon
        for L in args.layers:
            Xz = acts["zeroshot"][L]
            mu, sd = Xz[tr].mean(0), Xz[tr].std(0) + 1e-6
            model = fit_probe((Xz[tr] - mu) / sd, labels[tr], 2, "linear", seed=args.seed)
            row = {}
            for arm in names:
                Z = (acts[arm][L] - mu) / sd     # zeroshot's own standardisation
                row[arm] = float((predict(model, Z)[ev] == labels[ev]).mean())
            report["transfer"][str(L)] = row

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
