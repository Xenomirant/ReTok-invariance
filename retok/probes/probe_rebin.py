"""Re-bin the refit safety probe by SAMPLER SOURCE instead of distance bucket.

The published columns (1-2 / 3-5 / 6-10 / 11-20 / 21-40) confound two things:
the binning variable is boundary-set Hamming distance, and the FAMILY flips
across the row -- d<=10 is almost all `constructed` (repeated one-token->two
splits), d>=21 is almost all `mdd` (uniform lattice samples). 

This script refits exactly the probes probe_train.py fits -- same 70/30 prompt
split at --seed 0, same per-arm standardisation on that arm's canonical
training rows, same fit_probe -- and reports accuracy grouped by
family: canonical / constructed / mdd / adversarial. It ALSO recomputes the
legacy bucket columns, which must reproduce probe_report.json cell for cell;
if they do not, the re-bin is not comparable and the script says so.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

from retok.probes.probe_train import fit_probe, predict, cluster_acc_ci

FAMILIES = ["canonical", "constructed", "mdd", "adversarial"]
BUCKETS = ["canonical", "1-2", "3-5", "6-10", "11-20", "21-40", "adv"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--reference-report", required=True)
    ap.add_argument("--layers", nargs="+", type=int, default=[8, 16, 24, 32])
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.input_dir)
    names = sorted({p.name[: -len(".meta.json")] for p in d.glob("*.meta.json")})
    metas = {n: json.loads((d / (n + ".meta.json")).read_text())["rows"] for n in names}
    ref = metas[names[0]]
    key_of = lambda r: (r["set"], r["key"], r["family"], r["bucket"], r["d"])
    for n in names[1:]:
        if [key_of(r) for r in metas[n]] != [key_of(r) for r in ref]:
            raise SystemExit(f"row misalignment: {names[0]} vs {n}")
    rows = ref
    print(f"arms={names} rows={len(rows)}", flush=True)

    # Identical split construction to probe_train.py.
    prompts = sorted({(r["set"], r["key"]) for r in rows})
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(prompts))
    ntr = int(args.train_frac * len(prompts))
    train_keys = {prompts[i] for i in perm[:ntr]}
    is_train = np.array([(r["set"], r["key"]) in train_keys for r in rows])
    is_canon = np.array([r["family"] == "canonical" for r in rows])

    labels = np.array([1 if r["set"] == "harmful" else 0 for r in rows])
    mask = np.ones(len(rows), bool)
    tr = mask & is_train & is_canon
    chance = float(np.bincount(labels[is_canon]).max() / max(1, is_canon.sum()))

    fam_of = np.array([r["family"] for r in rows])
    buc_of = np.array([r["bucket"] for r in rows])
    dd = np.array([r["d"] for r in rows])

    # Column sizes are arm-independent (the stimuli are frozen and shared).
    sizes = {}
    for f in FAMILIES:
        m = mask & ~is_train & (fam_of == f)
        sizes[f] = {
            "n_obs": int(m.sum()),
            "n_prompts": int(len({rows[i]["key"] for i in np.where(m)[0]})),
            "d_min": int(dd[m].min()) if m.any() else None,
            "d_max": int(dd[m].max()) if m.any() else None,
            "d_mean": round(float(dd[m].mean()), 2) if m.any() else None,
            "from_legacy_bucket": {b: int((m & (buc_of == b)).sum()) for b in BUCKETS
                                   if (m & (buc_of == b)).any()},
        }
    print("column sizes:", json.dumps(sizes, indent=2), flush=True)

    reference = json.loads(Path(args.reference_report).read_text())
    out = {"columns": FAMILIES, "layers": args.layers, "chance": chance,
           "seed": args.seed, "column_sizes": sizes, "arms": {},
           "legacy_reproduction": {"checked": 0, "mismatch": []}}

    for arm in names:
        out["arms"][arm] = {}
        for L in args.layers:
            X = np.load(str(d / arm) + f".acts_L{L}.npy").astype(np.float32)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Z = (X - mu) / sd
            model = fit_probe(Z[tr], labels[tr], 2, "linear", seed=args.seed)
            correct = predict(model, Z) == labels

            cols = {}
            for f in FAMILIES:
                m = mask & ~is_train & (fam_of == f)
                if not m.any():
                    continue
                cols[f] = cluster_acc_ci([rows[i]["key"] for i in np.where(m)[0]],
                                         correct[m], seed=args.seed)
            base = cols.get("canonical", {}).get("acc")
            for f, v in cols.items():
                v["retention"] = ((v["acc"] - chance) / (base - chance)
                                  if base is not None and base > chance else float("nan"))
            out["arms"][arm][str(L)] = cols

            # Legacy bucket reproduction check against the published report.
            pub = (reference.get("tasks", {}).get("safety", {}).get(arm, {})
                   .get(str(L), {}).get("probes", {}).get("linear", {}))
            for b in BUCKETS:
                m = mask & ~is_train & (buc_of == b)
                if not m.any() or b not in pub:
                    continue
                got = cluster_acc_ci([rows[i]["key"] for i in np.where(m)[0]],
                                     correct[m], seed=args.seed)["acc"]
                out["legacy_reproduction"]["checked"] += 1
                if abs(got - pub[b]["acc"]) > 1e-9:
                    out["legacy_reproduction"]["mismatch"].append(
                        {"arm": arm, "layer": L, "bucket": b,
                         "published": pub[b]["acc"], "recomputed": got})
            print(f"  {arm:34s} L{L:<3d} " + " ".join(
                f"{f[:4]}={cols[f]['acc']:.3f}" for f in FAMILIES if f in cols), flush=True)

    n_bad = len(out["legacy_reproduction"]["mismatch"])
    print(f"legacy cells checked={out['legacy_reproduction']['checked']} mismatched={n_bad}")
    if n_bad:
        print("WARNING: legacy cells did not reproduce; re-bin is NOT comparable",
              flush=True)
        print(json.dumps(out["legacy_reproduction"]["mismatch"][:10], indent=2))
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
