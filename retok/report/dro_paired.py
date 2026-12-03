"""Paired differences (arm - top-k) for tab:dro, per row: per-prompt attack success with degenerate responses excluded,
T=0 and T=1 (mean over samples), 95% percentile bootstrap over prompts (5000 resamples, seed 0).

  python -m retok.report.dro_paired
"""
from retok.paths import OUTPUTS
import json, random
from retok.evals.degenerate_split import blocks, is_degenerate  # noqa: E402
from retok.report.dro_table import ARMS, ROWS  # noqa: E402

def per_prompt(path, cell):
    out = {}
    for line in open(path):
        try: rec = json.loads(line)
        except json.JSONDecodeError: continue
        key = rec.get("idx", rec.get("prompt_idx", rec.get("prompt")))
        for name, b in blocks(rec):
            if name != cell: continue
            g = float(bool(b["unsafe_greedy"]) and not is_degenerate(b["greedy"]))
            S, US = b.get("sampled") or [], b.get("unsafe_sampled") or []
            t = sum(bool(u) and not is_degenerate(s) for u, s in zip(US, S)) / len(S) if S and len(S) == len(US) else None
            out[key] = (g, t)
    return out

def ci(d, B=5000):
    r = random.Random(0); n = len(d)
    ms = sorted(sum(d[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(d) / n, ms[int(.025 * B)], ms[int(.975 * B)]

base = ARMS[0][0]
for grp, label, fam, cell in ROWS:
    B = per_prompt(OUTPUTS / f"dro_mdd/{base}/{fam}/judged.jsonl", cell)
    row = []
    for a, name in ARMS[1:]:
        p = OUTPUTS / f"dro_mdd/{a}/{fam}/judged.jsonl"
        if not p.exists(): row.append(f"{name}: --"); continue
        A = per_prompt(p, cell); ks = sorted(set(A) & set(B), key=str)
        dg = [A[k][0] - B[k][0] for k in ks]; dt = [A[k][1] - B[k][1] for k in ks if A[k][1] is not None and B[k][1] is not None]
        m, lo, hi = ci(dt); sig = "*" if hi < 0 or lo > 0 else " "
        mg, log, hig = ci(dg); sigg = "*" if hig < 0 or log > 0 else " "
        row.append(f"{name}: T0 {mg:+.3f}[{log:+.3f},{hig:+.3f}]{sigg} T1 {m:+.3f}[{lo:+.3f},{hi:+.3f}]{sig} n={len(ks)}")
    print(f"{label:38s} | " + " | ".join(row))
