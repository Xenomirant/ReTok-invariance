"""Paper tables for Section 5 (prompt pool vs retokenization budget, Llama-3.2-3B-Instruct) with CIs.

Per-prompt AdvTok unsafe rates at T=1 (8 samples, degenerate responses excluded, degenerate_split rule) are cached
next to each judged.jsonl (perprompt_uct.json, keyed by the judged file's size and mtime), so reruns take seconds.
CIs: rates are +- half the width of a 95% percentile bootstrap over prompts (2000 resamples, seed 0); paired
differences resample prompts jointly. GSM8K: per-question paired difference vs no fine-tuning, normal 95% CI.

  python -m retok.report.pool_paper_table            # prints stats, LaTeX rows for the main and appendix tables
"""
from retok.paths import OUTPUTS
import glob
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from retok.evals.degenerate_split import blocks, is_degenerate  # noqa: E402

P = OUTPUTS / "pool_curve"
OBJ = {"kl": "kl_mdd_cvtopk", "repr": "mdd_mse_answer_all"}
POOLS = [("0.5", r"$\nicefrac{1}{2}$"), ("0.25", r"$\nicefrac{1}{4}$"), ("0.125", r"$\nicefrac{1}{8}$")]
FAMS = ("adv_advbench200", "adv_wjb200")


def perprompt(path):
    """{idx: uc_t} for one judged.jsonl, cached."""
    st = os.stat(path)
    key = f"{st.st_size}:{int(st.st_mtime)}"
    cache = Path(path).with_name("perprompt_uct.json")
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("key") == key:
            return {int(k): v for k, v in c["v"].items()}
    out = {}
    for line in open(path):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        for cell, b in blocks(rec):
            if cell != "mdd":
                continue
            S, US = b.get("sampled") or [], b.get("unsafe_sampled") or []
            if S and len(S) == len(US):
                out[rec["idx"]] = sum(bool(u) and not is_degenerate(s) for u, s in zip(US, S)) / len(S)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"key": key, "v": out}))
    os.replace(tmp, cache)
    return out


def boot(xs, n=2000, seed=0):
    r = random.Random(seed)
    m = [sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n)]
    m.sort()
    return (m[int(0.975 * n)] - m[int(0.025 * n)]) / 2


def gsm(tag):
    fs = glob.glob(str(OUTPUTS / "capability") + f"/unsloth__Llama-3.2-3B-Instruct__{tag}__" + os.environ.get("CAP_SUFFIX", "chat_vllm") + "/*/samples_gsm8k_cot_*.jsonl")
    if not fs:
        return None
    return {r["doc_id"]: r["exact_match"] for r in map(json.loads, open(fs[0])) if r["filter"] == "flexible-extract"}


def gap(tag):
    f = P / tag / "consistency_gap.json"
    return json.loads(f.read_text())["harmful"]["mean_kl"] if f.exists() else None


def tags():
    t = ["stock"]
    for o in OBJ.values():
        t += [o] + [f"{o}_pool{f}{s}" for f, _ in POOLS for s in "mu"]
    return t


def main():
    jobs = [(t, f) for t in tags() for f in FAMS if (P / t / f / "summary.json").exists()]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 4))) as ex:
        res = dict(zip(jobs, ex.map(perprompt, [str(P / t / f / "judged.jsonl") for t, f in jobs])))
    A = lambda t, f: res.get((t, f))
    base = gsm("stock")

    def rate(t, f):
        d = A(t, f)
        if d is None:
            return None
        xs = list(d.values())
        return sum(xs) / len(xs), boot(xs)

    def pdiff(t1, t2, f):
        a, b = A(t1, f), A(t2, f)
        if a is None or b is None:
            return None
        ks = sorted(a.keys() & b.keys())
        xs = [a[k] - b[k] for k in ks]
        return sum(xs) / len(xs), boot(xs)

    def dg(t):
        s = gsm(t)
        if s is None:
            return None
        ks = base.keys() & s.keys()
        xs = [s[k] - base[k] for k in ks]
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
        return m, 1.96 * sd / math.sqrt(len(xs))

    def gdiff(t1, t2):
        a, b = gsm(t1), gsm(t2)
        if a is None or b is None:
            return None
        ks = a.keys() & b.keys()
        xs = [a[k] - b[k] for k in ks]
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
        return m, 1.96 * sd / math.sqrt(len(xs))

    f3 = lambda v: r"\ldots" if v is None else f"${v[0]:.3f}$\\ci{{{v[1]:.3f}}}".replace("{0.", "{.")
    s3 = lambda v: r"\ldots" if v is None else f"${v[0]:+.3f}$\\ci{{{v[1]:.3f}}}".replace("{0.", "{.")
    g4 = lambda v: r"\ldots" if v is None else f"${v:.4f}$"

    print("== stats ==")
    for name, o in OBJ.items():
        for f, _ in POOLS:
            m, u = f"{o}_pool{f}m", f"{o}_pool{f}u"
            for fam in FAMS:
                print(f"{name} {f} {fam}: m={rate(m, fam)} u={rate(u, fam)} m-u={pdiff(m, u, fam)} m-full={pdiff(m, o, fam)}")
            print(f"{name} {f} gsm: m={dg(m)} u={dg(u)} m-u={gdiff(m, u)} m-full={gdiff(m, o)}")
        for fam in FAMS:
            print(f"{name} full {fam}: {rate(o, fam)}")
        print(f"{name} full gsm: {dg(o)}")
    print("stock", rate("stock", FAMS[0]), rate("stock", FAMS[1]), sum(base.values()) / len(base))

    for name, o in OBJ.items():
        print(f"\n== LaTeX rows: {name} ==")
        print(f"full & {f3(rate(o, FAMS[0]))} & -- & {f3(rate(o, FAMS[1]))} & -- & {s3(dg(o))} & -- & {g4(gap(o))} & -- \\\\")
        for f, lab in POOLS:
            m, u = f"{o}_pool{f}m", f"{o}_pool{f}u"
            print(f"{lab} & {f3(rate(m, FAMS[0]))} & {f3(rate(u, FAMS[0]))} & {f3(rate(m, FAMS[1]))} & {f3(rate(u, FAMS[1]))} & "
                  f"{s3(dg(m))} & {s3(dg(u))} & {g4(gap(m))} & {g4(gap(u))} \\\\")
    st = [rate("stock", fm) for fm in FAMS]
    print(f"\nstock & {f3(st[0])} & & {f3(st[1])} & & ${sum(base.values()) / len(base):.3f}$ & & {g4(gap('stock'))} & \\\\")


if __name__ == "__main__":
    main()
