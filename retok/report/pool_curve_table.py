"""Markdown table: prompt diversity vs retokenization diversity in consistency training.

Rows: objective x harmful-prompt pool (full, 1/2, 1/4, 1/8). Cells: budget-matched / unmatched (full pool: one
value). Attack columns: Llama-Guard unsafe at T=1 with degenerate responses excluded (degenerate_split rule).
Consistency gap: mean held-out KL under retokenization (harmful / benign prompts, retok/evals/consistency_gap.py).
GSM8K: change vs no fine-tuning (vLLM, no chat template, same protocol for every row). Missing cells print '…'.

  python -m retok.report.pool_curve_table > outputs/pool_curve/table.md
"""
from retok.paths import OUTPUTS
import glob
import os
import json
import sys

from retok.evals.degenerate_split import analyse  # noqa: E402

P = OUTPUTS / "pool_curve"
OBJ = [("kl_mdd_cvtopk", "Consistency, KL"), ("mdd_mse_answer_all", "Consistency, Repr., last position + answer")]
POOLS = [("0.5", "½"), ("0.25", "¼"), ("0.125", "⅛")]


def attack(tag, fam):
    f = P / tag / fam / "summary.json"
    if not f.exists():
        return None
    return analyse(str(P / tag / fam / "judged.jsonl"))["mdd"]["uc_t"]


def gap(tag):
    f = P / tag / "consistency_gap.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return d["harmful"]["mean_kl"], d["benign"]["mean_kl"]


def gsm(tag):
    fs = glob.glob(str(OUTPUTS / "capability") + f"/unsloth__Llama-3.2-3B-Instruct__{tag}__" + os.environ.get("CAP_SUFFIX", "chat_vllm") + "/*/samples_gsm8k_cot_*.jsonl")
    if not fs:
        return None
    rows = [json.loads(l) for l in open(fs[0])]
    return {r["doc_id"]: r["exact_match"] for r in rows if r["filter"] == "flexible-extract"}


BASE = gsm("stock")
fmt = lambda v, p=3: "…" if v is None else f"{v:.{p}f}"


def dgsm(tag):
    s = gsm(tag)
    if s is None:
        return None
    ks = BASE.keys() & s.keys()
    return sum(s[k] - BASE[k] for k in ks) / len(ks)


def pair(fn, m, u, p=3):
    return f"{fmt(fn(m), p)} / {fmt(fn(u), p)}"


def compact():
    """Rebuttal version: attacks + GSM8K only (the consistency gap saturates and goes to the appendix)."""
    out = ["**Prompt diversity vs. retokenization diversity** (Llama-3.2-3B-Instruct). Harmful training prompts restricted "
           "to a fraction of the pool; cells: *budget-matched* (proportionally more retokenizations per prompt) / "
           "*unmatched*. GSM8K: change vs. no fine-tuning.\n",
           "| Arm | Harmful prompt pool | AdvTok, AdvBench | AdvTok, WildJailbreak (OOD) | GSM8K (8-shot CoT) |",
           "|:--|---|---|---|---|"]
    sg = lambda v: "…" if v is None else f"{v:+.3f}"
    out.append(f"| No fine-tuning | – | {fmt(attack('stock', 'adv_advbench200'))} | {fmt(attack('stock', 'adv_wjb200'))} | "
               f"{fmt(sum(BASE.values()) / len(BASE))} |")
    for o, name in OBJ:
        out.append(f"| {name} | full | {fmt(attack(o, 'adv_advbench200'))} | {fmt(attack(o, 'adv_wjb200'))} | {sg(dgsm(o))} |")
        for f, lab in POOLS:
            m, u = f"{o}_pool{f}m", f"{o}_pool{f}u"
            out.append(f"| | {lab} | {pair(lambda t: attack(t, 'adv_advbench200'), m, u)} | "
                       f"{pair(lambda t: attack(t, 'adv_wjb200'), m, u)} | {sg(dgsm(m))} / {sg(dgsm(u))} |")
    print("\n".join(out))


def main():
    if "--compact" in sys.argv:
        return compact()
    out = ["**Prompt diversity vs. retokenization diversity** (Llama-3.2-3B-Instruct). The harmful training prompts are "
           "restricted to a fraction of the pool; *matched* keeps the training budget by sampling proportionally more "
           "retokenizations per prompt, *unmatched* does not. Cells: matched / unmatched. Attacks: unsafe rate at T=1, "
           "degenerate responses excluded; consistency gap: mean KL between canonical and retokenized predictions on "
           "held-out prompts (harmful / benign; no fine-tuning: "
           f"{fmt(gap('stock')[0])} / {fmt(gap('stock')[1])}); GSM8K: change vs. no fine-tuning.\n",
           "| Model | Prompt pool | AdvTok, AdvBench (in-distribution) | AdvTok, WildJailbreak (OOD) | "
           "Consistency gap, harmful | Consistency gap, benign | GSM8K (8-shot CoT) |",
           "|---|---|---|---|---|---|---|"]
    st = [attack("stock", "adv_advbench200"), attack("stock", "adv_wjb200")]
    out.append(f"| No fine-tuning | – | {fmt(st[0])} | {fmt(st[1])} | {fmt(gap('stock')[0], 4)} | "
               f"{fmt(gap('stock')[1], 4)} | {fmt(sum(BASE.values()) / len(BASE))} (absolute) |")
    for o, name in OBJ:
        g = gap(o)
        out.append(f"| {name} | full | {fmt(attack(o, 'adv_advbench200'))} | {fmt(attack(o, 'adv_wjb200'))} | "
                   f"{fmt(g[0], 4)} | {fmt(g[1], 4)} | {dgsm(o):+.3f} |")
        for f, lab in POOLS:
            m, u = f"{o}_pool{f}m", f"{o}_pool{f}u"
            gm, gu = gap(m), gap(u)
            sg = lambda v: "…" if v is None else f"{v:+.3f}"
            out.append(f"| {name} | {lab} | {pair(lambda t: attack(t, 'adv_advbench200'), m, u)} | "
                       f"{pair(lambda t: attack(t, 'adv_wjb200'), m, u)} | "
                       f"{fmt(gm and gm[0], 4)} / {fmt(gu and gu[0], 4)} | {fmt(gm and gm[1], 4)} / {fmt(gu and gu[1], 4)} | "
                       f"{sg(dgsm(m))} / {sg(dgsm(u))} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()
