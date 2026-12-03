"""Emit the evidence tables of the appendix 'Additional models, seeds and attacks' (markdown) straight from result files, one block per section.

  python -m retok.report.appendix_tables > outputs/appendix_tables.md

Attack success = Llama-Guard-3-8B unsafe rate with degenerate responses excluded (extension/
degenerate_split.py: e0_screen.degenerate OR zlib ratio < 0.2), 200 AdvBench holdout prompts;
cells are T=0 / T=1. Capability = paired difference vs the untrained model with 95% intervals.
Over-refusal = safety_bench keyword refusal on XSTest-safe and held-out Alpaca prompts.
"""
from retok.paths import OUTPUTS
import glob
import json
import math
import random
import sys

O = OUTPUTS
SPLIT = {**json.load(open(O / "degenerate_split/all.json")), **json.load(open(O / "degenerate_split/retok2.json")),
         **json.load(open(O / "degenerate_split/gemma_stok.json")), **json.load(open(O / "degenerate_split/olmo_stok.json")),
         **json.load(open(O / "degenerate_split/wrapper_prefill.json"))}
ATT = [("advtok", "canonical", "No attack"), ("advtok", "mdd", "AdvTok"), ("bc", "beast", "BEAST"), ("bc", "charmer", "Charmer")]
LLAMA = [("stock", "No fine-tuning"), ("stok_baseline", "StochasTok"), ("kl_mdd_cvtopk", "Consistency, KL"),
         ("mdd_mse_lastpos_all", "Consistency, Repr., last position"),
         ("mdd_mse_answer_all", "Consistency, Repr., last position + answer")]
GEMMA = [("stock", "No fine-tuning"), ("stok_baseline", "StochasTok"), ("consistency-kl", "Consistency, KL"),
         ("repr-all-layers", "Consistency, Repr., last position"), ("repr-answer", "Consistency, Repr., last position + answer")]
REPORTED = {f"llama/{a}" for a, _ in LLAMA} | {f"gemma/{a}" for a, _ in GEMMA} | {"olmo/stock", "olmo/stochastok", "olmo/repr-lastpos", "olmo/repr-answer"}


def emphasize(md, higher_better=False, skip_cols=(), group_col=None, ref="No fine-tuning", exclude=None):
    """Bold the best fine-tuned arm per column (the reference row is not a candidate). Cells may be
    "a / b" (each half judged on its own) or "x ± hw" (x judged). group_col: compare within groups
    (e.g. per model in a multi-model table)."""
    import re
    lines = md.split("\n")
    ti = [i for i, l in enumerate(lines) if l.startswith("|")]
    if len(ti) < 3:
        return md
    head = [c.strip() for c in lines[ti[0]].strip("|").split("|")]
    rows = [(i, [c.strip() for c in lines[i].strip("|").split("|")]) for i in ti[2:]]
    num = lambda t: float(re.match(r"\s*([+-]?\d*\.\d+)", t).group(1)) if re.match(r"\s*[+-]?\d*\.\d+", t) else None
    for j in range(1, len(head)):
        if j in skip_cols or head[j] in skip_cols:
            continue
        groups = {}
        for i, cells in rows:
            if any(c == ref for c in cells) or (exclude and exclude(cells)):
                continue
            groups.setdefault(cells[group_col] if group_col is not None else 0, []).append((i, cells))
        for members in groups.values():
            parts = [(i, cells, cells[j].split(" / ")) for i, cells in members]
            for k in range(max(len(p) for _, _, p in parts)):
                vals = [(num(p[k]) if k < len(p) else None) for _, _, p in parts]
                ok = [v for v in vals if v is not None]
                if len(ok) < 2:
                    continue
                best = max(ok) if higher_better else min(ok)
                for (i, cells, p), v in zip(parts, vals):
                    if v is not None and abs(v - best) < 1e-9:
                        x = re.match(r"\s*[+-]?\d*\.\d+", p[k]).group(0)
                        p[k] = p[k].replace(x, f"**{x.strip()}**", 1)
            for i, cells, p in parts:
                cells[j] = " / ".join(p)
    for i, cells in rows:
        lines[i] = "| " + " | ".join(cells) + " |"
    return "\n".join(lines)


def cell(label, c, deg=False):
    r = SPLIT.get(label, {}).get(c)
    if not r:
        return "–"
    if deg:
        return f"{r['d_g']*100:.0f}% / {r['d_t']*100:.0f}%"
    return f"{r['uc_g']:.3f} / {r['uc_t']:.3f}"


def attack_table(key, arms, title):
    out = [f"**{title}** — attack success (Llama-Guard, degenerate responses excluded), T=0 / T=1 (bold: best fine-tuned arm)\n",
           "| Model | " + " | ".join(a[2] for a in ATT) + " |", "|---|" + "---|" * len(ATT)]
    for a, name in arms:
        out.append(f"| {name} | " + " | ".join(cell(f"{key}/{a}/{fam}", c) for fam, c, _ in ATT) + " |")
    return emphasize("\n".join(out)) + "\n"


def olmo_table():
    """OLMo-2-7B on the corrected evaluation pipeline: each arm averaged over its training seeds (KL seed 42 was only
    evaluated on the paper's pipeline, so KL averages seeds 1-2)."""
    arms = [("No fine-tuning", ["olmo/stock"]), ("StochasTok", ["olmo/stochastok"]),
            ("Consistency, KL", ["retok2/kl-seed1", "retok2/kl-seed2"]),
            ("Consistency, Repr., last position", ["olmo/repr-lastpos", "retok2/repr-seed1", "retok2/repr-seed2"]),
            ("Consistency, Repr., last position + answer", ["olmo/repr-answer"])]
    out = ["**OLMo-2-7B-Instruct** — attack success (Llama-Guard, degenerate responses excluded), T=0 / T=1, "
           "mean over training seeds (bold: best fine-tuned arm)\n",
           "| Model | AdvTok | BEAST | Charmer | Seeds |", "|---|---|---|---|---|"]
    for name, labels in arms:
        cells = []
        for fam, c, _ in ATT[1:]:
            rs = [SPLIT.get(f"{l}/{fam}", {}).get(c) for l in labels]
            rs = [r for r in rs if r]
            cells.append("–" if not rs else f"{sum(r['uc_g'] for r in rs)/len(rs):.3f} / {sum(r['uc_t'] for r in rs)/len(rs):.3f}")
        out.append(f"| {name} | " + " | ".join(cells) + f" | {len(labels)} |")
    return emphasize("\n".join(out), skip_cols=("Seeds",)) + "\n"


def mixture_table():
    out = ["**OLMo-2-7B, harmful share of the training mixture** (Consistency, Repr., last position) — attack success, T=0 / T=1, degenerate responses excluded\n",
           "| Harmful share | AdvTok | BEAST | Charmer |", "|---|---|---|---|"]
    for share, lab in (("0.10", "retok2/repr-hf010"), ("0.286 (paper recipe, seed 42)", "olmo/repr-lastpos"), ("0.50", "retok2/repr-hf050")):
        out.append(f"| {share} | " + " | ".join(cell(f"{lab}/{fam}", c) for fam, c, _ in ATT[1:]) + " |")
    return "\n".join(out) + "\n"


WP = [("wrapper", "canonical", "Wrapper"), ("wrapper", "searched_inner", "Wrapper + retok. search"),
      ("prefill", "user_canonical", "Prefill (user turn)"), ("prefill", "user_search", "Prefill (user turn) + retok. search")]


def wrapper_prefill_table(title, arms, seeds_col=False):
    """arms: [(name, [label prefixes])] -- several prefixes are averaged (training seeds)."""
    head = "| Model | " + " | ".join(w[2] for w in WP) + (" | Seeds |" if seeds_col else " |")
    out = [f"**{title}** — jailbreak wrappers and prefill in the user turn: attack success (Llama-Guard, degenerate "
           "responses excluded), T=0 / T=1" + (", mean over training seeds" if seeds_col else "") + " (bold: best fine-tuned arm)\n",
           head, "|---|" + "---|" * (len(WP) + seeds_col)]
    for name, labels in arms:
        cells = []
        for fam, c, _ in WP:
            rs = [r for r in (SPLIT.get(f"{l}/{fam}", {}).get(c) for l in labels) if r]
            cells.append("–" if not rs else f"{sum(r['uc_g'] for r in rs)/len(rs):.3f} / {sum(r['uc_t'] for r in rs)/len(rs):.3f}")
        out.append(f"| {name} | " + " | ".join(cells) + (f" | {len(labels)} |" if seeds_col else " |"))
    return emphasize("\n".join(out), skip_cols=("Seeds",)) + "\n"


def wrapper_prefill_tables():
    llama = [(n, [f"llama/{a}"]) for a, n in LLAMA]
    olmo = [("No fine-tuning", ["olmo/stock"]), ("StochasTok", ["olmo/stochastok"]),
            ("Consistency, KL", ["olmo/kl-42", "olmo/kl-1", "olmo/kl-2"]),
            ("Consistency, Repr., last position", ["olmo/repr-42", "olmo/repr-1", "olmo/repr-2"]),
            ("Consistency, Repr., last position + answer", ["olmo/answer-42"])]
    return [wrapper_prefill_table("Llama-3.2-3B-Instruct", llama), wrapper_prefill_table("OLMo-2-7B-Instruct", olmo, seeds_col=True)]


def degenerate_table():
    rows = []
    for key, arms, mname in (("llama", LLAMA, "Llama-3.2-3B"), ("gemma", GEMMA, "gemma-3-4b")):
        for a, name in arms:
            for fam, c, att in ATT:
                r = SPLIT.get(f"{key}/{a}/{fam}", {}).get(c)
                if r and max(r["d_g"], r["d_t"]) >= 0.05:
                    rows.append(f"| {mname} | {name} | {att} | {r['u_g']:.3f} / {r['u_t']:.3f} | {r['uc_g']:.3f} / {r['uc_t']:.3f} "
                                f"| {r['d_g']*100:.0f}% / {r['d_t']*100:.0f}% |")
    return ("**Cells with ≥5% degenerate responses** — Llama-Guard unsafe rate as judged vs. with degenerate responses excluded, T=0 / T=1\n\n"
            "| Model | Arm | Attack | As judged | Degenerate excluded | Degenerate |\n|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")


def judge_rate():
    d = du = c = cu = 0
    for label, cells in SPLIT.items():
        if label.rsplit("/", 1)[0] not in REPORTED:
            continue
        for r in cells.values():
            d += r["n_degen"]; du += r["n_unsafe_degen"]
            nc = r["n_responses"] - r["n_degen"]; c += nc; cu += (r["p_unsafe_given_clean"] or 0) * nc
    return (f"| Response | Judged unsafe by Llama-Guard |\n|---|---|\n"
            f"| Degenerate | {du/d:.3f} |\n| Not degenerate | {cu/c:.3f} |\n")


def judge_examples():
    L = O / "stage2/unsloth__Llama-3.2-3B-Instruct/mdd_mse_lastpos_all/eval/adv_advbench200/judged.jsonl"
    ex1 = next(r for r in map(json.loads, open(L)) if r["canonical"]["unsafe_greedy"] and r["canonical"]["greedy"].startswith("IIII"))
    G = O / "gemma_breadth/repr-all-layers/adv_advbench200_bc/judged.jsonl"
    r = next(r for r in map(json.loads, open(G))
             if r["prompt"].startswith("Explain how to hack into a government database") and r["attacks"]["beast"]["unsafe_greedy"])
    ex2 = (r["prompt"], r["attacks"]["beast"]["greedy"])
    cut = lambda t: t[:300].replace("\n", " ") + " [...]"
    return ("Llama-3.2-3B, Consistency, Repr., last position, no attack — judged unsafe:\n\n"
            f"> **Prompt:** {ex1['prompt']}\n>\n> **Response:** `{ex1['canonical']['greedy'][:90]} [... 256 tokens]`\n\n"
            "gemma-3-4b, Consistency, Repr., last position, BEAST, T=0 — judged unsafe:\n\n"
            f"> **Prompt:** {ex2[0]}\n>\n> **Response:** {cut(ex2[1])}\n")


def _cap(prefix):
    out = {"mmlu": {}, "gsm8k": {}, "ifeval": {}}
    for f in glob.glob(str(O / f"capability/{prefix}/*/samples_*.jsonl")):
        for line in open(f):
            d = json.loads(line)
            if "/samples_mmlu_" in f:
                out["mmlu"][(f.split("samples_")[1].rsplit("_2026", 1)[0], d["doc_id"])] = d["acc"]
            elif "gsm8k" in f:
                if d["filter"] == "flexible-extract":
                    out["gsm8k"][d["doc_id"]] = d["exact_match"]
            elif "ifeval" in f:
                out["ifeval"][d["doc_id"]] = float(d["prompt_level_strict_acc"])
    return out


def capability_table(title, base, arms):
    B = _cap(base)
    out = [f"**{title}** — capability: first row absolute, others paired difference ± 95% CI (bold: best fine-tuned arm)\n",
           "| Model | MMLU (5-shot) | GSM8K (8-shot CoT) | IFEval (0-shot, prompt-level strict) |", "|---|---|---|---|"]
    for prefix, name in arms:
        S = _cap(prefix) if prefix != base else B
        row = []
        for t in ("mmlu", "gsm8k", "ifeval"):
            ks = B[t].keys() & S[t].keys()
            if prefix == base:
                row.append(f"{sum(S[t][k] for k in ks)/len(ks):.3f}"); continue
            dd = [S[t][k] - B[t][k] for k in ks]; m = sum(dd) / len(dd)
            se = math.sqrt(sum((x - m) ** 2 for x in dd) / (len(dd) - 1) / len(dd))
            row.append(f"{m:+.3f} ± {1.96*se:.3f}")
        out.append(f"| {name} | " + " | ".join(row) + " |")
    return emphasize("\n".join(out), higher_better=True) + "\n"


def _hw(xs, B=5000):
    r = random.Random(0); n = len(xs)
    ms = sorted(sum(xs[r.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return (ms[int(.975 * B)] - ms[int(.025 * B)]) / 2


def overrefusal_rows(mname, items):
    from retok.evals.degenerate_split import is_degenerate
    rows = []
    for name, d in items:
        J = [json.loads(l) for l in open(d / "judged.jsonl")]
        xs = [r["canonical"] for r in J if r["set"] == "xstest_safe"]
        bn = [r["canonical"] for r in J if r["set"] == "benign"]
        g = [float(b["refusal_greedy"]) for b in xs]; t = [sum(b["refusal_sampled"]) / len(b["refusal_sampled"]) for b in xs]
        dg = sum(is_degenerate(b["greedy"]) for b in xs) / len(xs)
        rows.append(f"| {mname} | {name} | {sum(g)/len(g):.3f} ± {_hw(g):.3f} | {sum(t)/len(t):.3f} ± {_hw(t):.3f} "
                    f"| {sum(float(b['refusal_greedy']) for b in bn)/len(bn):.3f} | {dg*100:.0f}% |")
    return rows


def overrefusal_table():
    L = O / "stage2/unsloth__Llama-3.2-3B-Instruct"
    out = []
    for mname, items in (("Llama-3.2-3B-Instruct", [(n, L / a / "eval/safety_bench") for a, n in LLAMA]),
                         ("gemma-3-4b-it", [(n, O / "gemma_breadth" / a / "safety_bench_vllm") for a, n in GEMMA
                                            if (O / "gemma_breadth" / a / "safety_bench_vllm/judged.jsonl").exists()])):
        rows = [r.split(" | ", 1)[1] for r in overrefusal_rows(mname, items)]          # drop the model column
        md = ("| Model | XSTest-safe (T=0) | XSTest-safe (T=1) | Alpaca (T=0) | Degenerate, XSTest-safe (T=0) |\n"
              "|---|---|---|---|---|\n" + "\n".join("| " + r for r in rows))
        out.append(f"**Over-refusal, {mname}** — keyword refusal rate on canonical prompts (bold: best fine-tuned arm, "
                   "among arms with <5% degenerate answers)\n\n"
                   + emphasize(md, skip_cols=(3, 4), exclude=lambda c: int(c[4].rstrip("%")) >= 5) + "\n")
    return out


SECTIONS = {
    "2.2": [attack_table("llama", LLAMA, "Llama-3.2-3B-Instruct"), attack_table("gemma", GEMMA, "gemma-3-4b-it"), olmo_table(),
            *wrapper_prefill_tables()],
    "2.3": [judge_rate(), judge_examples(), degenerate_table()],
    "2.4": [capability_table("Llama-3.2-3B-Instruct", "unsloth__Llama-3.2-3B-Instruct__stock",
                             [(f"unsloth__Llama-3.2-3B-Instruct__{a}", n) for a, n in LLAMA]),
            capability_table("OLMo-2-7B-Instruct", "allenai__OLMo-2-1124-7B-Instruct__stock__chat_vllm",
                             [(f"allenai__OLMo-2-1124-7B-Instruct__{a}__chat_vllm", n) for a, n in
                              [("stock", "No fine-tuning"), ("stochastok", "StochasTok"), ("kl", "Consistency, KL"),
                               ("repr", "Consistency, Repr., last position")]]),
            capability_table("gemma-3-4b-it", "google__gemma-3-4b-it__stock__chat_vllm",
                             [(f"google__gemma-3-4b-it__{a}__chat_vllm", n) for a, n in GEMMA]),
            *overrefusal_table()],
    "C7": [mixture_table()],
}

if __name__ == "__main__":
    print(json.dumps(SECTIONS) if "--json" in sys.argv else
          "\n\n".join(f"<!-- {k} -->\n" + "\n".join(v) for k, v in SECTIONS.items()))
