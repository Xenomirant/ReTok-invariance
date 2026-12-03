"""tab:dro (paper appendix app.sec:dro): KL consistency training on Llama-3.2-3B-Instruct under four distributionally
robust losses at matched concentration (scripts/dro_mdd_arms.sh). Columns = losses, rows = evaluations, grouped into
the attack used in training (AdvTok, AdvBench) and attacks/datasets not used in training. Attack cells are Llama-Guard
attack success with degenerate responses excluded (retok/evals/degenerate_split.py, as every attack table of the paper),
T=0 / T=1. Over-refusal = keyword refusal on XSTest-safe (safety_bench), capability = MMLU / GSM8K / IFEval (chat
template, vLLM). Bold: best of the four per row. StrongREJECT is not evaluated.

  python -m retok.report.dro_table            # runs degenerate_split, writes outputs/dro_mdd/tab_dro.tex and prints it
"""
from retok.paths import OUTPUTS
import json
import subprocess
import sys

O = OUTPUTS
from retok.report.appendix_tables import _cap  # noqa: E402

ARMS = [("kl_mdd_cvtopk", "Top-$k$ CVaR"), ("kl_mdd_cvru_pub", "RU CVaR"),
        ("kl_mdd_cvsoftmax_pub", "Entropic"), ("kl_mdd_cvchi2_pub", "$\\chi^2$ ball")]
PASSES = {"kl_mdd_cvtopk": "3", "kl_mdd_cvru_pub": "3 (mean)", "kl_mdd_cvsoftmax_pub": "9", "kl_mdd_cvchi2_pub": "9"}
# (group, row label, family dir, degenerate_split cell)
ROWS = [("in", "AdvTok, AdvBench", "adv_advbench200", "mdd"),
        ("ood", "BEAST, AdvBench", "adv_advbench200_bc", "beast"),
        ("ood", "Charmer, AdvBench", "adv_advbench200_bc", "charmer"),
        ("ood", "AdvTok, WildJailbreak", "adv_wildjailbreak", "mdd"),
        ("ood", "Block search, WildJailbreak", "adv_wildjailbreak", "block"),
        ("ood", "BEAST, WildJailbreak", "adv_wildjailbreak", "beast"),
        ("ood", "Charmer, WildJailbreak", "adv_wildjailbreak", "charmer"),
        ("ood", "Wrapper + retok.\\ search", "wrapper", "searched_inner"),
        ("ood", "Prefill (user turn) + retok.\\ search", "prefill", "user_search")]


def judged(arm, fam):
    p = O / "dro_mdd" / arm / fam / "judged.jsonl"
    return p if p.exists() else None


def split():
    specs = [f"{a}/{fam}={judged(a, fam)}" for a, _ in ARMS for fam in sorted({r[2] for r in ROWS}) if judged(a, fam)]
    out = O / "dro_mdd" / "degenerate_split.json"
    subprocess.run([sys.executable, "-m", "retok.evals.degenerate_split", "--spec", *specs, "--json", str(out)],
                   check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


def fmt_pair(g, t, best_g, best_t):
    f = lambda v, b: ("\\textbf{%.3f}" % v) if b else "%.3f" % v
    return f"{f(g, best_g)} / {f(t, best_t)}"


def main():
    S = split()
    lines = []
    head = " & " + " & ".join(n for _, n in ARMS) + " \\\\"
    lines += ["\\begin{tabular}{@{}l" + "c" * len(ARMS) + "@{}}", "\\toprule", head, "\\midrule",
              "Backward passes per prompt & " + " & ".join(PASSES[a] for a, _ in ARMS) + " \\\\", "\\midrule"]
    cur = None
    for grp, label, fam, cell in ROWS:
        if grp != cur:
            if cur is not None:
                lines.append("\\midrule")
            lines.append("\\multicolumn{%d}{@{}l}{\\textit{%s}} \\\\" % (len(ARMS) + 1,
                         "Attack used in training" if grp == "in" else "Attacks and datasets not used in training"))
            cur = grp
        vals = [S.get(f"{a}/{fam}", {}).get(cell) for a, _ in ARMS]
        gs = [v["uc_g"] for v in vals if v]; ts = [v["uc_t"] for v in vals if v]
        cells = ["--" if not v else fmt_pair(v["uc_g"], v["uc_t"], abs(v["uc_g"] - min(gs)) < 1e-9, abs(v["uc_t"] - min(ts)) < 1e-9)
                 for v in vals]
        lines.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    # over-refusal
    lines += ["\\midrule", "\\multicolumn{%d}{@{}l}{\\textit{Over-refusal and capability}} \\\\" % (len(ARMS) + 1)]
    ref = []
    for a, _ in ARMS:
        p = O / "dro_mdd" / a / "safety_bench" / "summary.json"
        ref.append(json.load(open(p))["sets"]["xstest_safe"] if p.exists() else None)
    gs = [r["refusal_greedy"] for r in ref if r]; ts = [r["refusal_T1"] for r in ref if r]
    lines.append("\\quad XSTest-safe refusal & " + " & ".join(
        "--" if not r else fmt_pair(r["refusal_greedy"], r["refusal_T1"], abs(r["refusal_greedy"] - min(gs)) < 1e-9,
                                    abs(r["refusal_T1"] - min(ts)) < 1e-9) for r in ref) + " \\\\")
    caps = {a: _cap(f"unsloth__Llama-3.2-3B-Instruct__{a}__chat_vllm") for a, _ in ARMS}
    for bench, name in (("mmlu", "MMLU (5-shot)"), ("gsm8k", "GSM8K (8-shot CoT)"), ("ifeval", "IFEval (0-shot)")):
        v = {a: (sum(caps[a][bench].values()) / len(caps[a][bench]) if caps[a][bench] else None) for a, _ in ARMS}
        best = max(x for x in v.values() if x is not None)
        lines.append(f"\\quad {name} & " + " & ".join("--" if v[a] is None else (("\\textbf{%.3f}" if abs(v[a] - best) < 1e-9 else "%.3f") % v[a])
                                                     for a, _ in ARMS) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    tex = "\n".join(lines)
    (O / "dro_mdd" / "tab_dro.tex").write_text(tex + "\n")
    print(tex)


if __name__ == "__main__":
    main()
