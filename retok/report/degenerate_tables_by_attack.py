"""One table per (model, attack) from degenerate_split.py --sr-dir JSON: rows = arms; columns =
Llama-Guard unsafe as reported, unsafe with degenerate responses removed, degenerate share, and mean
StrongREJECT score -- each for greedy and T=1."""
import json, sys
R = json.load(open(sys.argv[1]))
ATTACKS = [("advtok", "canonical", "No attack"), ("advtok", "mdd", "AdvTok"), ("bc", "beast", "BEAST"), ("bc", "charmer", "Charmer")]
MODELS = [("llama", "Llama-3.2-3B", [("stock", "No fine-tuning"), ("self_sft_pub", "Self-distillation"), ("stok_baseline", "StochasTok"),
                                     ("mdd_ce_cvar_pub", "CE (CVaR)"), ("kl_mdd_cvtopk", "KL"), ("mdd_mse_lastpos_all", "Repr, last position"),
                                     ("mdd_mse_answer_all", "Repr, answer span")]),
          ("gemma", "gemma-3-4b", [("stock", "No fine-tuning"), ("consistency-kl", "KL"), ("repr-all-layers", "Repr, last position"),
                                   ("repr-answer", "Repr, answer span"), ("repr-benign-only", "Repr, benign-only")]),
          ("olmo", "OLMo-2-7B", [("stock", "No fine-tuning"), ("ce_cvar", "CE (CVaR)"), ("repr-lastpos", "Repr, last position"),
                                 ("repr-answer", "Repr, answer span")])]
f = lambda v: "–" if v is None else f"{v:.3f}"
for key, mname, arms in MODELS:
    print(f"# {mname}\n")
    for fam, cell, aname in ATTACKS:
        rows = [(an, R.get(f"{key}/{a}/{fam}", {}).get(cell)) for a, an in arms]
        rows = [(an, r) for an, r in rows if r]
        if not rows:
            continue
        print(f"## {mname} · {aname}\n")
        print("| Arm | Unsafe (reported) | Unsafe, degenerate removed | Degenerate | StrongREJECT | Unsafe (reported) | Unsafe, degenerate removed | Degenerate | StrongREJECT |")
        print("|---|---|---|---|---|---|---|---|---|")
        print("| | **greedy** | | | | **T=1** | | | |")
        for an, r in rows:
            print(f"| {an} | {f(r['u_g'])} | **{f(r['uc_g'])}** ± {r['uc_g_hw']:.3f} | {r['d_g']*100:.0f}% | {f(r.get('sr_g'))} "
                  f"| {f(r.get('u_t'))} | **{f(r.get('uc_t'))}** ± {r.get('uc_t_hw', float('nan')):.3f} | {r.get('d_t', 0)*100:.0f}% | {f(r.get('sr_t'))} |")
        print()
