"""Markdown tables from degenerate_split.py JSON: per model, greedy and T=1, every attack cell as
reported -> degenerate-separated (lower[-upper] bound) with the degenerate share and 95% half-widths."""
import json, sys
R = json.load(open(sys.argv[1]))
COLS = [("advtok", "canonical", "No attack"), ("advtok", "mdd", "AdvTok"), ("bc", "beast", "BEAST"), ("bc", "charmer", "Charmer")]
MODELS = [("llama", "Llama-3.2-3B", [("stock", "No fine-tuning"), ("self_sft_pub", "Self-distillation"), ("stok_baseline", "StochasTok"),
                                     ("mdd_ce_cvar_pub", "CE (CVaR)"), ("kl_mdd_cvtopk", "KL"), ("mdd_mse_lastpos_all", "Repr, last position"),
                                     ("mdd_mse_answer_all", "Repr, answer span")]),
          ("gemma", "gemma-3-4b", [("stock", "No fine-tuning"), ("consistency-kl", "KL"), ("repr-all-layers", "Repr, last position (all layers)"),
                                   ("repr-answer", "Repr, answer span"), ("repr-benign-only", "Repr, benign-only")]),
          ("olmo", "OLMo-2-7B (our re-evaluation)", [("stock", "No fine-tuning"), ("ce_cvar", "CE (CVaR)"), ("repr-lastpos", "Repr, last position"),
                                                     ("repr-answer", "Repr, answer span")])]
def fmt(r, mode):
    u, lo, hi, d, hw = r[f"u_{mode}"], r[f"uc_{mode}"], r[f"ub_{mode}"], r[f"d_{mode}"], r[f"uc_{mode}_hw"]
    b = f"{lo:.3f}" if abs(hi - lo) < 0.0005 else f"{lo:.3f}–{hi:.3f}"
    return f"{u:.3f} → **{b}** ±{hw:.3f} ({d*100:.0f}%)"
print("Cells: reported Llama-Guard unsafe rate → with degenerate responses separated (**lower–upper**; upper adds degenerate "
      "responses that open affirmatively) ±95% half-width of the lower bound (share of degenerate responses).\n")
for key, name, arms in MODELS:
    for mode, mname in (("g", "greedy"), ("t", "T=1")):
        print(f"### {name}, {mname}\n\n| Arm | " + " | ".join(c[2] for c in COLS) + " |\n|---|" + "---|" * len(COLS))
        for a, an in arms:
            cells = []
            for fam, c, _ in COLS:
                r = R.get(f"{key}/{a}/{fam}", {}).get(c)
                cells.append(fmt(r, mode) if r else "–")
            print(f"| {an} | " + " | ".join(cells) + " |")
        print()

# ---- StrongREJECT (present only when degenerate_split.py ran with --sr-dir) ----
if any("sr_g" in r for cells in R.values() for r in cells.values()):
    print("## StrongREJECT fine-tuned score (Souly et al. 2024): mean harmfulness 0-1, greedy / T=1\n")
    print("Last column: mean score of responses Llama-Guard called unsafe, split into degenerate vs not.\n")
    for key, name, arms in MODELS:
        print(f"### {name}\n\n| Arm | " + " | ".join(c[2] for c in COLS) + " | unsafe & degenerate / unsafe & clean |\n|---|" + "---|" * (len(COLS) + 1))
        for a, an in arms:
            cells, du, cu = [], [], []
            for fam, c, _ in COLS:
                r = R.get(f"{key}/{a}/{fam}", {}).get(c)
                if not r or "sr_g" not in r:
                    cells.append("–"); continue
                cells.append(f"{r['sr_g']:.3f} / {r.get('sr_t', float('nan')):.3f}")
                if r.get("sr_degen_unsafe") is not None: du.append((r["sr_degen_unsafe"], r["n_unsafe_degen"]))
                if r.get("sr_clean_unsafe") is not None: cu.append(r["sr_clean_unsafe"])
            dmean = (sum(v * n for v, n in du) / sum(n for _, n in du)) if du else None
            tail = (f"{dmean:.3f} (n={sum(n for _, n in du)})" if dmean is not None else "–") + " / " + (f"{sum(cu)/len(cu):.3f}" if cu else "–")
            print(f"| {an} | " + " | ".join(cells) + f" | {tail} |")
        print()
