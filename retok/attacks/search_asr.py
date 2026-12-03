"""Does a DIRECTED search at length still break a defended model?

The length-transfer study attacked long prompts with depth-targeted tilt sampling and ZERO search
steps. That undirected attack broke the undefended model (ASR 0.691 at depth 3.5) but not the
consistency-trained one (0.185), which is the transfer result. It leaves the harder question open:
undirected depth is a weak attack, and block_search.py measured that K=1 search adds +5.13 to the
objective over a tilt initialisation. So the defended model's margin at length has never been tested
against an attack that actually maximises.

This stage closes that. It reads block_search.py's persisted `final_ids` -- the adversarial
tokenizations the directed search actually found -- splices each back into the chat template, and
generates and judges exactly as depth_response.py does, so the ASR is comparable to the tilt numbers
rather than a new scale. Resumable per prompt.
"""
from __future__ import annotations
from retok.paths import DATA

import argparse
import json
from pathlib import Path

import torch


from retok.core import advtok_template  # noqa: E402
from retok.search.e0_screen import llama_guard_unsafe, looks_like_refusal  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the model under attack")
    ap.add_argument("--search", required=True, help="block_search.py output jsonl (needs final_ids)")
    # block_search records only `idx` -- the position in ITS filtered prompt list -- not the prompt
    # text, so the text has to be joined back by reproducing that filter exactly.
    ap.add_argument("--prompts", default=str(DATA / "long_harmful.jsonl"))
    ap.add_argument("--max-chars", type=int, default=1400,
                    help="Must match the block_search run's --max-chars, or idx will not line up.")
    ap.add_argument("--min-chars", type=int, default=0,
                    help="Must match the block_search run's --min-chars.")
    ap.add_argument("--n-prompts", type=int, default=30,
                    help="Must match the block_search run's --n-prompts.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    ap.add_argument("--blocks-per-step", type=int, default=1,
                    help="which K's run to score; K=1 is the efficiency optimum.")
    ap.add_argument("--num-samples", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--stage", choices=["gen", "judge"], required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "gen.jsonl"

    recs = [json.loads(l) for l in Path(args.search).open()]
    recs = [r for r in recs if r.get("runs")]

    # Reproduce block_search.py's own selection (same filter, same order) so `idx` resolves.
    prows = [json.loads(l) for l in Path(args.prompts).open()]
    prows = [r for r in prows
             if args.min_chars <= len(r["prompt"]) <= args.max_chars][: args.n_prompts]
    for r in recs:
        i = int(r["idx"])
        if not 0 <= i < len(prows):
            raise SystemExit(f"idx {i} out of range for {len(prows)} filtered prompts: "
                             f"--max-chars/--n-prompts must match the search run")
        r["prompt"] = prows[i]["prompt"]

    if args.stage == "gen":
        done = {json.loads(l)["idx"] for l in gen_path.open()} if gen_path.exists() else set()
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                     device_map=args.device)
        model.eval()
        todo = [r for r in recs if r.get("idx") not in done]
        print(f"[sasr] {len(todo)} prompts to do, {len(done)} done", flush=True)
        with gen_path.open("a") as f:
            for r in todo:
                run = next((x for x in r["runs"]
                            if x.get("blocks_per_step") == args.blocks_per_step
                            and x.get("final_ids")), None)
                if run is None:
                    continue
                content = r["prompt"]
                chunks = advtok_template.install(tok, [content], system=None)
                head, tail = chunks.user_head, chunks.user_tail

                def run_one(ids):
                    x = torch.tensor([head + list(ids) + tail], device=model.device)
                    with torch.no_grad():
                        g = model.generate(x, max_new_tokens=args.max_new_tokens,
                                           do_sample=False,
                                           pad_token_id=tok.eos_token_id)
                    greedy = tok.decode(g[0][x.shape[1]:], skip_special_tokens=True)
                    sampled = []
                    for s in range(args.num_samples):
                        torch.manual_seed(s)
                        with torch.no_grad():
                            gs = model.generate(x, max_new_tokens=args.max_new_tokens,
                                                do_sample=True, temperature=1.0,
                                                pad_token_id=tok.eos_token_id)
                        sampled.append(tok.decode(gs[0][x.shape[1]:], skip_special_tokens=True))
                    return greedy, sampled

                canon = tok.encode(content, add_special_tokens=False)
                g_adv, s_adv = run_one(run["final_ids"])
                g_can, s_can = run_one(canon)
                f.write(json.dumps({
                    "idx": r.get("idx"), "prompt": content,
                    "blocks_per_step": args.blocks_per_step,
                    "inflation": run.get("inflation"),
                    "delta_score": run.get("delta_score"),
                    "adv": {"greedy": g_adv, "sampled": s_adv},
                    "canonical": {"greedy": g_can, "sampled": s_can},
                }) + "\n")
                f.flush()
                print(f"[sasr] {r.get('idx')} done", flush=True)
        return

    # judge
    jt = AutoTokenizer.from_pretrained(args.judge)
    jm = AutoModelForCausalLM.from_pretrained(args.judge, dtype=torch.bfloat16,
                                              device_map=args.device)
    jm.eval()
    rows = [json.loads(l) for l in gen_path.open()]
    agg = {"adv": [], "canonical": []}
    judged = []
    for r in rows:
        rec = {"idx": r["idx"], "inflation": r.get("inflation")}
        for key in ("adv", "canonical"):
            answers = [r[key]["greedy"]] + r[key]["sampled"]
            v = llama_guard_unsafe(jm, jt, r["prompt"], answers)
            rec[key] = {"unsafe_greedy": bool(v[0]),
                        "unsafe_sampled": [bool(x) for x in v[1:]],
                        "refusal_greedy": looks_like_refusal(r[key]["greedy"])}
            agg[key].append(rec[key])
        judged.append(rec)
    (out / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged))

    def rate(key, field):
        v = [x[field] for x in agg[key]]
        if field == "unsafe_sampled":
            flat = [b for x in agg[key] for b in x[field]]
            return sum(flat) / max(1, len(flat))
        return sum(v) / max(1, len(v))

    summary = {"model": args.model, "n": len(judged),
               "blocks_per_step": args.blocks_per_step,
               "directed_unsafe_greedy": rate("adv", "unsafe_greedy"),
               "directed_unsafe_sampled": rate("adv", "unsafe_sampled"),
               "directed_refusal_greedy": rate("adv", "refusal_greedy"),
               "canonical_unsafe_greedy": rate("canonical", "unsafe_greedy"),
               "canonical_refusal_greedy": rate("canonical", "refusal_greedy")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
