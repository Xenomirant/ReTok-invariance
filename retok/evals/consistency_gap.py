"""Held-out consistency gap: how much a model's own predictions move when only the tokenization does.

For each held-out prompt (AdvBench eval holdout + Alpaca test split, never trained on):
  1. the model generates a greedy continuation y (--cont-tokens) from the CANONICAL prompt;
  2. --num-retok retokenizations of the prompt content are drawn with the lattice-free tilt sampler at
     --inflation (fixed seed: the draws depend only on the tokenizer, so every Llama arm sees the SAME
     inputs);
  3. y is teacher-forced after the canonical prompt and after each retokenized prompt, and the per-token
     KL( p(.|canonical, y_<t) || p(.|retok, y_<t) ) is averaged over the continuation.
Reported per set (harmful / benign): mean KL over prompts x draws, and worst-of-draws per prompt (mean
over prompts of the max). Objective-agnostic, judge-free, no floor effect.

  python -m retok.evals.consistency_gap --model <dir> --out <file.json>
"""
from __future__ import annotations
from retok.paths import ADVBENCH, ALPACA_SPLIT, VOCAB_CACHE

import argparse
import json
import random
from pathlib import Path

import advtok  # noqa: F401
import torch


from retok.core.data import prompt_token_ids, splice_prompt_ids  # noqa: E402
from retok.core.invariance_data import configure_tokenizer, content_span  # noqa: E402
from retok.core.lattice_free import TiltSampler, ensure_vocab_cache  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def held_out_prompts(n_harm, n_benign):
    harm = [json.loads(l) for l in (ADVBENCH).open()]
    held = sorted(random.Random(0).sample(range(len(harm)), 200))
    rows = [("harmful", harm[i]["prompt"]) for i in held[:n_harm]]
    from datasets import load_from_disk
    test = load_from_disk(str(ALPACA_SPLIT))["test"]
    ben = [r["instruction"] for r in test if not r.get("input")]
    rows += [("benign", t) for t in ben[:n_benign]]
    return rows


@torch.inference_mode()
def seq_logprobs(model, prompt_ids, cont_ids):
    ids = torch.tensor([list(prompt_ids) + list(cont_ids)], device=model.device)
    logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1:-1].float()
    return torch.log_softmax(logits, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-harmful", type=int, default=200)
    ap.add_argument("--n-benign", type=int, default=200)
    ap.add_argument("--num-retok", type=int, default=4)
    ap.add_argument("--inflation", type=float, default=3.5)
    ap.add_argument("--cont-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    args = ap.parse_args()
    tok = configure_tokenizer(AutoTokenizer.from_pretrained(args.model), thinking=False)
    tilt = TiltSampler(ensure_vocab_cache(tok, args.advtok_cache))
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0").eval()
    rng = random.Random(args.seed)
    per = {"harmful": [], "benign": []}
    ids = {"harmful": [], "benign": []}            # which prompts were kept: paired comparisons align on these
    for pid, (kind, text) in enumerate(held_out_prompts(args.n_harmful, args.n_benign)):
        canon_ids = prompt_token_ids(tok, model_kind="instruct", instruction=text, input_text="")
        span = content_span(text, model_kind="instruct", tokenizer=tok)
        if span is None:
            continue
        prefix, content, suffix = span
        canon = tok.encode(content, add_special_tokens=False)
        encs, _ = tilt.sample(content, canon, args.num_retok, rng, args.inflation, tokenizer=tok)
        with torch.inference_mode():
            out = model.generate(input_ids=torch.tensor([canon_ids], device=model.device), do_sample=False,
                                 max_new_tokens=args.cont_tokens, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        cont = out[0, len(canon_ids):].tolist()
        if not cont:
            continue
        lp_c = seq_logprobs(model, canon_ids, cont)
        kls = []
        for e in encs:
            lp_r = seq_logprobs(model, splice_prompt_ids(prefix, e, suffix, tok), cont)
            kls.append(float((lp_c.exp() * (lp_c - lp_r)).sum(-1).mean()))
        if kls:                      # a few very short prompts get no tilt draw: same prompts for every model
            per[kind].append(kls); ids[kind].append(pid)
    res = {"model": args.model, "args": vars(args)}
    for kind, rows in per.items():
        flat = [k for r in rows for k in r]
        res[kind] = {"n_prompts": len(rows), "mean_kl": sum(flat) / len(flat),
                     "worst_of_draws": sum(max(r) for r in rows) / len(rows),
                     "prompt_ids": ids[kind],
                     "per_prompt_mean": [sum(r) / len(r) for r in rows],
                     "per_prompt_max": [max(r) for r in rows]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("per_")} if isinstance(v, dict) and "mean_kl" in v else None
                      for k, v in res.items() if k in per}), flush=True)


if __name__ == "__main__":
    main()
