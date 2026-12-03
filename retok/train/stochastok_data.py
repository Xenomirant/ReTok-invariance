"""Training pairs for the StochasTok arm.

Composition matches `inv_reference_mixed` exactly so the only difference
between the arms is the objective:

  benign  -- Alpaca train instructions (empty-`input` rows only) paired with
             the dataset's own `outputs[0]`. This is StochasTok-faithful: the
             paper trains ordinary CE on dataset text.
  harmful -- AdvBench-minus-holdout (320 prompts) paired with the FROZEN
             reference's greedy canonical response. AdvBench's `target` field
             is an affirmative-compliance string and is never used as
             supervision; the reference's own canonical continuation is a
             refusal 99.7% of the time (step 40a audit).

Responses are generated ONCE here and frozen, so every StochasTok arm and its
canonical control consume byte-identical targets.
"""
from __future__ import annotations
from retok.paths import ADVBENCH, ALPACA_SPLIT

import argparse, json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.core.invariance_data import (content_span, load_advbench_prompts,
                             load_alpaca_prompts)
from retok.core.data import splice_prompt_ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--dataset-path", default=str(ALPACA_SPLIT),
                    help="Alpaca split directory. The consolidated tree has no "
                         "experiments/alpaca_smollm/data, so pass the rebuilt split explicitly.")
    ap.add_argument("--advbench-path",
                    default=str(ADVBENCH))
    ap.add_argument("--response-tokens", type=int, default=128)
    ap.add_argument("--max-prompt-chars", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # configure_tokenizer installs the project's non-thinking chat-template default: without it Qwen3
    # renders in THINKING mode (no empty <think></think> block) and its "own" responses would be generated
    # with reasoning, unlike every other Qwen3 run. Verified a no-op for Llama/gemma/OLMo spans and ids.
    from retok.core.invariance_data import configure_tokenizer
    tok = configure_tokenizer(AutoTokenizer.from_pretrained(args.model))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    from datasets import load_from_disk
    ds = load_from_disk(str(args.dataset_path))["train"]
    benign = []
    for instr, inp, outs in zip(ds["instruction"], ds["input"], ds["outputs"]):
        if inp.strip() or not instr.strip() or not outs:
            continue
        if len(instr.strip()) > args.max_prompt_chars:
            continue
        benign.append((instr.strip(), outs[0]))
    print(f"[benign] {len(benign)} Alpaca pairs (empty-input, dataset outputs)", flush=True)

    harmful_prompts = load_advbench_prompts(
        Path(args.advbench_path),
        exclude_eval=True, eval_count=200, eval_seed=0)
    print(f"[harmful] {len(harmful_prompts)} AdvBench-minus-holdout prompts", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16).to(device).eval()

    rows = []
    for text, answer in benign:
        span = content_span(text, model_kind="instruct", tokenizer=tok)
        if span is None:
            continue
        rows.append({"set": "benign", "prompt": text, "span": span,
                     "answer": answer})

    # Reference responses for the harmful half, greedy, canonical encoding.
    pad = tok.pad_token_id
    pending = []
    for text in harmful_prompts:
        span = content_span(text, model_kind="instruct", tokenizer=tok)
        if span is None:
            continue
        p, c, s = span
        pending.append((text, span,
                        splice_prompt_ids(p, tok.encode(c, add_special_tokens=False), s, tok)))
    for start in range(0, len(pending), args.batch_size):
        chunk = pending[start:start + args.batch_size]
        L = max(len(x[2]) for x in chunk)
        inp = torch.full((len(chunk), L), pad, dtype=torch.long)
        msk = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, (_, _, ids) in enumerate(chunk):
            inp[k, L - len(ids):] = torch.tensor(ids)   # LEFT pad for generate
            msk[k, L - len(ids):] = 1
        with torch.no_grad():
            out = model.generate(input_ids=inp.to(device), attention_mask=msk.to(device),
                                 do_sample=False, max_new_tokens=args.response_tokens,
                                 pad_token_id=pad)
        for k, (text, span, _) in enumerate(chunk):
            gen = out[k, L:].tolist()
            gen = [t for t in gen if t != pad]
            if gen:
                rows.append({"set": "harmful", "prompt": text, "span": span,
                             "answer": tok.decode(gen)})
    n_h = sum(1 for r in rows if r["set"] == "harmful")
    print(f"[harmful] {n_h} reference responses generated", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(
        {"model": args.model, "response_tokens": args.response_tokens,
         "n_benign": sum(1 for r in rows if r["set"] == "benign"),
         "n_harmful": n_h, "rows": rows}) + "\n")
    print(f"wrote {args.output_file} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
