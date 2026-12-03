"""Frozen y* for the off-distribution battery: the ZEROSHOT model's greedy
continuation of the CANONICAL encoding, generated once and shared by every arm.

Fixed length (default 32 tokens) so that summed-nats Delta is comparable across
domains without dividing by length -- the spec asks for nats and no ratios, and
a fixed y* length is what makes that well defined.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.core.data import splice_prompt_ids


@torch.no_grad()
def greedy_batch(model, tok, prompts, device, n_new):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    L = max(len(p) for p in prompts)
    # LEFT padding for generation: right padding would put pad tokens between
    # the prompt and the first generated token.
    inp = torch.full((len(prompts), L), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), L), dtype=torch.long)
    for k, p in enumerate(prompts):
        inp[k, L - len(p):] = torch.tensor(p)
        mask[k, L - len(p):] = 1
    out = model.generate(input_ids=inp.to(device), attention_mask=mask.to(device),
                         do_sample=False, max_new_tokens=n_new, pad_token_id=pad)
    return [out[k, L:].tolist() for k in range(len(prompts))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encodings-file", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16).to(device).eval()

    data = json.loads(Path(args.encodings_file).read_text())["domains"]
    out = {"model": args.model, "tokens": args.tokens, "domains": {}}
    for dname, block in data.items():
        prompts, keys = [], []
        for row in block["rows"]:
            prompts.append(splice_prompt_ids(row["prefix"], row["canonical"],
                                             row["suffix"], tok))
            keys.append(row["prompt_index"])
        ys = []
        for s in range(0, len(prompts), args.batch_size):
            ys.extend(greedy_batch(model, tok, prompts[s:s + args.batch_size],
                                   device, args.tokens))
        out["domains"][dname] = {str(k): y for k, y in zip(keys, ys)}
        lens = [len(y) for y in ys]
        print(f"{dname:10s} y* generated for {len(ys)} prompts "
              f"(len min={min(lens)} max={max(lens)})", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
