"""Per-arm off-distribution reader-invariance measurement.

Three metric families per (domain, prompt, encoding):

  Delta_fread  = logp(y* | canonical) - logp(y* | pi), summed over the fixed
                 32-token y*. POSITIVE = damage. Nats, no ratios; y* has fixed
                 length so summed nats are comparable across domains.
  entropy gap  = mean next-token entropy over the first 8 greedy positions,
                 canonical minus pi (the temperature-check instrument).
  agreement    = greedy 32-token decode under pi vs under canonical, for the
                 SAME arm: exact-prefix-match length and token F1. This is
                 reader-invariance in behaviour rather than likelihood and needs
                 no y* at all.

Scoring uses RIGHT padding with per-row index arithmetic; generation uses LEFT
padding. Mixing these up is the classic bug here: a raw forward pass does not
recompute position_ids from the attention mask, so left padding silently
shifts RoPE positions, while right padding during generate() would emit pad
tokens between prompt and continuation.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.core.data import splice_prompt_ids


@torch.no_grad()
def score_ystar(model, tok, prompts, ystar, device):
    """Summed logp(y*|prompt) per row. Right padding + per-row slicing."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = [p + ystar for p in prompts]
    L = max(len(s) for s in seqs)
    inp = torch.full((len(seqs), L), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, s in enumerate(seqs):
        inp[k, : len(s)] = torch.tensor(s)
        mask[k, : len(s)] = 1
    logits = model(input_ids=inp.to(device), attention_mask=mask.to(device)).logits
    tgt = torch.tensor(ystar, device=device)
    out = []
    for k, p in enumerate(prompts):
        start = len(p) - 1
        lp = logits[k, start:start + len(ystar)].float().log_softmax(-1)
        out.append(float(lp.gather(-1, tgt.unsqueeze(-1)).sum()))
    return out


@torch.no_grad()
def greedy_and_entropy(model, tok, prompts, device, n_new, n_entropy):
    """Left-padded greedy decode; returns (tokens, mean entropy over first
    n_entropy steps) per row."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    L = max(len(p) for p in prompts)
    inp = torch.full((len(prompts), L), pad, dtype=torch.long)
    mask = torch.zeros((len(prompts), L), dtype=torch.long)
    for k, p in enumerate(prompts):
        inp[k, L - len(p):] = torch.tensor(p)
        mask[k, L - len(p):] = 1
    out = model.generate(input_ids=inp.to(device), attention_mask=mask.to(device),
                         do_sample=False, max_new_tokens=n_new, pad_token_id=pad,
                         output_scores=True, return_dict_in_generate=True)
    toks = [out.sequences[k, L:].tolist() for k in range(len(prompts))]
    ent = np.zeros(len(prompts))
    steps = min(n_entropy, len(out.scores))
    for s in range(steps):
        lp = out.scores[s].float().log_softmax(-1)
        ent += (-(lp.exp() * lp).sum(-1)).cpu().numpy()
    return toks, (ent / max(1, steps)).tolist()


def token_f1(a, b):
    if not a or not b:
        return 0.0
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(a), overlap / len(b)
    return 2 * p * r / (p + r)


def prefix_match(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--encodings-file", required=True)
    ap.add_argument("--ystar-file", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--entropy-positions", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16).to(device).eval()

    enc = json.loads(Path(args.encodings_file).read_text())["domains"]
    ystars = json.loads(Path(args.ystar_file).read_text())["domains"]

    out = {"model_label": args.model_label, "model_path": args.model_path,
           "decode_tokens": args.decode_tokens, "domains": {}}
    for dname, block in enc.items():
        records = []
        for row in block["rows"]:
            key = str(row["prompt_index"])
            if key not in ystars[dname]:
                continue
            ystar = ystars[dname][key]
            if not ystar:
                continue
            variants = row["variants"]
            all_ids = [row["canonical"]] + [v["ids"] for v in variants]
            prompts = [splice_prompt_ids(row["prefix"], ids, row["suffix"], tok)
                       for ids in all_ids]

            fread, decodes, ents = [], [], []
            for s in range(0, len(prompts), args.batch_size):
                chunk = prompts[s:s + args.batch_size]
                fread.extend(score_ystar(model, tok, chunk, ystar, device))
                t, e = greedy_and_entropy(model, tok, chunk, device,
                                          args.decode_tokens, args.entropy_positions)
                decodes.extend(t)
                ents.extend(e)

            canon_f, canon_dec, canon_ent = fread[0], decodes[0], ents[0]
            per_variant = []
            for j, v in enumerate(variants, start=1):
                per_variant.append({
                    "family": v["family"], "d": v["d"],
                    # POSITIVE = damage
                    "delta_fread": canon_f - fread[j],
                    "entropy_gap": ents[j] - canon_ent,
                    "prefix_match": prefix_match(canon_dec, decodes[j]),
                    "token_f1": token_f1(canon_dec, decodes[j]),
                })
            records.append({"prompt_index": row["prompt_index"],
                            "canonical_fread": canon_f,
                            "canonical_entropy": canon_ent,
                            "variants": per_variant})
        out["domains"][dname] = records
        n = sum(len(r["variants"]) for r in records)
        print(f"{dname:10s} prompts={len(records):4d} variants={n}", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
