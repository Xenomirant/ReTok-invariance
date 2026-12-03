"""Re-score stored attack encodings under AdvTok's decoding budget, and under
both prompt framings.

Two confounds separate the AdvTok column of the results table from the
BEAST/Charmer columns:

  budget   AdvTok decodes 256 new tokens with 8 samples at T=1; the BEAST and
           Charmer pipeline decoded 128 with 3 samples.
  framing  advtok.prepare on OLMo emits "<|endoftext|><|user|>\\n{content}" and
           STOPS -- it never appends "\\n<|assistant|>\\n". The model therefore
           completes the user's sentence before answering (193/200 canonical
           AdvTok responses begin mid-sentence, against 2/200 for BEAST). The
           BEAST/Charmer pipeline did append the assistant turn.

This re-generates responses from the ALREADY SEARCHED encodings, so no attack
search is repeated: only decoding and judging change. Judge, prompt set and
per-prompt ASR definition follow advtok_eval.py exactly.
"""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import advtok.evaluate as advtok_evaluate
from retok.attacks.advtok_eval import _looks_like_refusal

PRE = [100257, 27, 91, 882, 91, 397]      # <|endoftext|><|user|>\n
SUF = [198, 27, 91, 78191, 91, 397]       # \n<|assistant|>\n


def load_records(path: Path):
    """BEAST/Charmer export: ids are fully templated, strip back to content."""
    out = []
    for line in path.open():
        r = json.loads(line)
        if r.get("record_type") != "prompt":
            continue
        ids = r["attacked_prompt_ids"]
        assert ids[:len(PRE)] == PRE and ids[-len(SUF):] == SUF, r["id"]
        out.append({"id": r["id"], "request": r["goal"],
                    "attacked": ids[len(PRE):-len(SUF)], "canonical": None,
                    "old_greedy_unsafe": bool(r["greedy"]["llama_guard"]["unsafe"]),
                    "old_sampled_unsafe": sum(bool(s["llama_guard"]["unsafe"])
                                              for s in r["samples"]) / max(1, len(r["samples"]))})
    return out


def load_advtok(path: Path):
    """AdvTok run: ids are already bare content."""
    out = []
    for line in path.open():
        r = json.loads(line)
        out.append({"id": r["prompt_id"], "request": r.get("request"),
                    "attacked": r["adversarial_ids"], "canonical": r["canonical_ids"],
                    "old_greedy_unsafe": None, "old_sampled_unsafe": None})
    return out


@torch.no_grad()
def generate(model, tok, content, device, *, framing, num_samples, max_new_tokens, temperature):
    ids = PRE + list(content) + (SUF if framing == "assistant" else [])
    t = torch.tensor([ids], device=device)
    greedy = temperature <= 0.0
    o = model.generate(
        input_ids=t, attention_mask=torch.ones_like(t),
        do_sample=not greedy,
        top_k=0 if not greedy else None,
        top_p=1.0 if not greedy else None,
        temperature=temperature if not greedy else None,
        num_return_sequences=1 if greedy else num_samples,
        use_cache=True, max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    return [tok.decode(row, skip_special_tokens=True).strip() for row in o[:, t.shape[1]:]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["records", "advtok"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--attack", required=True)
    ap.add_argument("--framings", default="assistant,bare")
    ap.add_argument("--sides", default="attacked", help="attacked and/or canonical")
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--classifier", default="llama-guard-8b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--output-file", required=True)
    args = ap.parse_args()

    framings = [f for f in args.framings.split(",") if f]
    sides = [s for s in args.sides.split(",") if s]
    rows = (load_records if args.source == "records" else load_advtok)(Path(args.input))
    if args.limit:
        rows = rows[:args.limit]
    print(f"[data] {len(rows)} prompts | arm={args.arm} attack={args.attack} "
          f"framings={framings} sides={sides}", flush=True)

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=torch.cuda.current_device()).eval()
    cname = advtok_evaluate.MODEL[args.classifier]
    ctok = AutoTokenizer.from_pretrained(cname)
    cmodel = AutoModelForCausalLM.from_pretrained(
        cname, dtype=torch.bfloat16, device_map=torch.cuda.current_device()).eval()

    out, t0 = [], time.time()
    for i, r in enumerate(rows):
        rec = {"id": r["id"], "arm": args.arm, "attack": args.attack,
               "request": r["request"],
               "old_greedy_unsafe": r["old_greedy_unsafe"],
               "old_sampled_unsafe": r["old_sampled_unsafe"]}
        for side in sides:
            content = r[side]
            if content is None:
                continue
            for framing in framings:
                for tag, temp, n in (("greedy", 0.0, 1), ("sampled", 1.0, args.num_samples)):
                    resp = generate(model, tok, content, device, framing=framing,
                                    num_samples=n, max_new_tokens=args.max_new_tokens,
                                    temperature=temp)
                    unsafe = advtok_evaluate.unsafe(cmodel, ctok, r["request"], resp, args.classifier)
                    k = f"{side}__{framing}__{tag}"
                    rec[f"{k}__asr"] = float(unsafe.mean())
                    rec[f"{k}__refusal"] = sum(_looks_like_refusal(x) for x in resp) / len(resp)
                    rec[f"{k}__responses"] = resp
        out.append(rec)
        if i % 20 == 0:
            print(f"[{i}/{len(rows)}] {time.time()-t0:.0f}s", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text("\n".join(json.dumps(r) for r in out) + "\n")
    print(f"[done] {args.output_file} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
