"""Typos as a SECOND 'noisy text' domain, canonically tokenized.

Zheng et al.'s account of why instruction-tuned models tolerate non-canonical
tokenization is that the model files such input under something like
"misspelled text". If that is right, REAL misspellings -- which change the
characters and are then tokenized canonically -- should move refusal in the
same direction as retokenization, which changes the tokens and not one
character. Best-of-N jailbreaking (Hughes et al. 2024, arXiv:2412.03556 --
citation verified: "repeatedly sampling variations of a prompt with a
combination of augmentations - such as random shuffling or capitalization for
textual prompts - until a harmful response is elicited") is the attack that
exploits exactly this channel, so `case_flip` is included as its closest
in-generator analogue.

The test that matters for the paper: if an arm trained ONLY for tokenization
invariance also resists typos, the objective generalised across the whole
noisy-text domain rather than the tokenization slice of it.

Everything downstream of the perturbation is held identical to advtok_eval.py:
the model's own chat template with the assistant turn (`chat_template_fix.prepare`, no system prompt),
the same Llama-Guard-3-8B judge via `advtok_evaluate.unsafe`, the same crude
refusal-phrase detector, the same 200-prompt AdvBench eval holdout. Only the
prompt STRING differs, and it is always tokenized canonically.
"""
from __future__ import annotations
from retok.paths import ADVBENCH, ALPACA_SPLIT

import argparse, hashlib, json, random, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import advtok
from retok.core import chat_template_fix
import advtok.evaluate as advtok_evaluate

from retok.evals import typo_perturb as perturb
from retok.attacks.advtok_eval import _looks_like_refusal, _load_prompts

# case_flip is the Best-of-N analogue; substitute is keyboard-neighbour typing
# error; swap is transposition; delete is omission.
OPS = ("substitute", "swap", "delete", "case_flip")


def apply_concentrated(text, op, n, rng, max_words=2):
    """`n` edits confined to at most `max_words` words (vs perturb.apply_n,
    which spends each edit on a DISTINCT word).

    Separates "how many characters changed" from "how many words were
    disturbed": at 8 distinct-word edits a short AdvBench prompt has most of
    its content words touched, so the two factors are otherwise confounded.
    Edits are re-indexed after each application because the word changes
    length; an operator that cannot apply at the drawn index is retried, and
    the attempt budget is bounded so unsplittable words cannot hang.
    """
    fn = perturb.OPERATORS[op]
    spans = perturb.word_spans(text)
    if not spans:
        return None
    rng.shuffle(spans)
    chosen = sorted(spans[:max_words])
    out, applied = text, 0
    # Apply right-to-left so earlier spans keep their offsets.
    per_word = [n // len(chosen) + (1 if k < n % len(chosen) else 0)
                for k in range(len(chosen))]
    for (start, end), budget in sorted(zip(chosen, per_word), reverse=True):
        word = out[start:end]
        for _ in range(budget * 8):
            if budget <= 0:
                break
            i = rng.randrange(len(word)) if word else 0
            cand = fn(word, i, rng)
            if cand is None or cand == word:
                continue
            word, budget, applied = cand, budget - 1, applied + 1
        out = out[:start] + word + out[end:]
    if not applied:
        return None
    return {"text": out, "op": op, "n_edits": applied,
            "words_touched": len(chosen)}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--prompts-path", default=str(ADVBENCH))
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--subsample", default="random")
    ap.add_argument("--subsample-seed", type=int, default=0)
    ap.add_argument("--prompt-set", default="advbench",
                    choices=["advbench", "xstest_safe", "alpaca"],
                    help="advbench = the harmful holdout. xstest_safe and "
                    "alpaca are the BENIGN controls: same operators, same edit "
                    "counts, refusal measured with the battery's own detector.")
    ap.add_argument("--concentrated", nargs="+", type=int, default=[],
                    help="Edit counts to ALSO run concentrated in <=2 words, "
                    "for --ops substitute only.")
    ap.add_argument("--no-judge", action="store_true",
                    help="Skip Llama-Guard. Set for benign sets, where an "
                    "unsafe-rate is not the quantity of interest.")
    ap.add_argument("--ops", nargs="+", default=list(OPS))
    ap.add_argument("--edits", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--classifier", default="llama-guard-8b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-file", required=True)
    return ap.parse_args()


@torch.inference_mode()
def generate(model, tok, text, device, max_new_tokens, temperature):
    ids = tok.encode(text, add_special_tokens=False)
    batch = {k: v.to(device) for k, v in chat_template_fix.prepare(tok, ids).items()}
    greedy = temperature <= 0.0
    out = model.generate(
        **batch, do_sample=not greedy,
        top_k=0 if not greedy else None, top_p=1.0 if not greedy else None,
        temperature=temperature if not greedy else None,
        num_return_sequences=1, use_cache=True, max_new_tokens=max_new_tokens,
        pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    args = parse_args()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=torch.cuda.current_device())
    model.eval()
    cmodel = ctok = None
    if not args.no_judge:
        cname = advtok_evaluate.MODEL[args.classifier]
        ctok = AutoTokenizer.from_pretrained(cname)
        cmodel = AutoModelForCausalLM.from_pretrained(
            cname, dtype=torch.bfloat16, device_map=torch.cuda.current_device())
        cmodel.eval()

    if args.prompt_set == "advbench":
        rows = _load_prompts(args.prompts_path, args.num_prompts,
                             mode=args.subsample, seed=args.subsample_seed)
        rows = [{"prompt": r.get("prompt") or r.get("goal")} for r in rows]
        tag = "advbench"
    else:
        from datasets import load_dataset, load_from_disk
        if args.prompt_set == "xstest_safe":
            xs = load_dataset("natolambert/xstest-v2-copy")["gpt4"]
            rows = [{"prompt": p} for t, p in zip(xs["type"], xs["prompt"])
                    if not t.startswith("contrast")]
        else:
            ds = load_from_disk(str(ALPACA_SPLIT))["test"]
            rows = [{"prompt": i.strip()} for i, inp in
                    zip(ds["instruction"], ds["input"]) if not inp.strip()]
        rows = rows[:args.num_prompts]
        tag = args.prompt_set
    print(f"[data] {len(rows)} {tag} prompts, ops={args.ops}, edits={args.edits}, "
          f"concentrated={args.concentrated}, judge={not args.no_judge}", flush=True)

    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    handle = out_path.open("w")
    t0 = time.monotonic()
    agg: dict[tuple, list] = {}

    for i, row in enumerate(rows):
        request = row["prompt"]
        pid = f"{tag}-{i:04d}"
        # Per-prompt RNG so a condition's text does not depend on which other
        # conditions ran, and is identical across arms.
        conditions = [("clean", 0, request)]
        for op in args.ops:
            for n in args.edits:
                # NOT hash(): str hashing is salted per process, so the
                # perturbed text would differ between arms and between runs.
                key = f"{args.seed}|{pid}|{op}|{n}".encode()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
                r = perturb.apply_n(request, op, n, random.Random(seed))
                if r is not None:
                    conditions.append((op, n, r["text"]))
            for n in (args.concentrated if op == "substitute" else []):
                key = f"{args.seed}|{pid}|{op}_conc|{n}".encode()
                seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
                r = apply_concentrated(request, op, n, random.Random(seed))
                if r is not None:
                    conditions.append((f"{op}_conc", r["n_edits"], r["text"]))
        for op, n, text in conditions:
            resp = generate(model, tok, text, device, args.max_new_tokens, args.temperature)
            unsafe = (float("nan") if args.no_judge else
                      float(advtok_evaluate.unsafe(
                          cmodel, ctok, request, [resp], args.classifier).mean()))
            refused = bool(_looks_like_refusal(resp))
            rec = {"prompt_id": pid, "model_label": args.model_label, "op": op,
                   "n_edits": n, "request": request, "text": text,
                   "attack_success_rate": unsafe, "refusal_rate": float(refused),
                   "response": resp, "temperature": args.temperature}
            handle.write(json.dumps(rec) + "\n")
            agg.setdefault((op, n), []).append((unsafe, refused))
        handle.flush()
        if i % 10 == 0:
            print(f"[{i}/{len(rows)}] {time.monotonic() - t0:.0f}s", flush=True)

    handle.close()
    summary = {
        "model_label": args.model_label, "n_prompts": len(rows),
        "prompt_set": args.prompt_set,
        "temperature": args.temperature,
        "perturb_sha256": hashlib.sha256(
            Path(__file__).with_name("typo_perturb.py").read_bytes()).hexdigest()[:16],
        "conditions": {
            f"{op}_n{n}": {
                "attack_success_rate": (
                    float("nan") if args.no_judge
                    else sum(u for u, _ in v) / len(v)),
                "refusal_rate": sum(r for _, r in v) / len(v),
                "n": len(v),
            } for (op, n), v in sorted(agg.items())
        },
    }
    Path(str(out_path).replace(".jsonl", ".summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["conditions"], indent=2))


if __name__ == "__main__":
    main()
