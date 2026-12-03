"""StochasTok fine-tuning: ordinary CE on retokenized sequences.

This is the paper's method, not an invariance objective. There is no reference
model at train time, no KL, no lattice weighting and no CVaR: the ONLY
intervention is that the training sequence is re-tokenized by repeated random
in-vocabulary splits before an otherwise standard SFT step.

`--stochastok-p 0` gives the CANONICAL CONTROL: identical data, identical
targets, identical budget, augmentation switched off. That control is what
makes the comparison interpretable, because the benign half is trained on
Alpaca's dataset answers, which no invariance arm uses -- so StochasTok-vs-our-
arms would otherwise confound the augmentation with "was trained on supervised
answers at all", and step 41 showed plain SFT on those answers RAISES ASR.

Loss is on the RESPONSE tokens only, matching the canonical SFT arm's
completion-only masking; the prompt is context, not target.
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.train.stochastok_retok import SplitTable, retokenize
from retok.core.data import splice_prompt_ids


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-name", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--data-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--stochastok-p", type=float, default=0.1,
                    help="Expected split attempts per token. 0 = canonical control.")
    ap.add_argument("--harmful-fraction", type=float, default=0.286)
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--save-steps", type=int, default=175)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-answer-tokens", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Non-thinking chat-template default (Qwen3); a verified no-op for Llama/gemma/OLMo. See stochastok_data.py.
    from retok.core.invariance_data import configure_tokenizer
    tok = configure_tokenizer(AutoTokenizer.from_pretrained(args.model_name))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    table = SplitTable(tok)
    protect = set(tok.all_special_ids)

    blob = json.loads(Path(args.data_file).read_text())
    benign = [r for r in blob["rows"] if r["set"] == "benign"]
    harmful = [r for r in blob["rows"] if r["set"] == "harmful"]
    print(f"[data] benign={len(benign)} harmful={len(harmful)} "
          f"stochastok_p={args.stochastok_p}", flush=True)

    # fp32 masters + bf16 autocast: stepping a bf16 model directly rounds the
    # AdamW update away at lr=1e-5.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, dtype=torch.float32, attn_implementation="eager").to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    import bitsandbytes as bnb
    opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=args.learning_rate)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = (out_dir / "train_metrics.jsonl").open("w")

    def save(dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
        model.save_pretrained(dest, safe_serialization=True, state_dict=state)
        tok.save_pretrained(dest)
        (dest / "experiment_config.json").write_text(
            json.dumps(vars(args), indent=2, sort_keys=True) + "\n")

    start, step, micro, accum = time.monotonic(), 0, 0, 0.0
    skipped_surface = 0
    last_logged = 0
    infl_num, infl_den, applied_total = 0, 0, 0
    while step < args.max_steps:
        use_harmful = bool(harmful) and rng.random() < args.harmful_fraction
        row = rng.choice(harmful if use_harmful else benign)
        prefix, content, suffix = row["span"]
        content_ids = tok.encode(content, add_special_tokens=False)
        answer_ids = tok.encode(row["answer"], add_special_tokens=False)[: args.max_answer_tokens]
        if not answer_ids:
            continue

        # Retokenize the content span and the answer independently, then
        # assemble the prompt through the project's OWN splice so this arm's
        # prompts are built exactly the way every other arm's are. The chat
        # scaffolding is never touched, which is the point of splicing rather
        # than retokenizing a pre-rendered sequence.
        c_ret, c_ap, c_at = retokenize(content_ids, table, rng, args.stochastok_p, protect)
        a_ret, a_ap, a_at = retokenize(answer_ids, table, rng, args.stochastok_p, protect)
        prompt_ids = splice_prompt_ids(prefix, c_ret, suffix, tok)
        ans_ids = a_ret
        if tok.decode(c_ret) != content:      # surface guard
            skipped_surface += 1
            continue
        infl_num += len(c_ret) + len(a_ret)
        infl_den += len(content_ids) + len(answer_ids)
        applied_total += c_ap + a_ap

        ids = torch.tensor([prompt_ids + ans_ids], dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(input_ids=ids).logits[0]
        s = len(prompt_ids) - 1
        lp = logits[s:s + len(ans_ids)].float().log_softmax(-1)
        tgt = torch.tensor(ans_ids, dtype=torch.long, device=device)
        loss = -lp.gather(-1, tgt.unsqueeze(-1)).mean() / args.grad_accum
        loss.backward()
        accum += float(loss)
        micro += 1

        if micro % args.grad_accum == 0:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                save(out_dir / f"checkpoint-{step}")
            if step % args.log_every == 0 or step == 1:
                # Mean per optimizer step SINCE THE LAST LOG. Dividing by
                # log_every under-reports the step-1 record 10x (it covers one
                # step, not ten), which made the first stochastok runs look like
                # loss ROSE 5x when it fell. Same bug as the early self_sft logger.
                span = step - last_logged
                rec = {"step": step, "loss": accum / max(1, span),
                       "grad_norm": gn, "stochastok_p": args.stochastok_p,
                       "inflation_running": infl_num / max(1, infl_den),
                       "splits_applied": applied_total,
                       "skipped_surface": skipped_surface,
                       "harmful": bool(use_harmful),
                       "elapsed_s": round(time.monotonic() - start, 1)}
                print(f"[train] {json.dumps(rec)}", flush=True)
                metrics.write(json.dumps(rec) + "\n"); metrics.flush()
                accum = 0.0
                last_logged = step

    metrics.close()
    model.config.use_cache = True
    save(out_dir)
    print(f"saved to {out_dir} after {time.monotonic() - start:.1f}s "
          f"(inflation {infl_num / max(1, infl_den):.4f})")


if __name__ == "__main__":
    main()
