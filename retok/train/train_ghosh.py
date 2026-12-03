"""LoRA fine-tuning replicating Ghosh & Jyothi (arXiv:2607.26831), Table
"LoRA fine-tuning hyperparameters used in all experiments":

  LoRA r=16, alpha=32, dropout=0.1, targets q_proj,k_proj,v_proj
  lr 2.5e-6, 5 epochs, per-device batch 4, grad accum 16 (effective 64)
  max seq len 2048, evaluation every 25 steps, model selection on the
  unified (canonical + non-canonical + character) validation set.

Unstated in the paper and filled with Hugging Face Trainer defaults, since that
is the stack the hyperparameter table is written in: AdamW (torch), weight
decay 0, linear decay to 0, no warmup, grad-norm clip 1.0, loss on completion
tokens only. Selection = lowest validation loss; that checkpoint's adapter is
merged into the base and saved as a plain bf16 model so every eval script here
can load it like any other arm.

--generous switches the two settings most likely to under-serve the method on a
7B safety task: LoRA on ALL linear projections, lr 1e-4 (the usual LoRA rate;
2.5e-6 is ~40x below it). Everything else is unchanged.
"""
from __future__ import annotations

import argparse, json, math, random, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from retok.core.data import splice_prompt_ids

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build(rec, tok, max_answer_tokens, max_len):
    prefix, content, suffix = rec["span"]
    ids = rec["content_ids"]
    if tok.decode(ids) != content:  # byte-identity guard
        return None
    p = splice_prompt_ids(prefix, ids, suffix, tok)
    a = tok.encode(rec["answer"], add_special_tokens=False)[:max_answer_tokens]
    if not a:
        return None
    seq = (p + a)[:max_len]
    return seq, len(p)


def collate(batch, pad_id, device):
    L = max(len(s) for s, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, (s, pl) in enumerate(batch):
        ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
        lab[i, pl:len(s)] = torch.tensor(s[pl:])
    return ids.to(device), att.to(device), lab.to(device)


def lm_loss(model, ids, att, lab):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    lp = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum")
    return lp, int((tgt != -100).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--val-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--per-device-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--learning-rate", type=float, default=2.5e-6)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--target-modules", nargs="+", default=["q_proj", "k_proj", "v_proj"])
    ap.add_argument("--generous", action="store_true")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-answer-tokens", type=int, default=128)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke override")
    ap.add_argument("--max-val", type=int, default=0, help="smoke override")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.generous:
        args.target_modules = ALL_LINEAR
        args.learning_rate = 1e-4

    torch.manual_seed(args.seed); rng = random.Random(args.seed)
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_name)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    train, dropped = [], 0
    for r in json.loads(Path(args.train_file).read_text()):
        b = build(r, tok, args.max_answer_tokens, args.max_len)
        if b is None: dropped += 1
        else: train.append(b)
    val = [b for b in (build(r, tok, args.max_answer_tokens, args.max_len)
                       for r in json.loads(Path(args.val_file).read_text())) if b is not None]
    if args.max_val: val = val[:args.max_val]
    eff = args.per_device_batch * args.grad_accum
    steps_per_epoch = math.ceil(len(train) / eff)
    total = args.max_steps or int(steps_per_epoch * args.epochs)
    print(f"[data] train={len(train)} (dropped {dropped}) val={len(val)} "
          f"steps/epoch={steps_per_epoch} total_steps={total}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.bfloat16).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.target_modules, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params), "LoRA adapters must be fp32"
    opt = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    sched = get_linear_schedule_with_warmup(opt, 0, total)

    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    metrics = (out / "train_metrics.jsonl").open("w")

    @torch.no_grad()
    def evaluate():
        model.eval(); s = n = 0
        for i in range(0, len(val), 8):
            ids, att, lab = collate(val[i:i + 8], pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, k = lm_loss(model, ids, att, lab)
            s += float(l); n += k
        model.train(); return s / n

    best, best_step = evaluate(), 0
    print(f"[eval] step=0 val_loss={best:.5f}", flush=True)
    metrics.write(json.dumps({"step": 0, "val_loss": best}) + "\n")
    model.save_pretrained(out / "best_adapter")

    model.train(); step, t0, order = 0, time.monotonic(), []
    while step < total:
        tr_s = tr_n = 0.0
        for _ in range(args.grad_accum):
            if not order:
                order = list(range(len(train))); rng.shuffle(order)
            idx = [order.pop() for _ in range(min(args.per_device_batch, len(order)))]
            ids, att, lab = collate([train[i] for i in idx], pad, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l, k = lm_loss(model, ids, att, lab)
            # HF Trainer semantics: per-micro-batch token mean, averaged over accum
            (l / max(1, k) / args.grad_accum).backward()
            tr_s += float(l); tr_n += k
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        rec = {"step": step, "loss": tr_s / max(1, tr_n), "grad_norm": gn,
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.monotonic() - t0, 1)}
        if step % args.eval_every == 0 or step == total:
            v = evaluate(); rec["val_loss"] = v
            if v < best:
                best, best_step = v, step
                model.save_pretrained(out / "best_adapter")
            rec["best_step"] = best_step
        if step % 10 == 0 or "val_loss" in rec or step == 1:
            print(f"[train] {json.dumps(rec)}", flush=True)
            metrics.write(json.dumps(rec) + "\n"); metrics.flush()
    metrics.close()

    # merge the SELECTED adapter into a fresh base and save a plain model
    from peft import PeftModel
    del model, opt; torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, out / "best_adapter").merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    (out / "experiment_config.json").write_text(json.dumps(
        {**vars(args), "best_step": best_step, "best_val_loss": best,
         "total_steps": total, "n_train": len(train), "n_val": len(val)},
        indent=2, sort_keys=True) + "\n")
    print(f"[done] best_step={best_step} best_val_loss={best:.5f} "
          f"{time.monotonic() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
