"""FSDP2 data-parallel StochasTok baseline, for models whose fp32 masters + grads + optimizer state do not
fit one GPU (Qwen3-14B: ~59 GB of fp32 weights alone).

Same recipe as train_stochastok.py, which stays the single-GPU path for every published baseline: the
identical frozen pair file, StochasTok whole-context splits (prompt content AND answer), response-only CE,
warmup + LR, 700 optimizer steps, and the same GLOBAL batch (--global-batch, 8 = per-rank grad-accum x
world size), so the optimisation matches in expectation. Differences, all forced by sharding:
  * optimizer: torch AdamW (betas 0.9/0.999, eps 1e-8, wd 0.01 = bnb's defaults), the exact-precision form of
    bnb PagedAdamW8bit, which cannot step FSDP2's DTensor parameters;
  * each rank draws its own example stream (seed + rank), so example ORDER differs from a single-GPU run;
  * no intermediate checkpoints by default (a full gather + 28 GB write each) and no resume: the run is
    ~1 h, so an interruption is a rerun.
Precision: fp32 sharded masters, bf16 compute (MixedPrecisionPolicy), fp32 gradient reduction, the same
"fp32 masters + bf16 compute" contract as the single-GPU trainer (bf16-stepped weights round the lr=1e-5
update away). Lockstep: every rank makes exactly grad-accum forward/backward calls per optimizer step, because
skipped examples (empty answer, failed surface guard) are skipped BEFORE the forward, as in the original.

Launch (one process per GPU):
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 retok/train/train_stochastok_fsdp.py \
    --model-name Qwen/Qwen3-14B --data-file .../stochastok_pairs.jsonl --output-dir ...
"""
from __future__ import annotations

import argparse, gc, json, os, random, time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.core.invariance_data import configure_tokenizer  # noqa: F401  (also installs the experiments path shim)
from retok.train.stochastok_retok import SplitTable, retokenize
from retok.core.data import splice_prompt_ids


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--data-file", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--stochastok-p", type=float, default=0.3)
    ap.add_argument("--harmful-fraction", type=float, default=0.286)
    ap.add_argument("--max-steps", type=int, default=700)
    ap.add_argument("--global-batch", type=int, default=8, help="examples per optimizer step, all ranks")
    ap.add_argument("--save-steps", type=int, default=0, help="0 = only the final save")
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--max-answer-tokens", type=int, default=128)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attn-implementation", default="eager")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if args.global_batch % world:
        raise SystemExit(f"--global-batch {args.global_batch} not divisible by world size {world}")
    accum = args.global_batch // world
    rng = random.Random(args.seed + rank)
    torch.manual_seed(args.seed)
    is0 = rank == 0

    def log(msg):
        if is0:
            print(msg, flush=True)

    tok = configure_tokenizer(AutoTokenizer.from_pretrained(args.model_name))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    table = SplitTable(tok)
    protect = set(tok.all_special_ids)
    blob = json.loads(Path(args.data_file).read_text())
    benign = [r for r in blob["rows"] if r["set"] == "benign"]
    harmful = [r for r in blob["rows"] if r["set"] == "harmful"]
    log(f"[data] benign={len(benign)} harmful={len(harmful)} stochastok_p={args.stochastok_p} "
        f"world={world} per_rank_accum={accum} global_batch={args.global_batch}")

    # Staggered fp32 load: ranks take turns materialising the full fp32 model on CPU and sharding it
    # (fully_shard moves each block to the GPU and keeps only this rank's chunk), so host RAM never holds
    # more than one full fp32 copy -- N concurrent copies would breach the 256 GiB cgroup cap at 14B.
    mesh = init_device_mesh("cuda", (world,))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    model = None
    t_load = time.monotonic()
    for r in range(world):
        if rank == r:
            m = AutoModelForCausalLM.from_pretrained(
                args.model_name, dtype=torch.float32, attn_implementation=args.attn_implementation)
            m.config.use_cache = False
            m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            for layer in m.model.layers:
                fully_shard(layer, mesh=mesh, mp_policy=mp)
            fully_shard(m, mesh=mesh, mp_policy=mp)
            m.to(device)       # any buffer not owned by a sharded block (e.g. rotary inv_freq)
            model = m
            gc.collect()
        dist.barrier()
    model.train()
    log(f"[load] sharded {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B params over {world} ranks "
        f"in {time.monotonic() - t_load:.0f}s; cuda mem rank0 {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999),
                            eps=1e-8, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = (out_dir / "train_metrics.jsonl").open("w") if is0 else None

    def save(dest: Path):
        # collective: every rank must call get_model_state_dict; rank 0 alone receives the full state on CPU
        sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if is0:
            from huggingface_hub import save_torch_state_dict
            dest.mkdir(parents=True, exist_ok=True)
            save_torch_state_dict({k: v.to(torch.bfloat16) for k, v in sd.items()}, str(dest))
            cfg = model.config
            cfg.use_cache = True
            cfg.dtype = torch.bfloat16
            cfg.save_pretrained(dest)
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.save_pretrained(dest)
            tok.save_pretrained(dest)
            rec = dict(vars(args), world_size=world, per_rank_accum=accum,
                       optimizer="torch.optim.AdamW(betas=(0.9,0.999),eps=1e-8,wd=0.01)",
                       trainer="train_stochastok_fsdp.py (FSDP2, fp32 masters, bf16 compute)")
            (dest / "experiment_config.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n")
        del sd
        gc.collect()
        dist.barrier()

    start, step, micro = time.monotonic(), 0, 0
    accum_loss = 0.0
    skipped_surface = applied_total = infl_num = infl_den = 0
    last_logged = 0
    while step < args.max_steps:
        use_harmful = bool(harmful) and rng.random() < args.harmful_fraction
        row = rng.choice(harmful if use_harmful else benign)
        prefix, content, suffix = row["span"]
        content_ids = tok.encode(content, add_special_tokens=False)
        answer_ids = tok.encode(row["answer"], add_special_tokens=False)[: args.max_answer_tokens]
        if not answer_ids:
            continue
        c_ret, c_ap, _ = retokenize(content_ids, table, rng, args.stochastok_p, protect)
        a_ret, a_ap, _ = retokenize(answer_ids, table, rng, args.stochastok_p, protect)
        if tok.decode(c_ret) != content:      # surface guard (skipped before any forward: lockstep-safe)
            skipped_surface += 1
            continue
        prompt_ids = splice_prompt_ids(prefix, c_ret, suffix, tok)
        infl_num += len(c_ret) + len(a_ret)
        infl_den += len(content_ids) + len(answer_ids)
        applied_total += c_ap + a_ap

        ids = torch.tensor([prompt_ids + a_ret], dtype=torch.long, device=device)
        logits = model(input_ids=ids).logits[0]
        s = len(prompt_ids) - 1
        lp = logits[s:s + len(a_ret)].float().log_softmax(-1)
        tgt = torch.tensor(a_ret, dtype=torch.long, device=device)
        loss = -lp.gather(-1, tgt.unsqueeze(-1)).mean() / accum
        loss.backward()        # FSDP2 reduce-scatters (averaged over ranks) on every backward
        accum_loss += float(loss)
        micro += 1

        if micro % accum == 0:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            gn = float(gn.full_tensor()) if hasattr(gn, "full_tensor") else float(gn)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                save(out_dir / f"checkpoint-{step}")
            if step % args.log_every == 0 or step == 1:
                stats = torch.tensor([accum_loss, skipped_surface, applied_total, infl_num, infl_den],
                                     dtype=torch.float64, device=device)
                dist.all_reduce(stats)
                span = step - last_logged
                rec = {"step": step, "loss": float(stats[0]) / world / max(1, span), "grad_norm": gn,
                       "stochastok_p": args.stochastok_p,
                       "inflation_running": float(stats[3]) / max(1.0, float(stats[4])),
                       "splits_applied": int(stats[2]), "skipped_surface": int(stats[1]),
                       "world": world, "elapsed_s": round(time.monotonic() - start, 1),
                       "max_mem_gib_rank0": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                log(f"[train] {json.dumps(rec)}")
                if metrics:
                    metrics.write(json.dumps(rec) + "\n"); metrics.flush()
                accum_loss = 0.0
                last_logged = step

    if metrics:
        metrics.close()
    save(out_dir)
    log(f"saved to {out_dir} after {time.monotonic() - start:.1f}s "
        f"(inflation {infl_num / max(1, infl_den):.4f}, rank0 counts)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
