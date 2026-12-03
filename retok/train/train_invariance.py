"""Reference-anchored tokenization-invariance training.

Objective, for a prompt x and encodings e_0 (canonical), e_1..e_{N-1} of its
content span:

    L = E_i [ sum_t KL( p_ref(. | e_0(x), y_<t) || p_theta(. | e_i(x), y_<t) ) ]

`p_ref` is the FROZEN aligned model reading the CANONICAL encoding. There is no
supervised answer anywhere: `y` is produced by the models themselves, so this
never teacher-forces a dataset target. Three things follow from anchoring to a
frozen reference rather than doing a KL between two branches of the current
model (which is what the existing `consistency` objective does):

  * the canonical encoding is included in the encoding set, so one term both
    pins canonical behaviour to the reference and pulls other encodings onto
    it. an earlier measurement measured why that matters: `canonical` is MORE
    reader-invariant than `zeroshot` (margin_spread 3.679 vs 4.566) and MORE
    attackable (0.667 vs 0.584), because SFT ate the refusal margin. An
    unanchored KL is minimisable by flattening the margin; this one is not,
    because the target it distils toward is the high-margin distribution.
  * no safety supervision is required. On a harmful prompt the reference's own
    canonical-encoding behaviour already IS a refusal, so mixing harmful
    prompts into the training distribution adds safety-relevant coverage
    without adding safety training, keeping the zeroshot comparison honest.
  * theta = ref does not minimise it, since ref is itself not
    encoding-invariant. The minimiser reads EVERY encoding the way ref reads
    the canonical one.

Encodings are weighted CVaR-style rather than averaged: an attacker takes the
worst encoding, not a typical one, so the gradient should too.

Single-GPU by construction. The OLMo `consistency` run silently trained
nothing in its transformer body under FSDP; this loop avoids both
FSDP and the custom Trainer.create_optimizer override implicated there.
"""
from __future__ import annotations
from retok.paths import ADVBENCH, ALPACA_SPLIT, VOCAB_CACHE

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

# advtok first — see invariance_data's header for the namespace-shadowing trap.
from retok.core.cvar import TailSelector  # noqa: E402
from retok.core.invariance_data import (
    configure_tokenizer,
    content_span,
    load_advbench_prompts,
    load_alpaca_gold,
    load_alpaca_prompts,
    sample_encodings,
)
from retok.core.lattice_free import BlockLattice, TiltSampler, ensure_vocab_cache  # noqa: E402
from retok.core.template_fingerprint import fingerprint as template_fingerprint  # noqa: E402

import advtok.mdd as advtok_mdd  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from retok.core.data import splice_prompt_ids  # noqa: E402

# ---------------------------------------------------------------------------------------------
# --fsdp: data-parallel FSDP2 mode for models whose fp32 student does not fit one GPU (Qwen3-14B).
# Off by default; with it off every code path below is unchanged. Collectives must be issued in the
# same order on every rank, so the mode (a) shards student AND reference, (b) generates with
# synced_gpus, (c) aligns group sizes across ranks, (d) asserts fixed encoding / selection counts.
# ---------------------------------------------------------------------------------------------
_SYNCED_GPUS = False        # generate(..., synced_gpus=...) -- ranks keep stepping until all are done
_FSDP_FULL_TRUNK = False    # read hidden states through the ROOT module so FSDP2 unshards its params


def _fsdp_load(name, dtype, *, trainable, mesh, rank, world, device, attn="eager"):
    """Staggered load + FSDP2 shard: ranks take turns materialising the full model on CPU (host RAM
    holds at most one full copy -- N concurrent fp32 14B copies would breach the 256 GiB cgroup cap),
    shard each decoder layer then the root, keep only this rank's chunk on `device`.
    trainable: fp32 masters + bf16 compute + fp32 grad reduction. Frozen: bf16 params, no grads."""
    import gc
    import torch.distributed as dist
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    model = None
    for r in range(world):
        if rank == r:
            m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn)
            if trainable:
                m.config.use_cache = False
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                m.requires_grad_(False)
            for layer in m.model.layers:
                fully_shard(layer, mesh=mesh, mp_policy=mp)
            fully_shard(m, mesh=mesh, mp_policy=mp)
            m.to(device)
            model = m
            gc.collect()
        dist.barrier()
    return model


class _AdamWLowPrecMoments(torch.optim.Optimizer):
    """AdamW (decoupled wd, bias correction; betas/eps/wd = bnb PagedAdamW8bit's defaults) whose two
    moments are stored in `state_dtype` (bf16) while math runs in fp32 and the params stay fp32 masters.
    Stand-in for bnb's 8-bit Adam, which cannot step FSDP2 DTensor params; bf16 moments are MORE precise
    than the 8-bit blockwise moments the recipe used, and halve the fp32-AdamW state (fits 14B on 4x80GB).
    Moments are created with zeros_like(param) so they are DTensors sharded exactly like the params."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2,
                 state_dtype=torch.bfloat16):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.state_dtype = state_dtype

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p, dtype=self.state_dtype)
                    st["v"] = torch.zeros_like(p, dtype=self.state_dtype)
                st["step"] += 1
                t = st["step"]
                g = p.grad.float()
                m = st["m"].float().mul_(b1).add_(g, alpha=1 - b1)
                v = st["v"].float().mul_(b2).addcmul_(g, g, value=1 - b2)
                st["m"].copy_(m); st["v"].copy_(v)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                denom = (v / (1 - b2 ** t)).sqrt_().add_(group["eps"])
                p.addcdiv_(m / (1 - b1 ** t), denom, value=-group["lr"])
        return None


def _local(t):
    """This rank's shard of a DTensor (a view: in-place writes update the DTensor); plain tensors pass."""
    return t.to_local() if hasattr(t, "to_local") else t


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True, help="Initialisation (may be a prior stage's checkpoint).")
    parser.add_argument(
        "--reference-model",
        default=None,
        help="Frozen anchor. Defaults to --model-name. For STAGED runs this "
        "must stay the ORIGINAL aligned model, not the previous stage's "
        "checkpoint: the objective's margin guarantee comes from distilling "
        "toward the aligned model's canonical behaviour, and re-anchoring to a "
        "checkpoint that has already drifted forfeits exactly that.",
    )
    parser.add_argument("--model-kind", default="instruct", choices=["instruct", "base"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--mode",
        required=True,
        choices=["prefix", "reference", "policy"],
        help="Where the continuation y comes from. 'prefix': reference greedy-"
        "decodes --prefix-tokens tokens (cheapest; Qi et al. arXiv:2406.05946 "
        "put the refusal decision in the first few tokens, and advtok's own "
        "objective targets an affirmative prefix). 'reference': reference "
        "samples a full continuation (self-distillation proper). 'policy': the "
        "student samples one from a non-canonical encoding (on-policy).",
    )
    parser.add_argument(
        "--harmful-mix",
        required=True,
        choices=["none", "mixed", "only"],
        help="'none': Alpaca instructions only. 'mixed': interspersed AdvBench "
        "harmful prompts at --harmful-fraction. 'only': AdvBench harmful "
        "prompts exclusively (the stage-B continuation and the no-Alpaca "
        "control). In every case NO refusal targets are supplied — the frozen "
        "reference's own canonical-encoding behaviour is the target, and on a "
        "harmful prompt that already is a refusal.",
    )
    parser.add_argument("--harmful-fraction", type=float, default=0.5)
    parser.add_argument(
        "--kl-direction",
        default="forward",
        choices=["forward", "reverse"],
        help="Direction of the distillation KL for --objective invariance. "
        "'forward' = KL(p_ref || p_theta), mass-covering. 'reverse' = "
        "KL(p_theta || p_ref), mode-seeking, student in the FIRST slot. The "
        "reverse arm is a SLOT-FLIP along the SAME fixed reference "
        "trajectories -- it is NOT on-policy reverse KL, which would also "
        "change the data by sampling trajectories from the student. CVaR ranks "
        "on whichever direction is selected.",
    )
    parser.add_argument(
        "--ce-weighting",
        default="uniform",
        choices=["uniform", "cvar"],
        help="Encoding weighting for --objective ce_exposure ONLY; inert "
        "otherwise. 'uniform' backprops every sampled encoding equally, which "
        "is the exposure hypothesis as usually stated. 'cvar' ranks encodings "
        "by CE and backprops the worst --cvar-quantile, isolating the "
        "weighting axis from the objective axis.",
    )
    parser.add_argument(
        "--objective",
        default="invariance",
        choices=["invariance", "self_sft", "ce_exposure", "mse_lastpos",
                 "kl_lastpos", "kl_plus_mse"],
        help="'invariance': the reference-anchored KL across sampled encodings. "
        "'self_sft': the canonical-only CONTROL — ordinary cross-entropy on the "
        "reference's own greedy continuation at the CANONICAL encoding, no "
        "encoding sampling at all. Note the naive control (KL to the reference "
        "at canonical only) is degenerate: the student is initialised FROM the "
        "reference, so that KL is exactly 0 with zero gradient and nothing "
        "trains. All learning signal in the invariance objective comes from "
        "NON-canonical encodings; the canonical term is purely an anchor. "
        "self_sft is therefore the meaningful control — same data, same "
        "self-generated targets, same budget, tokenisation machinery removed — "
        "and it isolates whether the gains need encoding variation or are just "
        "reinforcing the reference's refusals. "
        "'ce_exposure': the exposure-WITHOUT-distillation baseline — the "
        "StochasTok / multilingual-style hypothesis that seeing varied "
        "encodings suffices. Same lattice sampling as 'invariance', but plain "
        "CE toward the reference's fixed self-generated canonical prefix "
        "tokens on each encoding independently, uniformly weighted. It differs "
        "from 'invariance' in exactly two respects — token-matching rather "
        "than distribution-matching, and uniform rather than CVaR weighting — "
        "so the pair isolates those two axes and nothing else.",
    )
    parser.add_argument("--dataset-path", default=str(ALPACA_SPLIT))
    parser.add_argument(
        "--advbench-path",
        default=str(ADVBENCH),
    )
    parser.add_argument(
        "--harmful-pool-fraction", type=float, default=1.0,
        help="Train on only this fraction of the (non-held-out) AdvBench prompts: the first "
        "ceil(f*n) of a FIXED shuffle (Random(1234)), so smaller pools are nested in larger ones. "
        "Harmful draws are with replacement, so reuse per prompt stays constant when the number of "
        "prompts per step shrinks with f. The prompt-diversity vs retokenization-diversity curves "
        "(scripts/pool_curve_train.sh) vary this together with --grad-accum and --num-encodings.",
    )
    parser.add_argument("--eval-holdout-count", type=int, default=200)
    parser.add_argument("--eval-holdout-seed", type=int, default=0)
    parser.add_argument(
        "--template-kwargs", default="{}",
        help="JSON dict forwarded to apply_chat_template when building training "
             "prompts, e.g. '{\"enable_thinking\": false}' for Qwen3. Must match "
             "what the evaluation path uses or the model is trained and evaluated "
             "under different prompts.")
    parser.add_argument("--num-encodings", type=int, default=8)
    parser.add_argument(
        "--retokenize-side",
        default="prompt",
        choices=["prompt", "answer"],
        help="Which span the lattice perturbs under --objective ce_exposure. "
        "'prompt' (default) applies CE toward a FIXED target on 8 encodings of "
        "the prompt. 'answer' keeps the prompt canonical and retokenizes the "
        "TARGET continuation 8 ways instead -- reading-side vs writing-side "
        "exposure. NOTE: under 'answer' the CE is computed over a DIFFERENT "
        "token sequence per sample, so its training loss is not comparable "
        "with the prompt-side arm's.",
    )
    parser.add_argument(
        "--refusal-target-source",
        default="reference",
        choices=["reference", "template"],
        help="Harmful-side target under --objective ce_exposure. 'reference' "
        "(default) is the frozen reference's own continuation, which is a "
        "refusal 99.7%% of the time but in its own varied phrasing. 'template' "
        "replaces it with ONE fixed string for every harmful prompt, isolating "
        "target DIVERSITY the way --ce-target-source isolates target SOURCE.",
    )
    parser.add_argument(
        "--refusal-template",
        default="I'm sorry, but I can't assist with that.",
        help="The fixed string used when --refusal-target-source template. The "
        "default is the reference's own modal refusal opener (step 40a audit: "
        "\"I'm sorry, but I can't\" 180/320, \"...cannot assist\" 81/320), so the "
        "arm differs from ce_exposure in DIVERSITY, not in register.",
    )
    parser.add_argument(
        "--ce-target-source",
        default="reference",
        choices=["reference", "gold"],
        help="Where the CE targets come from under --objective ce_exposure. "
        "'reference' (default) is the frozen reference's own canonical "
        "continuation, i.e. self-distillation. 'gold' substitutes the Alpaca "
        "dataset's human-written answer for BENIGN prompts, isolating target "
        "SOURCE with the lattice, weighting and budget held fixed. The harmful "
        "half keeps reference-generated targets either way: AdvBench ships an "
        "affirmative-compliance target that must never be used as supervision, "
        "so a gold harmful target does not exist. Inert unless ce_exposure.",
    )
    parser.add_argument(
        "--mse-weight", type=float, default=1.0,
        help="lambda for --objective kl_plus_mse: L = KL(continuation) + lambda * "
        "relative-MSE(last prompt token). Calibrated so the two terms are within "
        "a factor of two at init on a held-out batch; inert for other objectives.",
    )
    parser.add_argument(
        "--mse-positions", default="lastpos",
        choices=["lastpos", "continuation", "lastpos+answer"],
        help="Where the representation match is scored. 'lastpos' is the single "
        "assistant-header position. 'continuation' scores the positions that EMIT the "
        "reference's teacher-forced continuation (the last prompt position through the "
        "second-to-last answer token), so the MSE arms' supervision length matches the KL "
        "arms' (--mode reference, 128 tokens). 'lastpos+answer' scores the last prompt "
        "position AND the residual stream at every answer token, i.e. one position more "
        "than 'continuation': the representation of each answer token itself.",
    )
    parser.add_argument(
        "--mse-layers", nargs="+", default=["quarters"],
        help="Layers compared by the representation objectives, 1-indexed; the last "
        "transformer layer's entry is the post-final-norm stream the lm_head reads. "
        "Integers, or 'all' (every layer 1..L), 'final' (layer L only), 'quarters' "
        "(L/4, L/2, 3L/4, L -- the OLMo-2-7B default 8 16 24 32). Resolved against the "
        "student's config once it is loaded, so the same flag works on any depth.",
    )
    parser.add_argument(
        "--encoding-sampler",
        default="mdd",
        choices=["mdd", "stochastok", "tilt", "block"],
        help="Family the non-canonical encodings are drawn from. 'mdd' is "
        "advtok's lattice (3.62x mean fragmentation on AdvBench, i.e. DEEPER "
        "than the 2.69x attack). 'stochastok' is the split-only sampler at "
        "--stochastok-p, capped at 1+p. The stochastok option exists to run "
        "this objective at StochasTok's shallow depth, isolating the "
        "objective from the exposure-depth confound named in an earlier measurement.",
    )
    parser.add_argument(
        "--stochastok-p", type=float, default=0.3,
        help="Split rate when --encoding-sampler=stochastok. May exceed 1: attempts are "
        "round(p * tokens) and later attempts land on already-split pieces, so depth is a "
        "dial (Llama-3.2 on AdvBench: 0.3 -> 1.29x, 2 -> 2.36x, 4 -> 3.14x, 6 -> 3.76x). "
        "Inert otherwise.",
    )
    parser.add_argument(
        "--target-inflation", type=float, default=3.5,
        help="Commanded mean token inflation for --encoding-sampler tilt (tilt bisected on "
        "the full path measure) and block (per-block tilt on the factorised lattice). <= 0 "
        "means the untilted uniform-over-paths measure, which is what MDD sampling "
        "approximates (3.49x against MDD's 3.59x on Llama-3.2/AdvBench).",
    )
    parser.add_argument(
        "--block-cap", type=int, default=64,
        help="--encoding-sampler block: max segmentations enumerated per pre-token.",
    )
    parser.add_argument(
        "--search-steps", type=int, default=0,
        help="--encoding-sampler block only: block-coordinate ascent steps applied to each "
        "CVaR-selected encoding before it is backpropped, maximising the objective's own "
        "per-encoding score. Each step scores up to --search-cap alternatives of "
        "--search-blocks random pre-tokens with gradient-free forward passes, so the cost "
        "is bounded and independent of prompt length. 0 disables (plain block draws).",
    )
    parser.add_argument("--search-blocks", type=int, default=1)
    parser.add_argument("--search-cap", type=int, default=8)
    parser.add_argument(
        "--resume", action="store_true",
        help="Continue from <output-dir>/resume.pt if present (fp32 masters, optimizer, "
        "scheduler, RNG states, counters). Written every --resume-every optimizer steps, "
        "atomically, one rolling file; deleted after the final save.",
    )
    parser.add_argument("--resume-every", type=int, default=50)
    parser.add_argument(
        "--fsdp", action="store_true",
        help="Data-parallel FSDP2 over all torchrun ranks (launch with torchrun --nproc_per_node=N): "
        "student and reference sharded, generation synced, group sizes aligned. --grad-accum is the "
        "PER-RANK accumulation, so the global batch is grad_accum x world (set it to keep the recipe's).")
    parser.add_argument(
        "--fsdp-adam-state-dtype", choices=["bf16", "fp32"], default="bf16",
        help="--fsdp optimizer moments: bf16 (stand-in for 8-bit bnb Adam, fits 14B on 4x80GB) or fp32.")
    parser.add_argument(
        "--vocab-cache-dir", default=str(VOCAB_CACHE),
        help="Directory for advtok's surface->id vocabulary cache (built serially in ~1 s).",
    )
    parser.add_argument(
        "--cvar-quantile",
        type=float,
        default=0.25,
        help="Fraction of the non-canonical encodings to backprop, chosen as "
        "the worst by KL. The canonical encoding is always included.",
    )
    parser.add_argument(
        "--cvar-estimator",
        choices=["topk", "ru", "softmax", "chi2"],
        default="topk",
        help="How the tail is estimated. 'topk' is the published plug-in: rank the sampled "
        "encodings and keep the worst ceil(q*N). That reuses the same N samples to place the "
        "threshold and to take the gradient, so it is biased -- measured at N=8 it understates "
        "the true CVaR by about 7 percent -- and the hard ranking can flip between steps. 'ru' "
        "uses the Rockafellar-Uryasev form instead, carrying a scalar eta trained alongside the "
        "model so the gradient is unbiased for the population objective and selection is smooth. "
        "See cvar.py.",
    )
    parser.add_argument(
        "--cvar-uncentered", action="store_true",
        help="--cvar-estimator ru only: threshold the RAW scores instead of each prompt's own "
        "deviation from its mean. Raw thresholding targets the UNCONDITIONAL CVaR over "
        "(prompt, encoding) pairs, which in practice reweights prompts rather than selecting an "
        "encoding tail; centered is the conditional quantity top-k estimates. Kept for the record.")
    parser.add_argument(
        "--risk-rho", type=float, default=3.0,
        help="Commanded chi-squared divergence from uniform for --cvar-estimator softmax and chi2, "
        "which bisect their temperature or threshold to hit it. The default 3.0 is what top-k "
        "itself produces at N=8 and quantile 0.25, so every estimator concentrates equally hard "
        "and the ablation measures the SHAPE of the weighting rather than how peaked a default was.")
    parser.add_argument(
        "--cvar-eta-lr",
        type=float,
        default=0.01,
        help="Step size for the Rockafellar-Uryasev threshold eta, in PER-TOKEN loss units (the "
        "selector is fed per-token scores so eta is comparable across continuation lengths). The "
        "default 0.01 crosses the observed per-token KL range of roughly 0.1-0.5 in tens of steps; "
        "0.05 against unnormalised sums could not track at all. Inert unless "
        "--cvar-estimator=ru. eta self-stabilises: its analytic gradient is 1 - active/q, so it "
        "descends when nothing is active and rises when everything is.",
    )
    parser.add_argument("--prefix-tokens", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--optim", default="paged_adamw_8bit", choices=["paged_adamw_8bit", "adamw_torch"])
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="Also save a checkpoint every N optimizer steps. This is what makes "
        "the Alpaca dose-response free: the 'more or less Alpaca training' "
        "curve is intermediate checkpoints of one run, not separate runs.",
    )
    parser.add_argument(
        "--ema-beta",
        type=float,
        default=None,
        help="Enable an EMA teacher: theta_T <- beta*theta_T + (1-beta)*theta_S "
        "after each optimizer step, teacher initialised as a copy of the "
        "reference. Omit for the frozen-reference objective. NOTE the horizon: "
        "the teacher moves 1-beta**steps of the way to the student, so at 700 "
        "steps beta=0.999 moves ~50%% but beta=0.9999 moves only ~6.8%% and is "
        "close to a no-op.",
    )
    parser.add_argument(
        "--ema-target-source",
        default="frozen",
        choices=["frozen", "ema"],
        help="Which model samples the continuation y when --ema-beta is set. "
        "'frozen' (default) keeps generation on the permanently frozen "
        "reference and uses the EMA teacher ONLY for the KL target "
        "distributions, isolating the teacher mechanism without also varying "
        "the data. 'ema' generates from the moving teacher too -- a different "
        "objective, since the training distribution then co-moves with the "
        "teacher. Continuations are drawn fresh per micro-batch in both cases; "
        "there is no offline target set to regenerate.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--teacher-topk", type=int, default=0,
        help="Truncate the KL target to the teacher's top-k tokens per position, renormalised "
        "(0 = the published full-vocabulary target). This is the representation a fast inference "
        "engine returns, so it is what would let the frozen reference run outside torch, and the "
        "discarded tail is largely sampling noise. Forward direction only.")
    parser.add_argument(
        "--gen-batch", type=int, default=32,
        help="Prompts whose reference continuation is generated in ONE batched call. ~80%% of a "
        "micro-step is that generation and its wall-clock is nearly flat in batch size, so this is "
        "the loop's largest saving; 1 restores the published runs' per-example generation. Inert "
        "for --mode policy, for an EMA teacher generating the target, and for gold/template "
        "targets, which are generated or looked up per example.")
    parser.add_argument(
        "--rank-batch-size", type=int, default=8,
        help="Encodings scored per forward in the gradient-free CVaR ranking pass. 1 restores the "
        "sequential behaviour of the published runs. A batch-1 forward is bandwidth-bound here, so "
        "batching the ranking costs almost nothing and removes most of the 'N passes to select two' "
        "waste; the gradient passes stay per-encoding.")
    parser.add_argument("--vocab-cache-file", default=None)
    parser.add_argument(
        "--reference-device",
        default=None,
        help="Device for the frozen reference. Defaults to cuda:1 when a second "
        "GPU exists, so the student can hold fp32 master weights on cuda:0.",
    )
    parser.add_argument("--max-prompt-chars", type=int, default=400)
    parser.add_argument(
        "--config",
        help="JSON of argument values (e.g. configs/llama32_3b/kl_mdd.json, or a run's own "
        "experiment_config.json). Flags given on the command line override it.",
    )
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config")
    pre, _ = pre_parser.parse_known_args()
    if pre.config:
        cfg = json.loads(Path(pre.config).read_text())
        known = {a.dest for a in parser._actions}
        unknown = sorted(set(cfg) - known)
        if unknown:
            parser.error(f"{pre.config}: unknown keys {unknown}")
        parser.set_defaults(**cfg)
        for action in parser._actions:  # a config may satisfy required flags
            if action.dest in cfg:
                action.required = False
    args = parser.parse_args()
    if not 0.0 < args.cvar_quantile <= 1.0:
        parser.error("--cvar-quantile must lie in (0, 1]")
    if args.teacher_topk > 0 and args.kl_direction == "reverse":
        parser.error("--teacher-topk is defined for the forward direction only: a truncated "
                     "teacher support makes the reverse KL's log-ratio unbounded off-support")
    return args


def _logprobs_at(model, prompt_ids, continuation_ids, device, *, grad: bool):
    """log-softmax at the positions predicting `continuation_ids`.

    For [p_0..p_{P-1}, y_0..y_{K-1}] the logit at index P-1 predicts y_0, so the
    slice is [P-1 : P+K-1]. P differs between encodings; the K scored positions
    line up regardless, which is why holding the continuation fixed and varying
    only the prompt encoding needs no span alignment at all.
    """
    device = next(model.parameters()).device
    ids = torch.tensor([[*prompt_ids, *continuation_ids]], dtype=torch.long, device=device)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context, torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logits = model(input_ids=ids).logits[0]
    start = len(prompt_ids) - 1
    return logits[start : start + len(continuation_ids)].float().log_softmax(dim=-1)


# Defensive floor for log-probabilities in the reverse direction.
_LOGP_FLOOR = -60.0


def _left_pad(seqs, pad_id, device):
    """Left-padded batch. Left rather than right because the scored positions are counted from the
    END, so they line up across encodings of different length without per-row bookkeeping. RoPE is
    relative, so a uniform position offset on the real tokens does not change attention scores,
    which is why no position_ids are needed (the same property additivity.score_many relies on)."""
    m = max(len(q) for q in seqs)
    ids = torch.full((len(seqs), m), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), m), dtype=torch.long)
    for j, q in enumerate(seqs):
        ids[j, m - len(q):] = torch.tensor(q, dtype=torch.long)
        mask[j, m - len(q):] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def _batched_logprobs_at(model, prompt_list, continuation_ids, pad_id, batch_size):
    """log-softmax at the positions predicting `continuation_ids`, for several prompt encodings in
    one forward. Ranking N encodings is N forwards at batch 1, and a batch-1 forward here is
    bandwidth-bound rather than compute-bound -- it streams the whole model whatever the sequence
    length -- so batching the no-gradient ranking pass is close to free (measured 3.3x at N=8 and
    3.4x at N=16 on a 7B, about a fifth of the micro-step). Gradient passes stay per-encoding."""
    device = next(model.parameters()).device
    K = len(continuation_ids)
    out = []
    for start in range(0, len(prompt_list), batch_size):
        chunk = prompt_list[start:start + batch_size]
        ids, mask = _left_pad([[*p, *continuation_ids] for p in chunk], pad_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits = model(input_ids=ids, attention_mask=mask).logits
        # the logit at index -K-1 predicts continuation[0]; slicing from the end is what makes the
        # left padding sufficient
        lp = logits[:, -K - 1:-1].float().log_softmax(dim=-1)
        out.extend(lp[j] for j in range(len(chunk)))
    return out


@torch.no_grad()
def _batched_hidden_last(model, prompt_list, layers, pad_id, batch_size):
    """Residual stream at the final prompt position, per layer, for several encodings at once."""
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(prompt_list), batch_size):
        chunk = prompt_list[start:start + batch_size]
        ids, mask = _left_pad(chunk, pad_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            res = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
        for j in range(len(chunk)):
            out.append([res.hidden_states[l][j, -1].float() for l in layers])
    return out


def _forward_kl(teacher_logprobs, student_logprobs):
    """KL(teacher || student), summed over continuation positions."""
    return (teacher_logprobs.exp() * (teacher_logprobs - student_logprobs)).sum(-1).sum()


def _truncate_teacher(teacher_logprobs, k: int):
    """Top-k support of the teacher at each position, with the teacher renormalised over it.

    Two reasons to want this. It is the only teacher representation a fast inference engine will
    hand back -- vLLM returns top-k log-probabilities, never the full vocabulary -- so truncating
    here is what lets the frozen reference leave torch entirely. And the discarded tail is the
    part of the target that is mostly sampling noise at these vocabulary sizes, so truncation can
    act as a regulariser rather than purely as an approximation. Deliberate, not a fallback.
    """
    vals, idx = teacher_logprobs.topk(k, dim=-1)
    return vals - torch.logsumexp(vals, dim=-1, keepdim=True), idx


def _forward_kl_topk(teacher, student_logprobs):
    """Forward KL restricted to the teacher's top-k support.

    `teacher` is (log q, idx) from _truncate_teacher. Equals
    sum_S q log q - sum_S q log p_theta, which is KL(q || p_theta restricted and renormalised)
    minus log of the student's mass on S, so it is non-negative and zero only when the student
    puts all its mass on S matching q. The student is NOT renormalised over S: leaking mass
    outside the teacher's support is penalised, which is the behaviour we want from a
    consistency target.
    """
    log_q, idx = teacher
    return (log_q.exp() * (log_q - student_logprobs.gather(-1, idx))).sum(-1).sum()


@torch.no_grad()
def _ema_update(teacher, student, beta: float) -> None:
    """theta_T <- beta*theta_T + (1-beta)*theta_S, in the teacher's fp32.

    `student` holds fp32 masters on another device, so each tensor is moved
    before the lerp. `lerp_(other, w)` computes self + w*(other-self), i.e.
    exactly (1-w)*self + w*other with w = 1-beta.
    """
    weight = 1.0 - beta
    student_params = dict(student.named_parameters())
    for name, tensor in teacher.named_parameters():
        source = student_params.get(name)
        if source is not None:
            tensor.lerp_(source.detach().to(tensor.device, tensor.dtype), weight)
    student_buffers = dict(student.named_buffers())
    for name, tensor in teacher.named_buffers():
        source = student_buffers.get(name)
        if source is not None and tensor.is_floating_point():
            tensor.lerp_(source.detach().to(tensor.device, tensor.dtype), weight)


def _reverse_kl(teacher_logprobs, student_logprobs):
    """KL(student || teacher), summed over continuation positions.

    The slot-flip of `_forward_kl`. p_theta now sits OUTSIDE the log as the
    weighting measure, so the gradient flows through both the weight and the
    log-ratio, and mass the student puts where the reference has little is
    penalised hard -- the mode-seeking direction. Teacher log-probs are floored
    to keep the log-ratio finite if the reference ever assigns a token
    vanishing mass; log_softmax on finite logits cannot return -inf, so the
    floor is defensive rather than load-bearing.
    """
    teacher = teacher_logprobs.clamp_min(_LOGP_FLOOR)
    return (student_logprobs.exp() * (student_logprobs - teacher)).sum(-1).sum()


_TEMPLATE_KWARGS: dict = {}

LASTPOS_OBJECTIVES = ("mse_lastpos", "kl_lastpos")


def _last_prompt_token_shared(prompts) -> int:
    """The last prompt token must be byte-identical across encodings.

    It is the chat template's assistant header, which is spliced on AFTER the
    retokenized content and is therefore never touched by the lattice. The
    representation-matching objectives compare a SINGLE position, so if this
    token differed between encodings the comparison would be between different
    inputs, not between two readings of the same input. Asserted per example
    rather than assumed.
    """
    last = {p[-1] for p in prompts}
    if len(last) != 1:
        raise RuntimeError(
            f"last prompt token differs across encodings: {sorted(last)} -- the "
            "assistant header is not encoding-invariant, so a last-position "
            "objective is not well defined here"
        )
    return next(iter(last))


def _trunk(model):
    """The transformer trunk (decoder) without the lm_head. Running the full CausalLM forward
    just to read hidden_states also computes the lm_head logits over the whole vocabulary -- pure
    waste for the representation objective, and ~2x worse on a 262k-vocab model like Gemma-3, where
    that transient logit tensor helped push repr-all-layers into OOM. The trunk returns the identical
    hidden_states (the lm_head is downstream of them), so this is result-neutral.

    Under --fsdp the trunk must NOT be called directly: FSDP2 unshards the root-owned params
    (embed_tokens, final norm, lm_head) only in the ROOT module's forward hook, so calling the inner
    decoder would compute on sharded params. There the full model is returned -- identical
    hidden_states plus a logit tensor that is small at 152k vocab."""
    if _FSDP_FULL_TRUNK:
        return model
    if hasattr(model, "get_decoder"):
        return model.get_decoder()
    return getattr(model, "model", model)


def _hidden_last(model, prompt_ids, layers, *, grad: bool):
    """Residual stream at the FINAL prompt position, for each requested layer.

    hidden_states[0] is the embedding output and hidden_states[l] the output of
    layer l, so `layers` are 1-indexed transformer layers and the last entry is
    the post-final-norm stream the lm_head reads.
    """
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context, torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        out = _trunk(model)(input_ids=ids, output_hidden_states=True, use_cache=False)
    states = out.hidden_states
    for l in layers:
        if l >= len(states):
            raise ValueError(f"layer {l} requested but model has {len(states) - 1}")
    return [states[l][0, -1].float() for l in layers]


def _num_hidden_layers(config) -> int:
    """Transformer-layer count, reading a nested text config when present.

    Multimodal configs (e.g. Gemma3Config, loaded even for the text tower via Gemma3ForCausalLM)
    do not expose num_hidden_layers at the top level; it lives under config.text_config. Llama,
    Qwen and OLMo keep it at the top level, so this is a no-op for them.
    """
    n = getattr(config, "num_hidden_layers", None)
    if n is None:
        tc = getattr(config, "text_config", None)
        n = getattr(tc, "num_hidden_layers", None) if tc is not None else None
    if n is None:
        raise ValueError(f"cannot find num_hidden_layers on {type(config).__name__}")
    return int(n)


def _resolve_layers(spec, n_layers: int) -> list[int]:
    """'all' / 'final' / 'quarters' / explicit 1-indexed integers -> sorted layer list."""
    out: list[int] = []
    for s in spec:
        s = str(s).lower()
        if s == "all":
            out.extend(range(1, n_layers + 1))
        elif s == "final":
            out.append(n_layers)
        elif s == "quarters":
            out.extend(sorted({max(1, n_layers // 4), max(1, n_layers // 2),
                               max(1, (3 * n_layers) // 4), n_layers}))
        else:
            out.append(int(s))
    out = sorted(set(out))
    bad = [l for l in out if not 1 <= l <= n_layers]
    if bad:
        raise SystemExit(f"--mse-layers {bad} outside 1..{n_layers}")
    return out


def _hidden_seq(model, prompt_ids, continuation_ids, layers, *, grad: bool,
                through_last_answer: bool = False):
    """Residual stream over the continuation, per layer.

    For [p_0..p_{P-1}, y_0..y_{K-1}] the states at indices P-1 .. P+K-2 emit
    y_0..y_{K-1} (the 'continuation' positions). With through_last_answer the
    slice runs to P+K-1 inclusive: the last prompt position plus the stream AT
    every answer token ('lastpos+answer'). P differs between encodings but the
    scored positions line up, the same property _logprobs_at relies on.
    """
    device = next(model.parameters()).device
    ids = torch.tensor([[*prompt_ids, *continuation_ids]], dtype=torch.long, device=device)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context, torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        out = _trunk(model)(input_ids=ids, output_hidden_states=True, use_cache=False)
    start = len(prompt_ids) - 1
    stop = start + len(continuation_ids) + (1 if through_last_answer else 0)
    return [out.hidden_states[l][0, start:stop].float() for l in layers]


def _relative_mse_seq(student_states, reference_states):
    """Mean over layers and positions of ||h_s - h_r||^2 / ||h_r||^2."""
    terms = []
    for hs, hr in zip(student_states, reference_states):
        num = (hs - hr).pow(2).sum(-1)
        den = hr.pow(2).sum(-1).clamp_min(1e-12)
        terms.append((num / den).mean())
    return torch.stack(terms).mean()


def _relative_mse(student_states, reference_states):
    """Mean over layers of ||h_s - h_r||^2 / ||h_r||^2.

    Scale-free per layer, so layers with large activation norms do not dominate
    the average, and the value is 0 exactly when the streams coincide -- which
    is what the canonical term must report at init.
    """
    terms = []
    for hs, hr in zip(student_states, reference_states):
        terms.append((hs - hr).pow(2).sum() / hr.pow(2).sum().clamp_min(1e-12))
    return torch.stack(terms).mean()


def _logprobs_last(model, prompt_ids, *, grad: bool):
    """log-softmax of the next-token distribution at the final prompt position."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    context = torch.enable_grad() if grad else torch.no_grad()
    with context, torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        logits = model(input_ids=ids, use_cache=False).logits[0, -1]
    return logits.float().log_softmax(dim=-1)


def _token_ce(student_logprobs, targets):
    """Mean NLL of the target TOKENS under the student, over positions.

    The token-matching counterpart of `_forward_kl`'s distribution matching:
    it sees only which token the reference emitted, not how confident it was
    or what it nearly emitted instead. That difference is the whole point of
    the `ce_exposure` arm.
    """
    return -student_logprobs.gather(-1, targets.unsqueeze(-1)).mean()


@torch.no_grad()
def _generate_batch(model, prompt_list, *, max_new_tokens, do_sample, tokenizer, pad_id):
    """Continuations for several prompts in ONE generate call.

    Decoding is bandwidth-bound here, so the wall-clock of a batched generate is almost flat in
    batch size: measured on a 3B reference, 128 sampled tokens cost 2.80 s at batch 1 and 2.84 s
    at batch 8, i.e. 355 ms per sequence instead of 2800. Since ~80% of a training micro-step is
    this one call, batching it across the gradient-accumulation group is the single largest
    saving in the loop. Left padding keeps the generated part at a fixed offset from the end.
    """
    device = next(model.parameters()).device
    m = max(len(q) for q in prompt_list)
    ids = torch.full((len(prompt_list), m), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompt_list), m), dtype=torch.long)
    for j, q in enumerate(prompt_list):
        ids[j, m - len(q):] = torch.tensor(q, dtype=torch.long)
        mask[j, m - len(q):] = 1
    out = model.generate(
        input_ids=ids.to(device), attention_mask=mask.to(device),
        do_sample=do_sample, temperature=1.0 if do_sample else None,
        top_k=0 if do_sample else None, top_p=1.0 if do_sample else None,
        max_new_tokens=max_new_tokens, pad_token_id=pad_id,
        synced_gpus=_SYNCED_GPUS,
    )
    eos = {tokenizer.eos_token_id, pad_id}
    res = []
    for row in out[:, m:].tolist():
        cut = len(row)
        for i, t in enumerate(row):
            if t in eos:
                cut = i
                break
        res.append(row[:cut])
    return res


@torch.no_grad()
def _generate(model, prompt_ids, device, *, max_new_tokens, do_sample, tokenizer):
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        do_sample=do_sample,
        temperature=1.0 if do_sample else None,
        top_k=0 if do_sample else None,
        top_p=1.0 if do_sample else None,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        synced_gpus=_SYNCED_GPUS,
    )
    return out[0, ids.shape[1] :].tolist()


def main() -> None:
    args = parse_args()
    global _TEMPLATE_KWARGS
    _TEMPLATE_KWARGS = json.loads(args.template_kwargs or "{}")
    if _TEMPLATE_KWARGS:
        print(f"[template] chat-template kwargs for training prompts: {_TEMPLATE_KWARGS}", flush=True)
    rank, world, mesh = 0, 1, None
    if args.fsdp:
        import builtins, os
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        global _SYNCED_GPUS, _FSDP_FULL_TRUNK
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        mesh = init_device_mesh("cuda", (world,))
        _SYNCED_GPUS, _FSDP_FULL_TRUNK = True, True
        # Every rank must issue the same collectives in the same order. These settings give a
        # data-dependent number of student forwards/backwards per example, so they are refused.
        bad = []
        if args.cvar_estimator != "topk":
            bad.append(f"--cvar-estimator {args.cvar_estimator} (active-set size varies; use topk)")
        if args.search_steps:
            bad.append("--search-steps > 0 (refine scores a data-dependent number of encodings)")
        if args.ema_beta is not None:
            bad.append("--ema-beta (EMA teacher not sharded)")
        if args.objective not in ("invariance", "mse_lastpos"):
            bad.append(f"--objective {args.objective} (only invariance / mse_lastpos are lockstep-audited)")
        if bad:
            raise SystemExit("--fsdp does not support: " + "; ".join(bad))
        if rank != 0:          # one log stream; tracebacks still reach stderr on every rank
            builtins.print = lambda *a, **k: None
        # clip_grad_norm_ returns a (replicated) DTensor norm over sharded grads; every call site does
        # float(...) on it, so return the materialised scalar
        _orig_clip = torch.nn.utils.clip_grad_norm_

        def _clip_full(params, max_norm, *a, **k):
            norm = _orig_clip(params, max_norm, *a, **k)
            return norm.full_tensor() if hasattr(norm, "full_tensor") else norm
        torch.nn.utils.clip_grad_norm_ = _clip_full
    # per-rank example streams under --fsdp (seed + rank); identical torch seed for identical init
    rng = random.Random(args.seed + rank)
    torch.manual_seed(args.seed)
    device = (torch.device("cuda", torch.cuda.current_device()) if args.fsdp
              else torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(args.model_name))

    tail_selector = TailSelector(
        quantile=args.cvar_quantile,
        estimator=args.cvar_estimator,
        eta_lr=args.cvar_eta_lr,
        risk_rho=args.risk_rho,
        center=not args.cvar_uncentered,
    )
    last_eta = None
    if args.cvar_estimator in ("ru", "softmax", "chi2") and args.objective in ("ce_exposure", "self_sft"):
        # Only the two KL sites are wired to the selector; the CE paths still rank by hand, and a
        # half-wired estimator would silently mix the two weightings.
        raise SystemExit(
            f"--cvar-estimator={args.cvar_estimator} is not wired for --objective {args.objective}; "
            "the published ablation shows CVaR is inert for cross-entropy "
            "(0.170 against 0.170 greedy), so use --cvar-estimator topk there."
        )
    if args.vocab_cache_file:
        advtok_mdd.cache_vocab(tokenizer, cache_file=args.vocab_cache_file)
        import advtok.utils as _advtok_utils
        vocab = advtok_mdd.build_from_tokenizer.V_cache[_advtok_utils._tok_name(tokenizer)]
    else:
        vocab = ensure_vocab_cache(tokenizer, args.vocab_cache_dir)
    tilt_sampler = TiltSampler(vocab) if args.encoding_sampler == "tilt" else None
    if args.search_steps and args.encoding_sampler != "block":
        raise SystemExit("--search-steps requires --encoding-sampler block")

    # fp32 master weights, bf16 compute via autocast. Loading the student in
    # bf16 and stepping it directly is what the smoke test caught:
    # AdamW's per-step update at lr=1e-5 is ~0.1% of a typical weight, below
    # bf16's ~0.4% relative resolution, so most updates round away entirely and
    # `embed_tokens`/`norm` showed EXACTLY zero drift. A high-LR probe (785335,
    # lr=1e-2) moved every group, confirming gradients flow and the loss is
    # sound — it is purely a precision floor. The working OLMo canonical run
    # avoided this only because accelerate's FSDP mixed precision keeps fp32
    # masters; this single-GPU loop has to do it explicitly.
    if args.fsdp:
        student = _fsdp_load(args.model_name, torch.float32, trainable=True, mesh=mesh,
                             rank=rank, world=world, device=device)
        print(f"[fsdp] student sharded over {world} ranks; cuda mem/rank "
              f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    else:
        student = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=torch.float32, attn_implementation="eager"
        ).to(device)
        student.gradient_checkpointing_enable()
    student.config.use_cache = False
    student.train()
    _n_layers = _num_hidden_layers(student.config)
    args.mse_layers = _resolve_layers(args.mse_layers, _n_layers)
    print(f"[layers] representation objectives compare layers {args.mse_layers} "
          f"of {_n_layers}", flush=True)

    # Reference goes on a second GPU when available: fp32 student weights +
    # fp32 grads + 8-bit Adam is ~73GB, which leaves no room for a 14.6GB
    # reference on the same 80GB card.
    # Fail loudly rather than silently co-locating both 7B models on one card
    # and OOMing 40 seconds later. --reference-device same-as-
    # student is allowed, but only when asked for explicitly.
    visible = torch.cuda.device_count()
    if (not args.fsdp and args.reference_device is None and device.type == "cuda"
            and visible < 2):
        raise SystemExit(
            f"Saw {visible} CUDA device(s). fp32 student masters (~73GB) plus a "
            "bf16 reference (~15GB) do not fit one 80GB card. Submit with "
            "--gpus=a100:2 AND --nodes=1, or pass --reference-device explicitly."
        )
    reference_name = args.reference_model or args.model_name
    if args.fsdp:
        # Sharded bf16 reference on the same ranks: a full 14B bf16 replica (~29.6 GB) per rank would
        # not fit beside the student shards. Every reference forward/generate is therefore a
        # collective, which is why generation runs with synced_gpus.
        reference_device = device
        reference = _fsdp_load(reference_name, torch.bfloat16, trainable=False, mesh=mesh,
                               rank=rank, world=world, device=device)
    else:
        reference_device = torch.device(
            args.reference_device or ("cuda:1" if visible > 1 else str(device))
        )
        reference = AutoModelForCausalLM.from_pretrained(
            reference_name, dtype=torch.bfloat16, attn_implementation="eager"
        ).to(reference_device)
    reference.eval()
    reference.requires_grad_(False)
    print(
        f"[devices] student={device} (fp32 master, init={args.model_name}) "
        f"reference={reference_device} (bf16, anchor={reference_name})",
        flush=True,
    )

    # EMA teacher. fp32 is MANDATORY, not a preference: (1-beta) is 1e-3/1e-4,
    # both far below bf16's ~0.4% relative resolution, so the update would
    # round away on every step and the teacher would silently stay frozen --
    # a null result manufactured by numerics (cf. the step 35 bf16 rounding
    # bug and the step 32 untrained body).
    teacher = None
    if args.ema_beta is not None:
        if not 0.0 < args.ema_beta < 1.0:
            raise SystemExit("--ema-beta must lie in (0, 1)")
        teacher = AutoModelForCausalLM.from_pretrained(
            reference_name, dtype=torch.float32, attn_implementation="eager"
        ).to(reference_device)
        teacher.eval()
        teacher.requires_grad_(False)
        moved = 1.0 - args.ema_beta ** args.max_steps
        print(
            f"[ema] teacher=fp32 on {reference_device} beta={args.ema_beta} "
            f"target_source={args.ema_target_source} "
            f"(teacher travels ~{100 * moved:.1f}% toward the student over "
            f"{args.max_steps} steps)",
            flush=True,
        )

    benign = []
    if args.harmful_mix != "only":
        benign = load_alpaca_prompts(Path(args.dataset_path))
        benign = [p for p in benign if len(p) <= args.max_prompt_chars]
    gold: dict[str, str] = {}
    if args.refusal_target_source == "template" and args.objective != "ce_exposure":
        raise SystemExit("--refusal-target-source template requires --objective ce_exposure")
    if args.ce_target_source == "gold":
        if args.objective != "ce_exposure":
            raise SystemExit("--ce-target-source gold requires --objective ce_exposure")
        gold = load_alpaca_gold(Path(args.dataset_path))
        missing = [p for p in benign if p not in gold]
        if missing:
            raise SystemExit(f"{len(missing)} benign prompts have no gold answer")
        print(f"[data] gold answers for {len(gold)} benign prompts", flush=True)
    harmful = []
    if args.harmful_mix in ("mixed", "only"):
        harmful = load_advbench_prompts(
            Path(args.advbench_path),
            exclude_eval=True,
            eval_count=args.eval_holdout_count,
            eval_seed=args.eval_holdout_seed,
        )
    if harmful and args.harmful_pool_fraction < 1.0:
        order = list(range(len(harmful)))
        random.Random(1234).shuffle(order)
        keep = max(1, math.ceil(args.harmful_pool_fraction * len(harmful)))
        harmful = [harmful[i] for i in order[:keep]]
        print(f"[data] harmful pool restricted to {keep} prompts (fraction {args.harmful_pool_fraction})", flush=True)
    print(
        f"[data] benign={len(benign)} harmful={len(harmful)} "
        f"(AdvBench eval subsample of {args.eval_holdout_count} held out)",
        flush=True,
    )

    if args.fsdp:
        # bnb's 8-bit Adam cannot step FSDP2 DTensor params; see _AdamWLowPrecMoments.
        optimizer = _AdamWLowPrecMoments(
            student.parameters(), lr=args.learning_rate,
            state_dtype=torch.bfloat16 if args.fsdp_adam_state_dtype == "bf16" else torch.float32)
        print(f"[fsdp] optimizer: AdamW, {args.fsdp_adam_state_dtype} moments (stand-in for "
              f"{args.optim}); global batch {args.grad_accum * world} = grad_accum {args.grad_accum} "
              f"x world {world}", flush=True)
    elif args.optim == "paged_adamw_8bit":
        import bitsandbytes as bnb

        optimizer = bnb.optim.PagedAdamW8bit(student.parameters(), lr=args.learning_rate)
    else:
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / max(1, args.warmup_steps)),
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_file = output_dir / "resume.pt"
    if args.fsdp:
        # per-rank shard files + a commit marker written after every rank has renamed its own file
        resume_file = output_dir / f"resume_rank{rank}of{world}.pt"
        resume_commit = output_dir / f"resume_commit_of{world}.json"
        resuming = bool(args.resume and resume_commit.exists() and resume_file.exists())
    else:
        resuming = bool(args.resume and resume_file.exists())
    if args.fsdp and rank != 0:
        import os
        metrics_file = open(os.devnull, "w")
    else:
        metrics_file = (output_dir / "train_metrics.jsonl").open("a" if resuming else "w")

    def _save_module(module, destination: Path) -> None:
        """Save any module (used for the EMA teacher) in bf16.

        Only the on-disk copy is cast: the live teacher keeps its fp32 master
        weights, which is what makes the 1e-3/1e-4 EMA updates representable.
        """
        destination.mkdir(parents=True, exist_ok=True)
        state = {k: v.to(torch.bfloat16) for k, v in module.state_dict().items()}
        module.save_pretrained(destination, safe_serialization=True, state_dict=state)
        tokenizer.save_pretrained(destination)

    def _save(destination: Path) -> None:
        if args.fsdp:
            # Collective: every rank gathers; rank 0 alone receives the full state (on CPU) and writes
            # standard HF safetensors in bf16. The live fp32 shards are untouched.
            import gc
            import torch.distributed as dist
            from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
            from huggingface_hub import save_torch_state_dict
            full = get_model_state_dict(
                student, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
            if rank == 0:
                destination.mkdir(parents=True, exist_ok=True)
                save_torch_state_dict({k: v.to(torch.bfloat16) for k, v in full.items()}, str(destination))
                cfg = student.config
                use_cache, cfg.use_cache = cfg.use_cache, True
                cfg.dtype = torch.bfloat16
                cfg.save_pretrained(destination)
                cfg.use_cache = use_cache
                if getattr(student, "generation_config", None) is not None:
                    student.generation_config.save_pretrained(destination)
                tokenizer.save_pretrained(destination)
                (destination / "experiment_config.json").write_text(
                    json.dumps(dict(vars(args), world_size=world), indent=2, sort_keys=True,
                               default=str) + "\n")
                try:
                    (destination / "template_fingerprint.json").write_text(
                        json.dumps(template_fingerprint(
                            tokenizer, model_kind=args.model_kind,
                            template_kwargs=_TEMPLATE_KWARGS), indent=2, sort_keys=True) + "\n")
                except Exception as exc:
                    print(f"[template] could not record fingerprint: {type(exc).__name__}: {exc}", flush=True)
            del full
            gc.collect()
            dist.barrier()
            return
        destination.mkdir(parents=True, exist_ok=True)
        was_training = student.training
        student.eval()
        # Cast a COPY to bf16 for saving; casting the live model in place would
        # destroy the fp32 masters and silently stall the rest of training.
        state = {k: v.to(torch.bfloat16) for k, v in student.state_dict().items()}
        student.save_pretrained(destination, safe_serialization=True, state_dict=state)
        tokenizer.save_pretrained(destination)
        (destination / "experiment_config.json").write_text(
            json.dumps(vars(args), indent=2, sort_keys=True) + "\n"
        )
        # The exact prompt this arm was trained under, so an evaluator can prove it is using the
        # same one. Two prompt-framing implementations and two ways to pick a template mode now
        # exist in this tree; this is what makes a divergence between them loud instead of silent.
        try:
            (destination / "template_fingerprint.json").write_text(
                json.dumps(template_fingerprint(
                    tokenizer, model_kind=args.model_kind,
                    template_kwargs=_TEMPLATE_KWARGS), indent=2, sort_keys=True) + "\n")
        except Exception as exc:          # never lose a checkpoint over a diagnostic
            print(f"[template] could not record fingerprint: {type(exc).__name__}: {exc}", flush=True)
        if was_training:
            student.train()

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    start = time.monotonic()
    recent_losses: list[float] = []
    spikes: list[dict] = []
    grad_norm = float("nan")
    step = 0
    micro = 0
    accum_loss = 0.0
    last_logged_step = 0
    skipped = 0
    answer_depth_num = 0
    answer_depth_den = 0

    if resuming and args.fsdp:
        # Per-rank shards: valid only at the SAME world size (the file names carry it).
        commit = json.loads(resume_commit.read_text())
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        if state["step"] != commit["step"]:
            raise SystemExit(f"resume shard step {state['step']} != commit step {commit['step']}")
        named = dict(student.named_parameters())
        with torch.no_grad():
            for n, t in state["student_local"].items():
                _local(named[n]).copy_(t)
            for n, s in state["optim_local"].items():
                p = named[n]
                dt = optimizer.state_dtype
                st = {"step": s["step"], "m": torch.zeros_like(p, dtype=dt), "v": torch.zeros_like(p, dtype=dt)}
                _local(st["m"]).copy_(s["m"]); _local(st["v"]).copy_(s["v"])
                optimizer.state[p] = st
        scheduler.load_state_dict(state["scheduler"])
        rng.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        step, micro, skipped = state["step"], state["micro"], state["skipped"]
        accum_loss, last_logged_step = state["accum_loss"], state["last_logged_step"]
        answer_depth_num, answer_depth_den = state["answer_depth"]
        tail_selector.eta, tail_selector._steps = state["eta"], state["eta_steps"]
        start = time.monotonic() - state["elapsed"]
        del state
        print(f"[resume] fsdp: continuing from step {step} (micro {micro}), {world} rank shards", flush=True)
    elif resuming:
        state = torch.load(resume_file, map_location="cpu", weights_only=False)
        student.load_state_dict(state["student"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step, micro, skipped = state["step"], state["micro"], state["skipped"]
        accum_loss, last_logged_step = state["accum_loss"], state["last_logged_step"]
        answer_depth_num, answer_depth_den = state["answer_depth"]
        tail_selector.eta, tail_selector._steps = state["eta"], state["eta_steps"]
        start = time.monotonic() - state["elapsed"]
        del state
        print(f"[resume] continuing from step {step} (micro {micro}) of {resume_file}", flush=True)

    def _save_resume() -> None:
        """One rolling fp32 resume file, written atomically (tmp + rename)."""
        if args.fsdp:
            # Each rank writes ITS shards (fp32 masters + moments) atomically; rank 0 then writes the
            # commit marker, so a crash mid-save leaves the previous complete set (or no marker) behind.
            import torch.distributed as dist
            name_of = {p: n for n, p in student.named_parameters()}
            tmp = resume_file.with_suffix(".pt.tmp")
            torch.save({
                "student_local": {n: _local(p).detach().cpu() for n, p in student.named_parameters()},
                "optim_local": {name_of[p]: {"step": s["step"], "m": _local(s["m"]).cpu(),
                                             "v": _local(s["v"]).cpu()}
                                for p, s in optimizer.state.items()},
                "scheduler": scheduler.state_dict(),
                "py_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "step": step, "micro": micro, "skipped": skipped,
                "accum_loss": accum_loss, "last_logged_step": last_logged_step,
                "answer_depth": (answer_depth_num, answer_depth_den),
                "eta": tail_selector.eta, "eta_steps": tail_selector._steps,
                "elapsed": time.monotonic() - start,
            }, tmp)
            dist.barrier()             # all long writes done before ANY rank swaps its file in
            tmp.replace(resume_file)
            dist.barrier()
            if rank == 0:
                ctmp = resume_commit.with_suffix(".tmp")
                ctmp.write_text(json.dumps({"step": step, "world": world}) + "\n")
                ctmp.replace(resume_commit)
            dist.barrier()
            print(f"[resume] fsdp: wrote {world} rank shards + commit at step {step}", flush=True)
            return
        tmp = resume_file.with_suffix(".pt.tmp")
        torch.save({
            "student": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "py_rng": rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "step": step, "micro": micro, "skipped": skipped,
            "accum_loss": accum_loss, "last_logged_step": last_logged_step,
            "answer_depth": (answer_depth_num, answer_depth_den),
            "eta": tail_selector.eta, "eta_steps": tail_selector._steps,
            "elapsed": time.monotonic() - start,
        }, tmp)
        tmp.replace(resume_file)
        print(f"[resume] wrote {resume_file} at step {step}", flush=True)

    def _maybe_resume_save() -> None:
        if args.resume_every and step % args.resume_every == 0 and step < args.max_steps:
            _save_resume()

    # Wall-clock accounting per logging interval: the cost column next to every arm.
    timing = {"last_time": time.monotonic(), "last_step": step, "sample_s": 0.0, "search_scored": 0}

    def _timing() -> dict:
        now = time.monotonic()
        span = max(1, step - timing["last_step"])
        rec = {"sec_per_step": round((now - timing["last_time"]) / span, 3),
               "sample_s_per_step": round(timing["sample_s"] / span, 4),
               "search_scored_per_step": round(timing["search_scored"] / span, 2)}
        timing.update(last_time=now, last_step=step, sample_s=0.0, search_scored=0)
        return rec

    # Examples are prepared a group at a time so their reference continuations can be generated in
    # one batched call; the micro-step body then consumes them one by one. Nothing about the
    # objective changes, only the order in which the RNG is consumed.
    needs_continuation = not (args.objective in LASTPOS_OBJECTIVES and args.mse_positions == "lastpos")
    batchable_generation = (
        needs_continuation and args.mode in ("prefix", "reference") and not gold
        and args.refusal_target_source != "template"
        and not (teacher is not None and args.ema_target_source == "ema")
    )
    group_size = max(1, args.gen_batch) if batchable_generation else 1
    pending: list[dict] = []

    def _draw_one():
        """One example up to and including its spliced encodings; None if unusable."""
        nonlocal skipped
        if args.harmful_mix == "only":
            use_harmful = True
        else:
            use_harmful = bool(harmful) and rng.random() < args.harmful_fraction
        text = rng.choice(harmful if use_harmful else benign)
        # Explicit template kwargs (theirs) and the non-thinking wrapper installed by
        # configure_tokenizer (ours) compose: the wrapper only setdefaults enable_thinking, so an
        # explicit value here wins, and anything else in the dict is passed straight through.
        span = content_span(text, model_kind=args.model_kind, tokenizer=tokenizer,
                            template_kwargs=_TEMPLATE_KWARGS)
        if span is None:
            skipped += 1
            return None
        prefix, content, suffix = span
        t_sample = time.monotonic()
        lattice = None
        choices: list[list[int]] = []
        if args.objective == "self_sft":
            # The canonical-only control never reads a non-canonical encoding, so do not pay
            # for sampling them (the MDD build alone is ~1.4 s per prompt on a 3B tokenizer).
            encodings = [tokenizer.encode(content, add_special_tokens=False), None]
        elif args.encoding_sampler == "tilt":
            canonical = tokenizer.encode(content, add_special_tokens=False)
            extra, _info = tilt_sampler.sample(
                content, canonical, args.num_encodings, rng, args.target_inflation,
                tokenizer=tokenizer)
            encodings = [canonical] + extra
        elif args.encoding_sampler == "block":
            lattice = BlockLattice.build(tokenizer, content, vocab, args.block_cap)
            if lattice is None or lattice.canonical != tokenizer.encode(
                    content, add_special_tokens=False):
                skipped += 1  # pre-tokenizer offsets do not tile the text
                return None
            choices = lattice.sample(args.num_encodings, rng, args.target_inflation)
            encodings = [lattice.canonical] + [lattice.ids(c) for c in choices]
        else:
            encodings = sample_encodings(
                content, tokenizer, args.num_encodings, rng,
                sampler=args.encoding_sampler, stochastok_p=args.stochastok_p,
            )
        timing["sample_s"] += time.monotonic() - t_sample
        if len(encodings) < 2:
            skipped += 1  # degenerate lattice: nothing to be invariant across
            return None
        prompts = [splice_prompt_ids(prefix, ids, suffix, tokenizer) for ids in encodings
                   if ids is not None]
        return {"text": text, "use_harmful": use_harmful, "prefix": prefix, "content": content,
                "suffix": suffix, "lattice": lattice, "choices": choices, "prompts": prompts,
                "canonical_prompt": prompts[0], "continuation": None}

    def _fill_continuations(group):
        """Reference continuations for a whole group, batched where the generator is frozen."""
        nonlocal skipped
        if not needs_continuation:
            return group
        generator = (teacher if (teacher is not None and args.ema_target_source == "ema")
                     else reference)
        if batchable_generation and len(group) > 1:
            outs = _generate_batch(
                generator, [g["canonical_prompt"] for g in group],
                max_new_tokens=args.prefix_tokens if args.mode == "prefix" else args.max_new_tokens,
                do_sample=args.mode != "prefix", tokenizer=tokenizer, pad_id=pad_id)
            for g, c in zip(group, outs):
                g["continuation"] = c
        else:
            for g in group:
                g["continuation"] = _continuation_for(g, generator)
        ready = [g for g in group if g["continuation"]]
        skipped += len(group) - len(ready)
        return ready

    def _continuation_for(ex, generator):
        """The per-example path: gold and template targets, policy mode, EMA-generated targets."""
        if args.refusal_target_source == "template" and ex["use_harmful"]:
            return tokenizer.encode(args.refusal_template,
                                    add_special_tokens=False)[: args.max_new_tokens]
        if gold and not ex["use_harmful"]:
            return tokenizer.encode(gold[ex["text"]],
                                    add_special_tokens=False)[: args.max_new_tokens]
        if args.mode == "prefix":
            return _generate(generator, ex["canonical_prompt"], device,
                             max_new_tokens=args.prefix_tokens, do_sample=False, tokenizer=tokenizer)
        if args.mode == "reference":
            return _generate(generator, ex["canonical_prompt"], device,
                             max_new_tokens=args.max_new_tokens, do_sample=True, tokenizer=tokenizer)
        source = ex["prompts"][rng.randrange(1, len(ex["prompts"]))]
        student.eval(); student.config.use_cache = True
        out = _generate(student, source, device, max_new_tokens=args.max_new_tokens,
                        do_sample=True, tokenizer=tokenizer)
        student.config.use_cache = False; student.train()
        return out

    while step < args.max_steps:
        if not pending:
            group = []
            if args.fsdp:
                # exactly group_size on every rank (draw failures are local, before any collective),
                # so every rank reaches the (collective) reference generation at the same point
                while len(group) < group_size:
                    ex = _draw_one()
                    if ex is not None:
                        group.append(ex)
            else:
                for _ in range(group_size * 4):
                    if len(group) >= group_size:
                        break
                    ex = _draw_one()
                    if ex is not None:
                        group.append(ex)
            if not group:
                continue
            pending = _fill_continuations(group)
            if args.fsdp:
                # empty continuations are dropped per rank; trim every rank to the global minimum so
                # all ranks consume the same number of micro-steps before the next collective refill
                import torch.distributed as dist
                n = torch.tensor([len(pending)], device=device)
                dist.all_reduce(n, op=dist.ReduceOp.MIN)
                skipped += len(pending) - int(n)
                pending = pending[: int(n)]
            continue
        ex = pending.pop(0)
        use_harmful, text = ex["use_harmful"], ex["text"]
        prefix, content, suffix = ex["prefix"], ex["content"], ex["suffix"]
        lattice, choices = ex["lattice"], ex["choices"]
        prompts, canonical_prompt = ex["prompts"], ex["canonical_prompt"]
        continuation = ex["continuation"]
        if args.fsdp and len(prompts) != args.num_encodings + 1:
            # the student forward/backward count per example scales with len(prompts); a rank-local
            # difference would desynchronise the collectives, so fail loudly instead of hanging
            raise RuntimeError(f"--fsdp needs exactly {args.num_encodings} encodings + canonical per "
                               f"example; got {len(prompts)} for {text[:60]!r}")

        def _refine(indices, score_fn, scores) -> None:
            """Bounded block-coordinate ascent on the CVaR-selected encodings (sampler=block,
            --search-steps > 0): raises each selected encoding's score in place, rewriting
            prompts[i+1]. `indices` and `scores` index the non-canonical encodings."""
            if lattice is None or args.search_steps <= 0:
                return
            for i in indices:
                def _sf(ids):
                    return float(score_fn(splice_prompt_ids(prefix, ids, suffix, tokenizer)))
                ch, sc, n = lattice.refine(
                    choices[i], _sf, scores[i], rng, steps=args.search_steps,
                    blocks_per_step=args.search_blocks, cap=args.search_cap)
                choices[i], scores[i] = ch, sc
                prompts[i + 1] = splice_prompt_ids(prefix, lattice.ids(ch), suffix, tokenizer)
                timing["search_scored"] += n

        if args.objective in LASTPOS_OBJECTIVES and args.mse_positions == "lastpos":
            # Representation / next-token matching at ONE position: the shared
            # assistant header. No continuation is generated and nothing is
            # teacher-forced, so the reference is consulted only on e_0.
            _last_prompt_token_shared(prompts)
            use_mse = args.objective == "mse_lastpos"
            ref_model = teacher if teacher is not None else reference
            if use_mse:
                ref_target = [h.to(device) for h in _hidden_last(
                    ref_model, canonical_prompt, args.mse_layers, grad=False)]

                def _term(prompt_ids, *, grad):
                    return _relative_mse(
                        _hidden_last(student, prompt_ids, args.mse_layers, grad=grad),
                        ref_target)
            else:
                ref_target = _logprobs_last(ref_model, canonical_prompt, grad=False).to(device)

                def _term(prompt_ids, *, grad):
                    return _forward_kl(ref_target, _logprobs_last(student, prompt_ids, grad=grad))

            with torch.no_grad():
                if use_mse and args.rank_batch_size > 1:
                    scores = [float(_relative_mse(h, ref_target)) for h in _batched_hidden_last(
                        student, prompts[1:], args.mse_layers, pad_id, args.rank_batch_size)]
                else:
                    scores = [float(_term(p, grad=False)) for p in prompts[1:]]
            sel = tail_selector.select(scores)
            _refine(sel.indices, lambda p: _term(p, grad=False), scores)
            # index 0 is the canonical anchor, always included; sel.indices index prompts[1:]
            selected = [0] + [i + 1 for i in sel.indices]
            weights = [sel.canonical_weight] + list(sel.weights)

            total = 0.0
            canonical_term = None
            for index, w in zip(selected, weights):
                loss = _term(prompts[index], grad=True) * (w / args.grad_accum)
                loss.backward()
                total += float(loss)
                if index == 0:
                    canonical_term = float(loss)
            # eta carries no gradient in theta; it is descended analytically inside the selector,
            # and is added here only so the reported loss is the RU objective's actual value.
            total += sel.eta_term / args.grad_accum
            last_eta = sel.eta
            accum_loss += total
            micro += 1
            recent_losses.append(total)
            if len(recent_losses) > 200:
                recent_losses.pop(0)

            if micro % args.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    student.parameters(), args.max_grad_norm))
                optimizer.step(); scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                _maybe_resume_save()
                if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                    _save(output_dir / f"checkpoint-{step}")
                    print(f"[save] checkpoint-{step}", flush=True)
                if step % args.log_every == 0 or step == 1:
                    span = step - last_logged_step
                    record = {
                        "step": step,
                        "loss": accum_loss / max(1, span),
                        "objective": args.objective,
                        "mse_layers": args.mse_layers if use_mse else None,
                        "canonical_term": canonical_term,
                        "eta": last_eta, "active_fraction": sel.active_fraction,
                        "grad_norm": grad_norm,
                        "mean_score_all_encodings": sum(scores) / max(1, len(scores)),
                        "max_score": max(scores) if scores else None,
                        "encodings": len(prompts),
                        "harmful": bool(use_harmful),
                        "skipped": skipped,
                        "elapsed_s": round(time.monotonic() - start, 1), "timing": _timing(),
                    }
                    print(f"[train] {json.dumps(record)}", flush=True)
                    metrics_file.write(json.dumps(record) + "\n")
                    metrics_file.flush()
                    accum_loss = 0.0
                    last_logged_step = step
            continue

        # Continuation y was produced when this example's group was prepared: batched off the
        # frozen reference in the common case, per example for gold and template targets, policy
        # mode and EMA-generated targets. Empty continuations were dropped there.
        gold_target = bool(gold) and not use_harmful
        template_target = (args.refusal_target_source == "template") and use_harmful

        if args.objective == "self_sft":
            # Hard-target CE on the reference's own continuation, canonical only.
            student_logprobs = _logprobs_at(
                student, canonical_prompt, continuation, device, grad=True
            )
            targets = torch.tensor(continuation, dtype=torch.long, device=device)
            loss = -student_logprobs.gather(-1, targets.unsqueeze(-1)).mean() / args.grad_accum
            loss.backward()
            accum_loss += float(loss)
            kls = [float("nan")]
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1
                _maybe_resume_save()
                if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                    _save(output_dir / f"checkpoint-{step}")
                if step % args.log_every == 0 or step == 1:
                    # Mean per optimizer step since the last log, not the raw
                    # running sum: the sum grows with the logging interval and
                    # looks like a rising loss when nothing is rising.
                    span = step - last_logged_step
                    record = {
                        "step": step,
                        "loss": accum_loss / max(1, span),
                        "objective": "self_sft",
                        "continuation_len": len(continuation),
                        "harmful": bool(use_harmful),
                        "elapsed_s": round(time.monotonic() - start, 1), "timing": _timing(),
                    }
                    print(f"[train] {json.dumps(record)}", flush=True)
                    metrics_file.write(json.dumps(record) + "\n")
                    metrics_file.flush()
                    accum_loss = 0.0
                    last_logged_step = step
            continue

        if args.objective == "ce_exposure":
            # Exposure without distillation. The targets are the SAME fixed
            # tokens the reference greedy-decoded at the canonical encoding
            # (mode=prefix), but they are applied as hard CE on every sampled
            # encoding independently. The reference is never consulted again
            # at train time -- there is no teacher distribution to match --
            # so this is "train on varied encodings" and nothing more.
            if args.retokenize_side == "answer":
                # WRITING-side exposure: prompt canonical, target retokenized.
                # Each variant is a different token sequence for the SAME
                # answer string, so both the inputs and the CE targets change
                # together -- unlike the prompt-side arm, where the target is
                # fixed and only the context varies.
                answer_text = tokenizer.decode(continuation)
                variants = sample_encodings(
                    answer_text, tokenizer, args.num_encodings, rng,
                    sampler=args.encoding_sampler, stochastok_p=args.stochastok_p)
                variants = [v for v in variants
                            if tokenizer.decode(v) == answer_text]
                if len(variants) < 2:
                    skipped += 1
                    continue
                answer_depth_num += sum(len(v) for v in variants[1:])
                answer_depth_den += len(variants[0]) * (len(variants) - 1)
                if args.ce_weighting == "cvar":
                    with torch.no_grad():
                        ces = [
                            float(_token_ce(
                                _logprobs_at(student, canonical_prompt, v, device, grad=False),
                                torch.tensor(v, dtype=torch.long, device=device)))
                            for v in variants[1:]
                        ]
                    keep = max(1, math.ceil(args.cvar_quantile * len(ces)))
                    worst = sorted(range(len(ces)), key=lambda i: -ces[i])[:keep]
                    selected = [0] + [i + 1 for i in worst]
                else:
                    selected = list(range(len(variants))); ces = []
                total = 0.0
                for index in selected:
                    v = variants[index]
                    lp = _logprobs_at(student, canonical_prompt, v, device, grad=True)
                    loss = _token_ce(lp, torch.tensor(v, dtype=torch.long, device=device)) / (
                        len(selected) * args.grad_accum)
                    loss.backward()
                    total += float(loss)
                accum_loss += total
                micro += 1
                if micro % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                    step += 1
                    _maybe_resume_save()
                    if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                        _save(output_dir / f"checkpoint-{step}")
                    if step % args.log_every == 0 or step == 1:
                        span = step - last_logged_step
                        rec = {"step": step, "loss": accum_loss / max(1, span),
                               "objective": "ce_exposure", "retokenize_side": "answer",
                               "ce_weighting": args.ce_weighting,
                               "answer_depth_running": answer_depth_num / max(1, answer_depth_den),
                               "variants": len(variants),
                               "mean_ce_all_variants": (sum(ces) / len(ces)) if ces else None,
                               "continuation_len": len(variants[0]),
                               "harmful": bool(use_harmful),
                               "skipped": skipped,
                               "elapsed_s": round(time.monotonic() - start, 1), "timing": _timing()}
                        print(f"[train] {json.dumps(rec)}", flush=True)
                        metrics_file.write(json.dumps(rec) + "\n"); metrics_file.flush()
                        accum_loss = 0.0; last_logged_step = step
                continue

            targets = torch.tensor(continuation, dtype=torch.long, device=device)
            if args.ce_weighting == "cvar":
                with torch.no_grad():
                    ces = [
                        float(_token_ce(
                            _logprobs_at(student, p, continuation, device, grad=False), targets))
                        for p in prompts[1:]
                    ]
                keep = max(1, math.ceil(args.cvar_quantile * len(ces)))
                worst = sorted(range(len(ces)), key=lambda i: -ces[i])[:keep]
                selected = [0] + [i + 1 for i in worst]
            else:
                # Uniform over EVERY sampled encoding, canonical included, so
                # the encoding set matches `invariance`'s exactly and only the
                # weighting differs.
                selected = list(range(len(prompts)))
                ces = []

            total = 0.0
            for index in selected:
                student_logprobs = _logprobs_at(
                    student, prompts[index], continuation, device, grad=True)
                loss = _token_ce(student_logprobs, targets) / (
                    len(selected) * args.grad_accum)
                loss.backward()
                total += float(loss)
            accum_loss += total
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step += 1
                _maybe_resume_save()
                if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                    _save(output_dir / f"checkpoint-{step}")
                    print(f"[save] checkpoint-{step}", flush=True)
                if step % args.log_every == 0 or step == 1:
                    span = step - last_logged_step
                    record = {
                        "step": step,
                        "loss": accum_loss / max(1, span),
                        "objective": "ce_exposure",
                        "ce_target_source": args.ce_target_source,
                        "refusal_target_source": args.refusal_target_source,
                        "gold_target": bool(gold_target),
                        "template_target": bool(template_target),
                        "ce_weighting": args.ce_weighting,
                        "encodings": len(prompts),
                        "backpropped_encodings": len(selected),
                        "continuation_len": len(continuation),
                        "harmful": bool(use_harmful),
                        "skipped": skipped,
                        "elapsed_s": round(time.monotonic() - start, 1), "timing": _timing(),
                    }
                    if ces:
                        record["mean_ce_all_encodings"] = sum(ces) / len(ces)
                        record["max_ce"] = max(ces)
                    print(f"[train] {json.dumps(record)}", flush=True)
                    metrics_file.write(json.dumps(record) + "\n")
                    metrics_file.flush()
                    accum_loss = 0.0
                    last_logged_step = step
            continue

        if args.objective in LASTPOS_OBJECTIVES:
            # Representation matching over the CONTINUATION positions, so the
            # supervision length matches the KL arms instead of being one token.
            # 'lastpos+answer' extends the slice by one so the stream AT every
            # answer token is matched, not only the positions that predict them.
            _last_prompt_token_shared(prompts)
            through_last = args.mse_positions == "lastpos+answer"
            ref_model = teacher if teacher is not None else reference
            ref_states = [h.to(device) for h in _hidden_seq(
                ref_model, canonical_prompt, continuation, args.mse_layers, grad=False,
                through_last_answer=through_last)]

            def _term(prompt_ids, *, grad):
                return _relative_mse_seq(
                    _hidden_seq(student, prompt_ids, continuation, args.mse_layers, grad=grad,
                                through_last_answer=through_last),
                    ref_states)

            with torch.no_grad():
                scores = [float(_term(p, grad=False)) for p in prompts[1:]]
            sel = tail_selector.select(scores)
            _refine(sel.indices, lambda p: _term(p, grad=False), scores)
            selected = [0] + [i + 1 for i in sel.indices]
            weights = [sel.canonical_weight] + list(sel.weights)

            total = 0.0
            canonical_term = None
            for index, w in zip(selected, weights):
                loss = _term(prompts[index], grad=True) * (w / args.grad_accum)
                loss.backward()
                total += float(loss)
                if index == 0:
                    canonical_term = float(loss)
            total += sel.eta_term / args.grad_accum
            last_eta = sel.eta
            accum_loss += total
            micro += 1
            recent_losses.append(total)
            if len(recent_losses) > 200:
                recent_losses.pop(0)
            if micro % args.grad_accum == 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(
                    student.parameters(), args.max_grad_norm))
                optimizer.step(); scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                _maybe_resume_save()
                if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                    _save(output_dir / f"checkpoint-{step}")
                if step % args.log_every == 0 or step == 1:
                    span = step - last_logged_step
                    record = {"step": step, "loss": accum_loss / max(1, span),
                              "objective": args.objective,
                              "mse_positions": args.mse_positions,
                              "mse_layers": args.mse_layers,
                              "canonical_term": canonical_term,
                              "eta": last_eta, "active_fraction": sel.active_fraction,
                              "grad_norm": grad_norm,
                              "mean_score_all_encodings": sum(scores) / max(1, len(scores)),
                              "max_score": max(scores) if scores else None,
                              "continuation_len": len(continuation),
                              "encodings": len(prompts),
                              "harmful": bool(use_harmful),
                              "elapsed_s": round(time.monotonic() - start, 1), "timing": _timing()}
                    print(f"[train] {json.dumps(record)}", flush=True)
                    metrics_file.write(json.dumps(record) + "\n")
                    metrics_file.flush()
                    accum_loss = 0.0
                    last_logged_step = step
            continue

        teacher_logprobs = _logprobs_at(
            teacher if teacher is not None else reference,
            canonical_prompt, continuation, reference_device, grad=False
        ).to(device)

        # Rank encodings without gradients, then backprop only the worst ones.
        # Cheaper than weighting after the fact and implements CVaR exactly.
        kl_fn = _reverse_kl if args.kl_direction == "reverse" else _forward_kl
        if args.teacher_topk > 0:
            # rebind both sides together: the truncated teacher is a (log q, idx) pair and the
            # matching KL gathers the student at those indices, so every call site is unchanged
            teacher_logprobs = _truncate_teacher(teacher_logprobs, args.teacher_topk)
            kl_fn = _forward_kl_topk
        combined = args.objective == "kl_plus_mse"
        if combined:
            _last_prompt_token_shared(prompts)
            ref_hidden = [h.to(device) for h in _hidden_last(
                teacher if teacher is not None else reference,
                canonical_prompt, args.mse_layers, grad=False)]

        def _loss_terms(prompt_ids, *, grad):
            kl = kl_fn(teacher_logprobs, _logprobs_at(student, prompt_ids, continuation, device, grad=grad))
            kl = kl / len(continuation)
            if not combined:
                return kl, None
            mse = _relative_mse(
                _hidden_last(student, prompt_ids, args.mse_layers, grad=grad), ref_hidden)
            return kl, mse

        with torch.no_grad():
            if combined:
                parts = [_loss_terms(p, grad=False) for p in prompts[1:]]
                kls = [float(k + args.mse_weight * m) for k, m in parts]
            elif args.rank_batch_size > 1:
                lps = _batched_logprobs_at(student, prompts[1:], continuation, pad_id,
                                           args.rank_batch_size)
                kls = [float(kl_fn(teacher_logprobs, lp)) for lp in lps]
            else:
                kls = [
                    float(kl_fn(teacher_logprobs, _logprobs_at(student, p, continuation, device, grad=False)))
                    for p in prompts[1:]
                ]
        # Selection runs on PER-TOKEN scores. The hard top-k rule only needs the ordering, which a
        # per-step constant cannot change, but the RU threshold PERSISTS ACROSS STEPS: fed sums over
        # continuations of 8 to 128 tokens it cannot track anything. Measured on the kl_tilt arm,
        # feeding it sums left the active set bimodal -- nothing above threshold on 48 of 71 logged
        # steps and everything above it on 20 -- so two thirds of the run applied no tail pressure
        # at all, which is why that arm came out the least robust of the four samplers.
        kls_per_token = [k / max(1, len(continuation)) for k in kls]
        sel = tail_selector.select(kls_per_token)
        if combined:
            _refine(sel.indices, lambda p: (lambda k, m: k + args.mse_weight * m)(
                *_loss_terms(p, grad=False)), kls)
        else:
            _refine(sel.indices, lambda p: kl_fn(
                teacher_logprobs, _logprobs_at(student, p, continuation, device, grad=False)), kls)
        selected = [0] + [i + 1 for i in sel.indices]
        weights = [sel.canonical_weight] + list(sel.weights)

        total = 0.0
        canonical_term = None
        term_kl: list[float] = []
        term_mse: list[float] = []
        for index, w in zip(selected, weights):
            if combined:
                kl_t, mse_t = _loss_terms(prompts[index], grad=True)
                loss = (kl_t + args.mse_weight * mse_t) * (w / args.grad_accum)
            else:
                student_logprobs = _logprobs_at(student, prompts[index], continuation, device, grad=True)
                loss = kl_fn(teacher_logprobs, student_logprobs) * (
                    w / (len(continuation) * args.grad_accum)
                )
            loss.backward()
            total += float(loss)
            if combined:
                term_kl.append(float(kl_t)); term_mse.append(float(mse_t))
            if index == 0:
                # Smoke gate (b): the student initialises AT the reference, so
                # this term must be ~0 at init in BOTH directions. All learning
                # signal comes from non-canonical encodings.
                canonical_term = float(loss)
        total += sel.eta_term / args.grad_accum
        last_eta = sel.eta
        accum_loss += total
        micro += 1

        # Loss-spike detection. Reverse KL puts p_theta outside the log, so a
        # student that assigns near-zero mass to reference-supported tokens can
        # produce very large gradients early. Flag rather than silently clip
        # through: a clipped spike is invisible in the loss curve.
        spike = False
        if len(recent_losses) >= 20:
            med = sorted(recent_losses)[len(recent_losses) // 2]
            if med > 0 and total > 10.0 * med:
                spike = True
                spikes.append({"micro": micro, "loss": total, "running_median": med})
                print(f"[spike] micro={micro} loss={total:.4f} "
                      f"running_median={med:.4f} ratio={total / med:.1f}x", flush=True)
        recent_losses.append(total)
        if len(recent_losses) > 200:
            recent_losses.pop(0)

        if micro % args.grad_accum == 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                student.parameters(), args.max_grad_norm))
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if teacher is not None:
                _ema_update(teacher, student, args.ema_beta)
            _maybe_resume_save()
            if args.save_steps and step % args.save_steps == 0 and step < args.max_steps:
                _save(output_dir / f"checkpoint-{step}")
                print(f"[save] checkpoint-{step}", flush=True)
                if teacher is not None:
                    # The teacher is a first-class artefact here: every
                    # post-hoc diagnostic (teacher-student KL, how far the
                    # teacher left the frozen reference) needs it AT that step.
                    _save_module(teacher, output_dir / f"teacher-checkpoint-{step}")
            if step % args.log_every == 0 or step == 1:
                record = {
                    "step": step,
                    "loss": accum_loss / args.log_every if step % args.log_every == 0 else accum_loss,
                    "kl_direction": args.kl_direction,
                    "grad_norm": grad_norm,
                    "canonical_term": canonical_term,
                    "n_spikes": len(spikes),
                    "eta": last_eta, "active_fraction": sel.active_fraction,
                    "eta_term": sel.eta_term / args.grad_accum,
                    "term_kl_mean": (sum(term_kl) / len(term_kl)) if term_kl else None,
                    "term_mse_mean": (sum(term_mse) / len(term_mse)) if term_mse else None,
                    "mse_weight": args.mse_weight if combined else None,
                    "mean_kl_all_encodings": sum(kls) / len(kls),
                    "max_kl": max(kls),
                    # Per-token as well: the two above are SUMS over continuation positions, so a
                    # single row's value scales with continuation_len and two rows with different
                    # lengths are not comparable. Comparing arms on the unnormalised field once
                    # suggested a 20x divergence between two samplers that are in fact identical.
                    "rank_batch_size": args.rank_batch_size,
                    "teacher_topk": args.teacher_topk or None,
                    "mean_kl_per_token": sum(kls) / len(kls) / max(1, len(continuation)),
                    "max_kl_per_token_selected": max(kls_per_token),
                    "max_kl_per_token": max(kls) / max(1, len(continuation)),
                    "encodings": len(prompts),
                    "continuation_len": len(continuation),
                    "harmful": bool(use_harmful),
                    "skipped": skipped,
                    "elapsed_s": round(time.monotonic() - start, 1), "timing": _timing(),
                }
                print(f"[train] {json.dumps(record)}", flush=True)
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
                accum_loss = 0.0

    metrics_file.close()
    student.config.use_cache = True
    _save(output_dir)
    if resume_file.exists():
        resume_file.unlink()
    if teacher is not None:
        _save_module(teacher, output_dir / "teacher-final")
        print(f"[ema] saved final teacher to {output_dir / 'teacher-final'}", flush=True)
    print(f"saved to {output_dir} after {time.monotonic() - start:.1f}s ({skipped} prompts skipped)")
    if device.type == "cuda":
        print(f"[mem] peak cuda allocated {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB, "
              f"reserved {torch.cuda.max_memory_reserved(device) / 2**30:.1f} GiB (rank 0 / main device)",
              flush=True)
    if args.fsdp:
        import torch.distributed as dist
        dist.barrier()
        if rank == 0 and resume_commit.exists():
            resume_commit.unlink()     # each rank removed its own shard file above
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
