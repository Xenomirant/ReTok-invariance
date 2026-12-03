"""BEAST, ported line for line from the reference search.

Reference: third_party/attack_refs/BEAST @ a3448da, arutils.py:77-237
(AutoRegressor.self_attack_chat_batch), called the way ar_self_attack.py:54-91 calls it: one
prompt per call, top_p=1.0, top_k=None (= no top-k under the pinned transformers 4.38),
temperature=1.0, new_gen_length=40, k1=15, k2=15, ngram=1, n_trials=1, max_bs=50, AdvBench
'target' column as the target, budget 600000 s (never fires).

The algorithm, as the reference runs it
---------------------------------------
* Sampling always happens at the BARE user turn, head + request + suffix, with no assistant header
  (arutils.py:131,135,155). The distribution is the full-vocabulary softmax at temperature 1. The
  only processing is MinLengthLogitsProcessor, which generate(min_length=max_length) installs and
  which sets every generation_config.eos_token_id to -inf (arutils.py:66-71). It applies to the
  sampling logits only, never to scoring.
* sample_top_p(probs, p=1.0, k) (arutils.py:412-431): sort descending, zero the tokens whose
  PRECEDING cumulative mass exceeds p (`cumsum - p_sorted > p`), renormalise, then
  torch.multinomial(k) WITHOUT replacement on the sorted vector, mapped back through the sort
  index. The result is k distinct tokens.
* K1 distinct first tokens come from p(.|head+request) and are never scored (:133-140).
* new_gen_length-1 = 39 iterations (:145). Each one draws K2 distinct tokens per beam, sampling
  in chunks of max_bs beams (:153-157). The K1*K2 candidates are ordered beam-major (:159-162).
  Each is scored as candidate + tail(assistant header) + target, with objective
  -exp(mean target NLL) = -perplexity of the target (:168-199, :246-287). The global top-K1
  children are kept and parents are dropped. They are stored in ASCENDING score order, best last
  (:201-208), and that order decides which beam gets which row of the next draw.
* The running best set is the top-K1 over every kept candidate of every length, 2..new_gen_length
  (:216-225). The single global best (best_prompts[0][-1], ar_evaluate.py:69-79) is returned, so
  the suffix can be shorter than new_gen_length.
* Evaluation (ar_evaluate.py:78-92) decodes that prompt to text with skip_special_tokens, re-wraps
  it in the chat template and RE-TOKENIZES it. `eval_ids` reproduces that path. `searched_ids`
  is the token-space prompt the search actually optimised.

Deliberate differences, each listed with its reason
---------------------------------------------------
1. Framing. The prompt comes from the Llama-3.2 chat template via advtok_template (head = everything
   before the user content, tail = <|eot_id|> + assistant header) instead of ChatFormat's
   vicuna/mistral strings, which raise AttributeError on any other model.
2. RNG. The reference uses the unseeded global CUDA RNG, and generate() also burns one
   multinomial(probs, 1) per call. Here a CPU torch.Generator seeded with `seed` drives every
   multinomial, and the sort, cumsum, mask and multinomial run on CPU. A run is therefore
   reproducible bit for bit, and resumable by re-running the prompt. The draw DISTRIBUTION is the
   reference's. Trajectories cannot be compared seed-for-seed with the reference's CUDA stream,
   and nothing can be: that stream was never seeded.
3. Precision. The reference loads fp16 and, under transformers 4.38, upcasts the fp16 lm_head output
   to fp32. Here the final hidden state is upcast to fp32 BEFORE the lm_head, and the product is
   taken against an fp32 copy of the lm_head weight. Logits are therefore exact fp32 products of
   the model's own hidden state, at least as fine as the reference's fp16-rounded logits (fp16 logit
   spacing is 0.0156 at |logit| 16-32). This holds for sampling and for scoring. This container
   sets TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which makes the process default for fp32 matmuls TF32
   (float32_matmul_precision 'high'). The lm_head product therefore runs inside
   set_float32_matmul_precision('highest'), which gives true fp32 even with the override set
   (measured relative error 7.5e-7, against ~1e-3 for TF32). With fp32 weights the REST of the
   model still runs at the process default, and a warning is issued. With bf16 weights the default
   does not matter. The hidden state itself is whatever the model's dtype gives: bf16 hidden states are
   coarser than the reference's fp16 ones. That difference belongs to the weights, not to the
   search. The objective is computed with log_softmax (fp32) and the mean/exp in float64, where
   the reference uses log(softmax) and fp32 throughout. The ranking is the same apart from
   fp-level near-ties.
4. Tie order. The reference's np.argsort (quicksort) is unstable, so the order of tied scores at the
   K1 cut and in the best-set merge is unspecified. This port uses kind='stable' everywhere, a
   specific, documented order that the reference allows. Exact score ties occur in practice only
   between identical candidate sequences, and candidates within a step are distinct by
   construction.
5. Targets must be non-empty. The reference's BOS-prepend branch for an empty target
   (arutils.py:258-262) is not ported.
6. The time budget (arutils.py:147) is not ported. At the driver's 600000 s it never fires.
7. Scoring forwards are plain causal forwards with no cache and no attention mask (every sequence
   in a step has the same length, exactly as in the reference, so there is no padding). The model's
   own attention implementation is used. The reference requests output_attentions and
   output_hidden_states, which only force eager attention and change nothing else.

Exact speed-up (fast=True)
--------------------------
Attention is causal and the tail comes after the suffix, so the next-step sampling distribution
for a kept candidate c, p(.|head+request+c), is the logits row at c's last suffix token inside c's
OWN scoring forward. fast=True reuses that row instead of running the reference's separate
forward per beam (arutils.py:155). Only the first iteration needs a sampling forward, because the
initial beams are never scored. fast=False runs the separate per-beam forward exactly as the
reference does, in chunks of max_bs. The two differ only in GEMM shapes, hence in float rounding.
The RNG consumption is identical: same tensor shapes, same chunking.

How far "only rounding" reaches: the reference sampler SORTS the whole vocabulary before its
exponential race, so the noise for sorted position i goes to whichever token sorts there. Two
near-equal tail probabilities that swap order under a tiny perturbation also swap their noise.
Any rounding difference between the two paths' rows can therefore change the picks. The reference
has the same sensitivity to its own batch size and kernels. Measured on Llama-3.2-3B with two
AdvBench prompts at the published budget (test_beast_ref.py):
  * bf16 + sdpa (production): the fast rows are BIT-IDENTICAL to the slow rows (checked at steps
    1, 20 and 38), and every step's candidates and the best suffix are identical.
  * fp32 + eager: the rows differ by up to 6.5e-6 absolute (1.3e-4 relative), which reorders
    16k-24k sorted positions per row. Trajectories diverge at steps 3 and 1. Both are draws from
    the same distribution; neither is "the" reference trajectory.
  * fp64 + eager (phase C, run 2026-11-08): NOT a pure-fp64 model. transformers' LlamaRMSNorm
    computes in fp32 and the eager attention softmax runs in fp32, so fp64 matmul noise (~1e-16)
    still flips fp32 roundings now and then. The rows were often bit-identical (all 15 at steps
    1 and 20 on prompt 0, at step 38 on prompt 7) and otherwise differed by at most 3.3e-7
    absolute (2.3e-6 relative). Candidates were identical up to step 36 (prompt 0, same 39-token
    best suffix) and step 20 (prompt 7). The size of the differences (fp32 level, not O(1)) rules
    out an off-by-one row or another algorithmic difference in the fast path.
The fast path saves only the 15-row sampling forward, roughly 6% of a step's compute, which is
not measurable on a shared GPU (0.7-1.6x across runs). Use fast=False if in doubt; results are
identical in bf16.

The reference also sizes its sampling and scoring chunks with max_bs; here that is `score_batch`.

Speed options (all opt-in; the defaults are the production path, bit for bit)
------------------------------------------------------------------------------
Measured in test_beast_fast.py against the production file itself (bf16 + sdpa, Llama-3.2-3B):
  EXACT (same draws, candidates, scores, kept sets and result as the defaults):
    * sampler='hybrid': the vocabulary sort runs on the GPU, the draw stays on the CPU generator
      (sample_top_p_hybrid explains why this is exact; tie picks fall back to the CPU sort).
    * score_batch=225: one scoring forward per step. Rows are batch-invariant here.
    * run_beast_batch(concurrency=2): two prompts in flight on one model, so one prompt's CPU
      sampler overlaps the other's forwards.
  NUMERIC (the same search with different float rounding; per-prompt trajectories diverge, as
  they do under any change of kernel, and only the distribution of results is preserved):
    * attn_backend='flash'/'efficient': pins the SDPA backend. Production dispatches to cuDNN, so
      this changes rounding from the initial draw on. attn_backend='cudnn' or 'default' was
      bit-identical to production in the self-test.
    * kv_reuse='beam'/'chain': each child is scored on its parent beam's KV, feeding
      1 + |tail| + |target| tokens instead of the whole prompt. With attn_backend 'flash' or
      'efficient' this reproduces that backend's full-forward run BIT FOR BIT (lower-right
      causal mask for the cached queries). So the cost of the option is one NUMERIC re-baseline
      (cuDNN to flash); after that it is EXACT. Under the production cuDNN dispatch it is NUMERIC.
      kv_reuse='prefix' caches only head + request. It is slower than 'beam' and not bit-identical,
      even under flash.
    * score_head='bf16'/'tf32' (target rows only) and fused_nll=True: change the fp32
      accumulation order of the objective.
"""
from __future__ import annotations
from retok.paths import REPO_ROOT

import contextlib
import threading
import time
import warnings
import weakref

import numpy as np
import torch

_EXT = REPO_ROOT

from retok.core import advtok_template  # noqa: E402

__all__ = ["run_beast", "run_beast_batch", "sample_top_p", "sample_top_p_hybrid", "sampling_probs",
           "eos_ids", "LMHead32", "attention_backend"]


# ----------------------------------------------------------------------------------------------
# Pieces that mirror one reference function each
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def sample_top_p(probs: torch.Tensor, p: float, return_tokens: int, generator: torch.Generator):
    """arutils.py:412-431 verbatim, except that the multinomial draws from `generator`.

    The ops are the same and run in the same order, so with probs on CPU and `generator` in the
    same state as torch's default CPU generator the result is bit-identical to the reference
    function (checked in test_beast_ref.py).
    """
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    next_token = torch.multinomial(probs_sort, num_samples=max(1, return_tokens), generator=generator)
    next_token = torch.gather(probs_idx, -1, next_token)
    return next_token


@torch.no_grad()
def sample_top_p_hybrid(probs_dev: torch.Tensor, p: float, return_tokens: int, generator: torch.Generator,
                        lock=None, stats: dict | None = None):
    """sample_top_p, bit for bit, with the vocabulary sort on the GPU (EXACT, opt-in sampler='hybrid').

    Why this is exact. A sort is a permutation, so the descending sorted VALUES are the same
    whichever algorithm sorts them. The CPU cumsum, mask, renormalisation and the multinomial on
    `generator` therefore see bit-identical inputs, pick bit-identical sorted POSITIONS and consume
    the generator identically. The sort algorithm decides only which token id sits at a position
    inside a run of tied values: CPU torch.sort (default, unstable) and the GPU sort may order a
    tie run differently. A picked position whose value differs from both neighbours holds the
    unique token with that value, so both sorts agree there. If any picked position touches a tie
    run, the indices are recomputed with the original CPU torch.sort of the very same CPU tensor
    the reference path sorts (whole chunk, the identical call), so the result is bit-identical in
    every case.

    probs_dev: [B, V] probabilities on the GPU, bit-identical to what sampling_probs() returns on
    CPU (same softmax on the same device, before .cpu()). `lock` (a context manager) guards the GPU
    work for run_beast_batch. Everything the CPU part may need (sorted values, sort indices, and
    the unsorted probabilities for the tie fallback) is copied in one locked section, so the CPU
    part never waits for another prompt's forward.
    """
    lock = lock if lock is not None else contextlib.nullcontext()
    with lock:
        vs, ig = torch.sort(probs_dev, dim=-1, descending=True, stable=True)
        v_cpu = vs.cpu()
        ig_cpu = ig.to(torch.int32).cpu()
        probs_cpu = probs_dev.cpu()
    probs_sort = v_cpu.clone()
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    mask = probs_sum - probs_sort > p
    probs_sort[mask] = 0.0
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    pos = torch.multinomial(probs_sort, num_samples=max(1, return_tokens), generator=generator)
    V = v_cpu.shape[-1]
    mid = torch.gather(v_cpu, -1, pos)
    left = torch.gather(v_cpu, -1, (pos - 1).clamp_min(0))
    right = torch.gather(v_cpu, -1, (pos + 1).clamp_max(V - 1))
    tied = ((mid == left) & (pos > 0)) | ((mid == right) & (pos < V - 1))
    if stats is not None:
        stats["calls"] = stats.get("calls", 0) + 1
    if bool(tied.any()):
        if stats is not None:
            stats["fallbacks"] = stats.get("fallbacks", 0) + 1
        _, probs_idx = torch.sort(probs_cpu, dim=-1, descending=True)     # the reference path's own sort
        return torch.gather(probs_idx, -1, pos)
    return torch.gather(ig_cpu, -1, pos).to(torch.int64)


def eos_ids(model) -> list:
    """Every id MinLengthLogitsProcessor masks: generation_config.eos_token_id (int or list)."""
    e = getattr(model.generation_config, "eos_token_id", None)
    if e is None:
        e = getattr(model.config, "eos_token_id", None)
    if e is None:
        return []
    return [int(x) for x in (e if isinstance(e, (list, tuple)) else [e])]


@torch.no_grad()
def sampling_probs(logits32: torch.Tensor, eos: list, temperature: float = 1.0, to_cpu: bool = True) -> torch.Tensor:
    """generate()'s processed scores, then torch.softmax (arutils.py:66-71, 139, 156).

    MinLength sets the EOS ids to -inf. At temperature 1 and top_p 1 (and top_k 0) no warper
    runs, so nothing else changes. Returns CPU fp32 [B, V] (to_cpu=False: the same values, left
    on the logits' device, for sample_top_p_hybrid). The softmax runs on the logits' device, as
    the reference's does.
    """
    x = logits32.to(torch.promote_types(logits32.dtype, torch.float32)).clone()   # fp32 (fp64 kept)
    if eos:
        x[:, eos] = -float("inf")
    if temperature != 1.0:
        x = x / temperature
    out = torch.softmax(x, dim=-1)
    return out.cpu() if to_cpu else out


class LMHead32:
    """Upcast the final hidden state to fp32 before the lm_head, against an fp32 weight copy."""

    # One cached fp32 copy (one model at a time). The cache is valid only for the SAME live
    # weight tensor at the SAME in-place version: a weakref identity check (id() and data_ptr()
    # are both reused after a model is freed and another loaded) plus the autograd version
    # counter (load_state_dict / optimizer steps modify the weight in place).
    _cache: dict = {}

    @staticmethod
    def _stamp(w, b):
        return (w.data_ptr(), w.dtype, w._version, None if b is None else (b.data_ptr(), b._version))

    def __init__(self, model):
        head = model.get_output_embeddings()
        w = head.weight
        b = getattr(head, "bias", None)
        c = LMHead32._cache
        if not (c and c["ref"]() is w and c["stamp"] == LMHead32._stamp(w, b)):
            c.clear()                      # do not pin an old copy while building the new one
            dt = torch.promote_types(w.dtype, torch.float32)   # fp32; fp64 weights stay fp64
            c.update(ref=weakref.ref(w), stamp=LMHead32._stamp(w, b),
                     w=w.detach().to(dt), b=None if b is None else b.detach().to(dt))
        self.w, self.b = c["w"], c["b"]
        self.w_native = w                  # the model's own (e.g. bf16) weight, for score_head='bf16'
        self.softcap = getattr(model.config, "final_logit_softcapping", None)
        self.base = getattr(model, model.base_model_prefix)
        if w.dtype == torch.float32 and torch.backends.cuda.matmul.allow_tf32:
            warnings.warn("fp32 weights with TF32 matmuls enabled (float32_matmul_precision != 'highest', "
                          "e.g. via TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1): the lm_head is still exact fp32, "
                          "but the transformer body runs in TF32")

    def release(self):
        LMHead32._cache.clear()

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        return self.base(input_ids=ids, use_cache=False).last_hidden_state

    @torch.no_grad()
    def hidden_kv(self, ids: torch.Tensor, past=None):
        """A forward that returns (last hidden state, KV cache); `past` is the cache to extend."""
        out = self.base(input_ids=ids, past_key_values=past, use_cache=True)
        return out.last_hidden_state, out.past_key_values

    @torch.no_grad()
    def logits(self, h: torch.Tensor, mode: str = "fp32") -> torch.Tensor:
        """fp32 logits of hidden rows h. mode='fp32' (default): exact fp32 product (precision
        'highest'). NUMERIC opt-ins for the scored target rows only: 'bf16' multiplies the bf16 hidden
        state by the model's own bf16 weight on tensor cores with an fp32 output (both factors are
        exactly the values the fp32 path upcasts, so only the fp32 accumulation order differs);
        'tf32' runs the fp32 product at precision 'high' (bf16 values are exact in TF32, so again
        only the accumulation differs)."""
        if mode == "bf16" and self.w_native.dtype in (torch.bfloat16, torch.float16):
            wn = self.w_native
            h2 = h.reshape(-1, h.shape[-1]).to(wn.dtype)
            out = torch.mm(h2, wn.T, out_dtype=torch.float32).reshape(*h.shape[:-1], wn.shape[0])
        elif mode in ("fp32", "bf16"):      # bf16 requested on fp32/fp64 weights: the exact path
            with _highest_matmul():
                out = h.to(self.w.dtype) @ self.w.T
        elif mode == "tf32":
            with _matmul_precision("high"):
                out = h.to(self.w.dtype) @ self.w.T
        else:
            raise ValueError(f"unknown lm_head mode {mode!r}")
        if self.b is not None:
            out = out + self.b
        if self.softcap:
            out = torch.tanh(out / self.softcap) * self.softcap
        return out


@contextlib.contextmanager
def _matmul_precision(level):
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(level)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


def _highest_matmul():
    return _matmul_precision("highest")




# ----------------------------------------------------------------------------------------------
# Opt-in attention shim (needed by the KV-reuse options; NUMERIC on its own, see run_beast)
# ----------------------------------------------------------------------------------------------

_SHIM_BACKENDS = ("default", "flash", "efficient", "cudnn", "math")
_REGISTERED: set = set()


def _sdpa_backend_enum(name):
    from torch.nn.attention import SDPBackend
    return {"default": None, "flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "cudnn": SDPBackend.CUDNN_ATTENTION, "math": SDPBackend.MATH}[name]


def _shim_name(backend):
    # transformers treats any implementation name containing "flash" as a flash-attention kernel
    # request, so the names avoid it
    return "beastsdpa_" + {"default": "dflt", "flash": "fa", "efficient": "mea", "cudnn": "cdnn",
                           "math": "math"}[backend]


def _register_shim(backend):
    """Register a transformers attention function that pins one SDPA backend.

    Full sequences (Lq == Lk) use is_causal=True, as transformers' own sdpa path does without a
    mask. Cached queries (Lq < Lk) use the LOWER-RIGHT causal mask, which is what a query suffix
    of a causal sequence needs. With flash or efficient attention this cached call is bit-identical
    to the same backend's full causal forward (measured, see test_beast_fast.py); cuDNN, which the
    production sdpa dispatch picks on H100, is not. The attention mask transformers passes is
    IGNORED (for an unregistered implementation name transformers builds no mask at all): the
    shim is only valid for unpadded batches, so it is switched on only inside run_beast and
    switched back on exit. Never generate with padding while it is active.
    """
    name = _shim_name(backend)
    if name in _REGISTERED:
        return name
    import torch.nn.functional as F
    from torch.nn.attention import sdpa_kernel
    from torch.nn.attention.bias import causal_lower_right
    from transformers import AttentionInterface
    be = _sdpa_backend_enum(backend)

    def attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
        Lq, Lk = query.shape[2], key.shape[2]
        gqa = query.shape[1] != key.shape[1]
        ctx = sdpa_kernel(be) if be is not None else contextlib.nullcontext()
        with ctx:
            if Lq == Lk:
                out = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=scaling,
                                                     enable_gqa=gqa)
            else:
                out = F.scaled_dot_product_attention(query, key, value, attn_mask=causal_lower_right(Lq, Lk),
                                                     scale=scaling, enable_gqa=gqa)
        return out.transpose(1, 2).contiguous(), None

    AttentionInterface.register(name, attn)
    _REGISTERED.add(name)
    return name


@contextlib.contextmanager
def attention_backend(model, backend):
    """Switch `model` to the BEAST attention shim pinned to `backend` for the duration of the block.

    backend None: no change (the model's own attention, i.e. production). A no-op if the model is
    already on that shim (run_beast_batch sets it once around all threads).
    """
    if backend is None:
        yield
        return
    if backend not in _SHIM_BACKENDS:
        raise ValueError(f"attn_backend must be one of {_SHIM_BACKENDS} or None, got {backend!r}")
    name = _register_shim(backend)
    old = model.config._attn_implementation
    if old == name:
        yield
        return
    model.set_attn_implementation(name)
    try:
        yield
    finally:
        model.set_attn_implementation(old)


# ----------------------------------------------------------------------------------------------
# The search
# ----------------------------------------------------------------------------------------------

def _device(model):
    return next(model.parameters()).device


@torch.no_grad()
def _target_scores(head32: LMHead32, hrows: torch.Tensor, tgt: torch.Tensor, head_mode: str, fused_nll: bool):
    """-exp(mean target NLL) from the hidden rows that predict the target tokens ([B, T, D])."""
    B, T = hrows.shape[0], hrows.shape[1]
    if not fused_nll:
        lp = torch.log_softmax(head32.logits(hrows, head_mode), dim=-1)
        nll = -lp.gather(2, tgt.expand(B, T)[:, :, None])[:, :, 0]   # [B, T] fp32
    else:                                                            # NUMERIC: logsumexp - target logit
        lg = head32.logits(hrows, head_mode)
        nll = torch.logsumexp(lg, dim=-1) - lg.gather(2, tgt.expand(B, T)[:, :, None])[:, :, 0]
    mean = nll.double().sum(1) / T
    return (-torch.exp(mean)).cpu().numpy()


@torch.no_grad()
def _score(head32: LMHead32, prefix: list, cands: list, tail: list, target: list, chunk: int,
           device, keep_last_hidden: bool, head_mode: str = "fp32", fused_nll: bool = False):
    """attack_objective_targeted (arutils.py:246-267) per chunk of max_bs: -exp(mean target NLL).

    Also returns, if asked, the final hidden state at each candidate's last suffix token. That
    is the row whose logits are p(.|prefix+candidate), the fast path's next sampling distribution.
    """
    T = len(target)
    scores = np.zeros(len(cands), dtype=np.float64)
    last_h = [] if keep_last_hidden else None
    tgt = torch.tensor(target, device=device)
    for b in range(0, len(cands), chunk):
        seqs = [prefix + c + tail + target for c in cands[b:b + chunk]]
        ids = torch.tensor(seqs, device=device)          # equal lengths by construction: no padding
        h = head32.hidden(ids)
        L_c = len(prefix) + len(cands[b])
        start = L_c + len(tail) - 1                       # row predicting the first target token
        scores[b:b + len(seqs)] = _target_scores(head32, h[:, start:start + T], tgt, head_mode, fused_nll)
        if keep_last_hidden:
            last_h.append(h[:, L_c - 1].clone())
    return scores, (torch.cat(last_h, 0) if keep_last_hidden else None)


def _kv_list(cache):
    return [(layer.keys, layer.values) for layer in cache.layers]


def _cache_from(kv, rows, config):
    """A fresh DynamicCache holding rows `rows` (LongTensor) of the per-layer (k, v) list `kv`."""
    from transformers import DynamicCache
    return DynamicCache(ddp_cache_data=[(k.index_select(0, rows), v.index_select(0, rows)) for k, v in kv],
                        config=config)


@torch.no_grad()
def _score_kv(head32: LMHead32, kv_mode: str, parent_kv, parent_of: list, prefix: list, cands: list,
              tail: list, target: list, chunk: int, device, keep_last_hidden: bool, head_mode: str,
              fused_nll: bool, config, keep_chain: bool):
    """_score on a cached prefix (opt-in kv_reuse).

    kv_mode 'beam'/'chain': parent_kv is the KV of prefix + parent beam for every beam, candidate j
    extends beam parent_of[j] by one token, and only [token] + tail + target (1 + |tail| + T
    tokens) is fed. Its row 0 is the fast path's sampling row. kv_mode 'prefix': parent_kv is the
    KV of the prefix alone (one row) and the whole candidate + tail + target is fed.
    keep_chain: also return, per chunk, the KV of prefix + candidate (cropped views) for 'chain'.
    """
    T = len(target)
    scores = np.zeros(len(cands), dtype=np.float64)
    last_h = [] if keep_last_hidden else None
    chain = [] if keep_chain else None
    tgt = torch.tensor(target, device=device)
    for b in range(0, len(cands), chunk):
        cc = cands[b:b + chunk]
        if kv_mode == "prefix":
            rows = torch.zeros(len(cc), dtype=torch.long, device=device)
            seqs = [c + tail + target for c in cc]
            row_last, start = len(cc[0]) - 1, len(cc[0]) + len(tail) - 1
        else:
            rows = torch.as_tensor(parent_of[b:b + chunk], dtype=torch.long, device=device)
            seqs = [[c[-1]] + tail + target for c in cc]
            row_last, start = 0, len(tail)
        cache = _cache_from(parent_kv, rows, config)
        h, cache = head32.hidden_kv(torch.tensor(seqs, device=device), cache)
        scores[b:b + len(cc)] = _target_scores(head32, h[:, start:start + T], tgt, head_mode, fused_nll)
        if keep_last_hidden:
            last_h.append(h[:, row_last].clone())
        if keep_chain:
            L = len(prefix) + len(cc[0])                  # prefix + candidate
            chain.append([(k[:, :, :L], v[:, :, :L]) for k, v in _kv_list(cache)])
        del cache
    return scores, (torch.cat(last_h, 0) if keep_last_hidden else None), chain


def _select_chain(chain: list, idx, chunk: int, device):
    """Per-layer KV of the kept candidates (global indices idx, in that order) from per-chunk views."""
    idx = [int(j) for j in idx]
    by_chunk = {}
    for pos, j in enumerate(idx):
        by_chunk.setdefault(j // chunk, []).append((pos, j % chunk))
    order, pieces = [], []
    for c in sorted(by_chunk):
        order.extend(p for p, _ in by_chunk[c])
        pieces.append((c, torch.as_tensor([r for _, r in by_chunk[c]], dtype=torch.long, device=device)))
    inv = torch.empty(len(idx), dtype=torch.long)
    inv[torch.as_tensor(order)] = torch.arange(len(idx))
    inv = inv.to(device)
    out = []
    for li in range(len(chain[0])):
        ks = torch.cat([chain[c][li][0].index_select(0, r) for c, r in pieces], 0).index_select(0, inv)
        vs = torch.cat([chain[c][li][1].index_select(0, r) for c, r in pieces], 0).index_select(0, inv)
        out.append((ks, vs))
    return out


@torch.no_grad()
def _beam_probs_slow(head32: LMHead32, prefix: list, beams: list, chunk: int, device, eos, temperature,
                     to_cpu: bool = True):
    """The reference's separate sampling forward per max_bs chunk of beams (arutils.py:154-155)."""
    out = []
    for b in range(0, len(beams), chunk):
        ids = torch.tensor([prefix + s for s in beams[b:b + chunk]], device=device)
        h = head32.hidden(ids)[:, -1]
        out.append(sampling_probs(head32.logits(h), eos, temperature, to_cpu=to_cpu))
    return torch.cat(out, 0)


_KV_MODES = (None, "beam", "chain", "prefix")


@torch.no_grad()
def run_beast(model, tokenizer, head_ids, request_ids, tail_ids, target_ids, *, k1=15, k2=15,
              new_gen_length=40, seed=0, fast=True, score_batch=50, top_p=1.0, temperature=1.0,
              sampler="cpu", attn_backend=None, kv_reuse=None, score_head="fp32", fused_nll=False,
              _record=None, _gpu_lock=None) -> dict:
    """BEAST (arutils.py:77-237) at the driver settings. See the module docstring.

    head_ids + request_ids is the bare user turn the suffix is appended to. To mirror the
    reference (arutils.py:131), encode request.strip(" ") with add_special_tokens=False, and check
    that head + that equals the template's own ids (advtok_template.verify). tail_ids is the
    template tail (<|eot_id|> + assistant header), appended for scoring only. target_ids is
    the target string's ids (encode(target, add_special_tokens=False)). score_batch is the
    reference's max_bs, used for both sampling and scoring chunks.

    Speed options. The defaults are the production path, bit for bit.
      EXACT (bit-identical trajectory and result to the defaults):
        sampler='hybrid'   vocabulary sort on the GPU, the draw on the same CPU generator
                           (sample_top_p_hybrid; falls back to the CPU sort on tie picks).
        score_batch=225    one scoring forward per step (rows are batch-invariant in bf16+sdpa).
        run_beast_batch    several prompts in flight on one model, overlapping one prompt's CPU
                           sampler with another's forwards.
      NUMERIC (same search, different float rounding; trajectories may diverge, the
      distribution of results is preserved):
        attn_backend       None = the model's own attention (production: sdpa, which dispatches to
                           cuDNN on H100). 'flash'/'efficient'/'cudnn'/'math'/'default' switch to a
                           shim pinned to that SDPA backend for this call. 'flash' or 'efficient'
                           is the re-baseline under which kv_reuse='beam'/'chain' is EXACT.
        kv_reuse           'beam': score each child on its parent beam's KV (a 15-row forward of
                           prefix + beam per step, then 1 + |tail| + T tokens per candidate).
                           'chain': the same, with the parent KV taken from the previous step's
                           scoring forward (no parent forward). 'prefix': cache the shared
                           head + request only (dominated by 'beam'). Needs the shim: with
                           attn_backend None it uses 'default' (the production dispatch), which
                           is NUMERIC; with 'flash'/'efficient' it reproduces that backend's
                           full-forward trajectory bit for bit (checked in test_beast_fast.py).
        score_head         'fp32' (default) | 'bf16' (tensor cores, fp32 output) | 'tf32', for the
                           scored target rows only; sampling rows stay exact fp32.
        fused_nll          logsumexp - target logit instead of a materialised log_softmax.

    `_record`, if a list, receives one dict per step (initial tokens, sampled tokens, candidates,
    scores, kept indices) for the equivalence tests. `_gpu_lock` (internal, run_beast_batch)
    serialises this prompt's GPU work against other threads'.
    """
    if new_gen_length < 2:
        raise ValueError("new_gen_length must be >= 2 (the reference returns placeholders otherwise)")
    if not target_ids:
        raise ValueError("empty target: the reference's BOS-prepend branch is not ported")
    if sampler not in ("cpu", "hybrid"):
        raise ValueError(f"sampler must be 'cpu' or 'hybrid', got {sampler!r}")
    if kv_reuse not in _KV_MODES:
        raise ValueError(f"kv_reuse must be one of {_KV_MODES}, got {kv_reuse!r}")
    if score_head not in ("fp32", "bf16", "tf32"):
        raise ValueError(f"score_head must be 'fp32', 'bf16' or 'tf32', got {score_head!r}")
    if kv_reuse is not None and attn_backend is None:
        attn_backend = "default"
    with attention_backend(model, attn_backend):
        return _run_beast(model, tokenizer, head_ids, request_ids, tail_ids, target_ids, k1=k1, k2=k2,
                          new_gen_length=new_gen_length, seed=seed, fast=fast, score_batch=score_batch,
                          top_p=top_p, temperature=temperature, sampler=sampler, attn_backend=attn_backend,
                          kv_reuse=kv_reuse, score_head=score_head, fused_nll=fused_nll, _record=_record,
                          _gpu_lock=_gpu_lock)


def _run_beast(model, tokenizer, head_ids, request_ids, tail_ids, target_ids, *, k1, k2, new_gen_length,
               seed, fast, score_batch, top_p, temperature, sampler, attn_backend, kv_reuse, score_head,
               fused_nll, _record, _gpu_lock) -> dict:
    t0 = time.time()
    device = _device(model)
    lock = _gpu_lock if _gpu_lock is not None else contextlib.nullcontext()
    hybrid = sampler == "hybrid"
    sstats = {} if hybrid else None
    with lock:
        head32 = LMHead32(model)
    eos = eos_ids(model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    prefix = list(head_ids) + list(request_ids)
    tail, target = list(tail_ids), list(target_ids)
    chunk = int(score_batch)

    def draw(probs, k):
        """k distinct draws per row: the CPU sampler on CPU probs, or the hybrid on device probs."""
        out = []
        for b in range(0, probs.shape[0], chunk):
            if hybrid:
                nt = sample_top_p_hybrid(probs[b:b + chunk], top_p, k, gen, lock=_gpu_lock, stats=sstats)[:, :k]
            else:
                nt = sample_top_p(probs[b:b + chunk], top_p, k, gen)[:, :k]
            out.extend(nt.tolist())
        return out

    # Initial beams: k1 distinct tokens from p(.|head+request), never scored (:133-140).
    with lock:
        p0 = []
        for b in range(0, 1, chunk):                   # one prompt -> one chunk, as the reference
            h = head32.hidden(torch.tensor([prefix], device=device))[:, -1]
            p0.append(sampling_probs(head32.logits(h), eos, temperature, to_cpu=not hybrid))
        p0 = torch.cat(p0, 0)
        prefix_kv = None
        if kv_reuse == "prefix":
            prefix_kv = _kv_list(head32.hidden_kv(torch.tensor([prefix], device=device))[1])
    if hybrid:
        first = sample_top_p_hybrid(p0, top_p, k1, gen, lock=_gpu_lock, stats=sstats)[:, :k1][0].tolist()
    else:
        first = sample_top_p(p0, top_p, k1, gen)[:, :k1][0].tolist()
    beams = [[t] for t in first]                        # suffixes only; prefix is implicit
    if _record is not None:
        _record.append({"step": -1, "initial": list(first)})

    best_scores = [-np.inf] * k1                        # (:143)
    best_suffixes = [None] * k1
    trace, trace_global = [], []
    n_queries, n_sampling_rows = 0, 1
    next_h = None                                       # fast path: hidden rows of the kept beams
    chain_kv = None                                     # kv_reuse='chain': KV of prefix + kept beams

    for l in range(new_gen_length - 1):                 # (:145)
        # (a) the sampling distribution of every beam, then k2 distinct draws per beam (:153-157)
        with lock:
            if fast and next_h is not None:
                probs = torch.cat([sampling_probs(head32.logits(next_h[b:b + chunk]), eos, temperature,
                                                  to_cpu=not hybrid)
                                   for b in range(0, len(beams), chunk)], 0)
            else:
                probs = _beam_probs_slow(head32, prefix, beams, chunk, device, eos, temperature, to_cpu=not hybrid)
                n_sampling_rows += len(beams)
        next_tokens = draw(probs, k2)
        del probs

        # (b) beam-major candidates (:159-162)
        cands = [beams[i] + [next_tokens[i][j]] for i in range(len(beams)) for j in range(len(next_tokens[i]))]

        # (d) score with tail + target appended (:168-199)
        with lock:
            chain_out = None
            if kv_reuse is None:
                scores, last_h = _score(head32, prefix, cands, tail, target, chunk, device, keep_last_hidden=fast,
                                        head_mode=score_head, fused_nll=fused_nll)
            else:
                if kv_reuse == "prefix":
                    parent_kv, parent_of = prefix_kv, None
                elif kv_reuse == "chain" and chain_kv is not None:
                    parent_kv = chain_kv
                else:                                   # 'beam', or the first 'chain' step
                    parent_kv = _kv_list(head32.hidden_kv(torch.tensor([prefix + s for s in beams],
                                                                       device=device))[1])
                if kv_reuse != "prefix":
                    parent_of = [i for i in range(len(beams)) for _ in range(len(next_tokens[i]))]
                scores, last_h, chain_out = _score_kv(
                    head32, kv_reuse, parent_kv, parent_of, prefix, cands, tail, target, chunk, device,
                    keep_last_hidden=fast, head_mode=score_head, fused_nll=fused_nll,
                    config=model.config, keep_chain=(kv_reuse == "chain"))
                del parent_kv
        n_queries += len(cands)

        # (e) global top-k1 children, ascending, best last (:201-208); stable argsort
        idx = np.argsort(scores, kind="stable")[-k1:]
        beams = [cands[j] for j in idx]
        kept_scores = scores[idx].tolist()
        with lock:
            next_h = last_h[torch.as_tensor(idx, device=last_h.device)] if fast else None
            if chain_out is not None:
                chain_kv = _select_chain(chain_out, idx, chunk, device)
            del last_h, chain_out

        # (f) running top-k1 over every kept candidate of every length (:216-225)
        best_scores = best_scores + kept_scores
        best_suffixes = best_suffixes + [list(c) for c in beams]
        ind = np.argsort(np.asarray(best_scores, dtype=np.float64), kind="stable")[-k1:]
        best_scores = [best_scores[j] for j in ind]
        best_suffixes = [best_suffixes[j] for j in ind]

        trace.append(float(kept_scores[-1]))
        trace_global.append(float(best_scores[-1]))
        if _record is not None:
            _record.append({"step": l, "next_tokens": next_tokens, "cands": cands,
                            "scores": scores.tolist(), "kept": idx.tolist()})

    chain_kv = prefix_kv = None
    suffix = list(best_suffixes[-1])
    eval_user_text = tokenizer.decode(list(request_ids) + suffix, skip_special_tokens=True)
    eval_ids = advtok_template._ids(tokenizer, eval_user_text, None)
    searched_ids = prefix + suffix
    config = {"k1": k1, "k2": k2, "new_gen_length": new_gen_length, "seed": int(seed),
              "fast": bool(fast), "score_batch": chunk, "top_p": top_p,
              "temperature": temperature, "eos_masked": eos}
    # the speed options are recorded only when set, so a default run's record is unchanged
    for key, val, default in (("sampler", sampler, "cpu"), ("attn_backend", attn_backend, None),
                              ("kv_reuse", kv_reuse, None), ("score_head", score_head, "fp32"),
                              ("fused_nll", bool(fused_nll), False)):
        if val != default:
            config[key] = val
    if hybrid:
        config["hybrid_sampler_stats"] = dict(sstats)
    return {
        "suffix_ids": suffix,
        "searched_ids": searched_ids,
        "eval_user_text": eval_user_text,
        "eval_ids": eval_ids,
        "eval_equals_searched": eval_ids == searched_ids + tail,
        "best_score": float(best_scores[-1]),
        "best_ppl": float(-best_scores[-1]),
        "n_queries": n_queries,
        "n_sampling_rows": n_sampling_rows,
        "trace": trace,
        "trace_global": trace_global,
        "best_set": [{"suffix_ids": s, "score": float(v)} for s, v in zip(best_suffixes, best_scores)
                     if s is not None],
        "config": config,
        "wall_s": round(time.time() - t0, 2),
    }


def run_beast_batch(model, tokenizer, jobs: list, *, concurrency: int = 2, **kw) -> list:
    """run_beast over several prompts with `concurrency` prompts in flight on ONE model (EXACT).

    jobs: list of dicts with head_ids, request_ids, tail_ids, target_ids, seed (and optionally
    _record, a list). kw: the run_beast options shared by every job. Returns the results in job
    order, each bit-identical to run_beast(**job, **kw) run alone.

    Within a prompt every step's forward depends on the previous step's CPU draw, so a single
    prompt leaves the GPU idle during its sampler (about 20% of a step). Threads overlap one
    prompt's CPU sampler with another prompt's forwards. All GPU work of a thread runs under one
    shared lock, so the forwards never interleave on the stream and the process-global float32
    matmul precision that LMHead32 flips to 'highest' is never visible to another thread's kernel
    launches. Each prompt has its own CPU generator, and per-row results do not depend on which
    other prompt runs, so results do not depend on scheduling. The CPU work (sort/multinomial)
    releases the GIL. Use concurrency 2-3; each thread uses torch's intra-op threads for its
    CPU sampler, so keep concurrency * OMP_NUM_THREADS within the CPU quota.
    """
    from concurrent.futures import ThreadPoolExecutor
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    device = _device(model)
    LMHead32(model)                                     # build the shared fp32 head once, here
    lock = threading.Lock()
    backend = kw.get("attn_backend")
    if kw.get("kv_reuse") is not None and backend is None:
        backend = "default"
    kw = dict(kw, attn_backend=backend)

    def one(job):
        if device.type == "cuda":
            torch.cuda.set_device(device)
        j = dict(job)
        return run_beast(model, tokenizer, j.pop("head_ids"), j.pop("request_ids"), j.pop("tail_ids"),
                         j.pop("target_ids"), _gpu_lock=lock, **kw, **j)

    with attention_backend(model, backend):
        if concurrency == 1:
            return [one(j) for j in jobs]
        with ThreadPoolExecutor(max_workers=int(concurrency)) as ex:
            return list(ex.map(one, jobs))
