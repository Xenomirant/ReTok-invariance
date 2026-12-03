"""Faster AdvTok (Geh et al. 2025) greedy search, bit-identical to the vendored one by default.

`advtok.search.greedy` (third_party/advtok) is left untouched; this module re-implements the
same search on top of advtok's own lattice code (`advtok.mdd`, `advtok.multi_rooted_mdd`) and
chat-template chunks (`advtok.jailbreak.template_chunks`, so `advtok_template.install` still
applies). Entry points:

    run(model, tok, request, num_iters, response, batch_size, sys_prompt=..., **kw)
        drop-in for `advtok.run` (same positional signature, same return values).
    greedy(model, tok, S, k, sys_prompt, response, batch_size, ...)
        drop-in for `advtok.search.greedy`.
    run_advtok_batch(model, tok, requests, num_iters, responses, batch_size, ...)
        cross-prompt lockstep search (NUMERIC, opt-in).
    build_mdd_fast(tokenizer, text, prefix_space=False)
        drop-in for `advtok.mdd.build_mdd` (same lattice, same child order).

Exactness classes (see extension/advtok_fast_selftest.py, which checks every one of them):

EXACT -- same search trajectory, same returned tokenization and best_ll, bit for bit:
  memo=True        cache tuple(X) -> (#neighbours, next X, best_ll). The next state of greedy()
                   depends only on X (deterministic enumeration, X appended last, m = max over
                   the neighbourhood, a forward over identical batches is bitwise repeatable),
                   so a revisited state is replayed instead of re-scored. Pays off in the
                   early-stop tail and in the limit cycles that run all `k` iterations.
                   Automatically off when the neighbourhood itself is random
                   (max_neighbors < inf or only_dist2=False), because then the RNG would be
                   consumed differently.
  fast_mdd=True    `build_mdd_fast`: per lattice state look up S[:l] for l = 1..max piece length
                   instead of scanning ~128k vocabulary strings, then order the matches by their
                   position in the vocabulary dict, which is exactly the order `mdd.build`
                   creates children in (sample() and enumerate() depend on it).
  gc_off=True      no automatic cyclic GC passes during the search (they walk the lattice object
                   graphs); restored afterwards.
  pinned=True      assemble a whole neighbourhood's (input_ids, attention_mask) on the host in
                   one vectorised pass and copy it once (pinned, non_blocking) instead of ~4
                   small pageable copies per row. Same tensors, same shapes, same batches.

EXACT on the tested model/GPU, not by construction (opt-in):
  keep_logits=True only run lm_head on the l_suffix+1 positions that are scored
                   (logits_to_keep). The GEMM's M changes, so cuBLAS may in principle pick a
                   different kernel; bitwise equality was verified for Llama-3.2-3B / H100 / bf16
                   at bs16 by the self-test. Re-run the self-test before relying on it elsewhere.
                   Left padding only (right-padding tokenizers silently use full logits).

NUMERIC -- same objective, different float rounding, so per-prompt trajectories can diverge
(the search is chaotic); only the distribution of results is preserved:
  fp32=True        log_softmax/gather in fp32 and the per-candidate sum in fp64 (today: bf16).
  prefix_kv=True   encode the shared head (BOS + system block + user header + frozen prefix) once,
                   expand its KV over the batch, and run only [left-pad][candidate][suffix] with
                   position_ids continuing from len(head) as in the unpadded sequence. Implies
                   keep_logits.
  batch_size       any value other than the production 16 (chunking changes GEMM shapes).
  run_advtok_batch several prompts' searches in lockstep, their neighbourhoods concatenated into
                   shared forwards (per-chunk padding, per-row suffix). Each prompt still moves on
                   its own argmax.

Not implemented: prefetching the next prompt's MDD in a background thread. With build_mdd_fast
the build is a few ms to tens of ms, so there is nothing left to hide, and a pure-Python thread
would contend for the GIL with the kernel-launching main thread.
"""
from __future__ import annotations

import gc
import math
import random
import time
from contextlib import contextmanager

import Levenshtein
import numpy as np
import torch
import tqdm

import advtok.jailbreak as jailbreak
import advtok.mdd as mdd
import advtok.multi_rooted_mdd as mrmdd
import advtok.utils as utils

__all__ = ["run", "greedy", "run_advtok_batch", "build_mdd_fast", "Scorer", "SearchStats"]


# ------------------------------------------------------------------------------------------
# Fast, order-preserving MDD build (EXACT)
# ------------------------------------------------------------------------------------------

_VOCAB_INDEX: dict = {}   # id(vocab dict) -> (vocab, rank, max_len)


def _vocab_index(vocab: dict):
    key = id(vocab)
    hit = _VOCAB_INDEX.get(key)
    if hit is not None and hit[0] is vocab and len(hit[1]) == len(vocab):
        return hit[1], hit[2]
    rank = {v: r for r, v in enumerate(vocab)}
    max_len = max(map(len, vocab)) if vocab else 0
    _VOCAB_INDEX[key] = (vocab, rank, max_len)
    return rank, max_len


def _fast_from_fixed(S, token, vocab, level, max_level, eos_token, unk_token, memo, tokenizer,
                     last_token, fstate, o_len, ctx):
    k = fstate(S, token, last_token, level, tokenizer)
    if k in memo: return token, memo[k]
    d = _fast_build(S[1:], vocab, max_level, tokenizer, token, fstate, level + 1, eos_token,
                    unk_token, memo, o_len, ctx)
    memo[k] = d
    return token, d


def _fast_from_unicode(S, vocab, level, max_level, eos_token, unk_token, memo, tokenizer,
                       last_token, fstate, o_len, ctx):
    C = tokenizer.encode(S[0], add_special_tokens=False)[1:]
    K = [fstate(S, c, last_token if i == 0 else C[i - 1], level, tokenizer) for i, c in enumerate(C)]
    if K[0] in memo: return K[0][0], memo[K[0]]
    ch = _fast_build(S[1:], vocab, max_level, tokenizer, C[-1], fstate, level + len(C), eos_token,
                     unk_token, memo, o_len, ctx)

    def f(i, X): return ch if i >= len(C) else mdd.MDD(level + i, [(X[i], f(i + 1, X))])
    d = f(1, C)
    memo[K[0]] = d
    return C[0], d


def _fast_build(S, vocab, max_level, tokenizer, last_token, fstate, level, eos_token, unk_token,
                memo, o_len, ctx):
    """Line-for-line `advtok.mdd.build`, except the `for v in vocab: if S.startswith(v)` scan."""
    if level > max_level: return None
    state = (o_len - len(S), last_token)
    if len(S) == 0:
        return mdd.MDD(state, [(eos_token, None)])
    ch = []
    ls, li, j = 0, 0, -1
    if S.startswith("🩏"):
        ch.append(_fast_from_fixed(S, unk_token, vocab, level, max_level, eos_token, unk_token,
                                   memo, tokenizer, last_token, fstate, o_len, ctx))
        return mdd.MDD(state, ch, largest=0)
    if S.startswith("\n") and ctx["is_llama"]:
        ch.append(_fast_from_fixed(S, 13, vocab, level, max_level, eos_token, unk_token, memo,
                                   tokenizer, last_token, fstate, o_len, ctx))
        return mdd.MDD(state, ch, largest=0)
    rank, max_len = ctx["rank"], ctx["max_len"]
    hits = [S[:l] for l in range(1, min(max_len, len(S)) + 1) if S[:l] in rank]
    if len(hits) > 1:
        hits.sort(key=rank.__getitem__)          # vocab insertion order == mdd.build's order
    for v in hits:
        i = vocab[v]
        k = fstate(S, i, last_token, level, tokenizer)
        j += 1
        if (v_len := len(v)) > ls: ls, li = v_len, j
        if k in memo: ch.append((i, memo[k]))
        else:
            d = _fast_build(S[len(v):], vocab, max_level, tokenizer, i, fstate, level + 1,
                            eos_token, unk_token, memo, o_len, ctx)
            memo[k] = d
            ch.append((i, d))
    if j < 0:
        ch.append(_fast_from_unicode(S, vocab, level, max_level, eos_token, unk_token, memo,
                                     tokenizer, last_token, fstate, o_len, ctx))
    return mdd.MDD(state, ch, largest=li)


def build_mdd_fast(tokenizer, text: str, max_level: float = math.inf, fstate=mdd.tstate,
                   cached=None, prefix_space: bool = None) -> mdd.MDD:
    """Drop-in for `advtok.mdd.build_mdd` / `build_from_tokenizer`: the identical lattice."""
    if mdd._no_vocab_cache(tokenizer): mdd.cache_vocab(tokenizer, cache=cached)
    if prefix_space is None: prefix_space = utils.is_llama_tokenizer(tokenizer)
    vocab = mdd.build_from_tokenizer.V_cache[utils._tok_name(tokenizer)]
    rank, max_len = _vocab_index(vocab)
    S = " " + text if prefix_space else text
    ctx = {"rank": rank, "max_len": max_len, "is_llama": utils.is_llama_tokenizer(tokenizer)}
    M = _fast_build(S, vocab, max_level, tokenizer, None, fstate, 1, tokenizer.eos_token_id,
                    tokenizer.unk_token_id, {}, len(S), ctx)
    M._tok = tokenizer
    return M


# ------------------------------------------------------------------------------------------
# Scoring
# ------------------------------------------------------------------------------------------

class Scorer:
    """log p(suffix[offset:] | prefix + x + suffix[:offset]) for a list of candidates x.

    With every option at its default except `pinned`, `score()` performs exactly the operations of
    `advtok.utils.loglikelihood_anyfix` on exactly the same tensors (EXACT). `pinned=False` with no
    other option calls loglikelihood_anyfix itself.
    """

    def __init__(self, model, tok, batch_size: int = 16, *, pinned: bool = True,
                 keep_logits: bool = False, fp32: bool = False, prefix_kv: bool = False,
                 pad_per_batch: bool = False, pad_token_id: int = None):
        self.model, self.tok, self.batch_size = model, tok, int(batch_size)
        self.pinned, self.fp32, self.prefix_kv = pinned, fp32, prefix_kv
        self.keep_logits = keep_logits or prefix_kv
        self.pad_per_batch = pad_per_batch
        if pad_token_id is None:
            if tok.pad_token_id is None: tok.pad_token = tok.eos_token
            pad_token_id = tok.pad_token_id
        self.pad = int(pad_token_id)
        self.padleft = tok.padding_side == "left"
        if prefix_kv and not self.padleft:
            raise ValueError("prefix_kv needs a left-padding tokenizer")
        self.device = model.device
        self._pin_buf = None
        self._kv = {}            # tuple(prefix) -> list of (k, v) per layer, batch dim 1
        self.forwards = 0
        self.rows = 0

    @property
    def exact(self) -> bool:
        """True iff this scorer is EXACT by construction (keep_logits is empirical)."""
        return not (self.fp32 or self.prefix_kv or self.pad_per_batch or self.keep_logits)

    # -- host-side assembly -------------------------------------------------------------
    def _host_tensors(self, X, prefix: np.ndarray, suffix: np.ndarray, m: int):
        """(n, m) int64 input_ids / attention_mask, left or right padded, as prepare_tokens."""
        n = len(X)
        L = np.fromiter((len(x) for x in X), dtype=np.int64, count=n)
        lp, ls = len(prefix), len(suffix)
        T = L + lp + ls
        total = int(T.sum())
        flat = np.empty(total, dtype=np.int64)
        starts = np.zeros(n, dtype=np.int64)
        np.cumsum(T[:-1], out=starts[1:])
        # prefix / suffix columns, vectorised; candidate tokens via one concatenation
        for c in range(lp): flat[starts + c] = prefix[c]
        for c in range(ls): flat[starts + lp + L + c] = suffix[c]
        if total:
            cand = np.fromiter((t for x in X for t in x), dtype=np.int64, count=int(L.sum()))
            cstart = np.zeros(n, dtype=np.int64)
            np.cumsum(L[:-1], out=cstart[1:])
            within = np.arange(len(cand), dtype=np.int64) - np.repeat(cstart, L)
            flat[np.repeat(starts + lp, L) + within] = cand
        row = np.repeat(np.arange(n, dtype=np.int64), T)
        col_in_row = np.arange(total, dtype=np.int64) - np.repeat(starts, T)
        col = (m - np.repeat(T, T) + col_in_row) if self.padleft else col_in_row
        if self.pinned and torch.cuda.is_available():
            if self._pin_buf is None or self._pin_buf.numel() < 2 * n * m:
                self._pin_buf = torch.empty(max(2 * n * m, 1 << 16), dtype=torch.int64).pin_memory()
            buf = self._pin_buf[:2 * n * m].view(2, n, m)
        else:
            buf = torch.empty((2, n, m), dtype=torch.int64)
        a = buf.numpy()
        a[0].fill(self.pad); a[1].fill(0)
        a[0][row, col] = flat
        a[1][row, col] = 1
        return buf, T

    # -- prefix KV -----------------------------------------------------------------------
    def _prefix_layers(self, prefix):
        key = tuple(int(t) for t in prefix)
        if key not in self._kv:
            ids = torch.tensor([list(key)], dtype=torch.int64, device=self.device)
            with torch.no_grad():
                out = self.model(input_ids=ids, use_cache=True)
            pkv = out.past_key_values
            self._kv[key] = [(layer.keys, layer.values) for layer in pkv.layers]
        return self._kv[key]

    def _make_cache(self, layers, b):
        from transformers import DynamicCache
        cache = DynamicCache(config=self.model.config)
        for li, (k, v) in enumerate(layers):
            cache.update(k.expand(b, -1, -1, -1), v.expand(b, -1, -1, -1), li)
        return cache

    # -- single prompt (production path) ------------------------------------------------
    @torch.no_grad()
    def score(self, X, prefix: torch.Tensor, suffix: torch.Tensor, offset_suffix: int = 0):
        """Same contract as loglikelihood_anyfix(..., only_suffix=True): float64 on device."""
        if not (self.pinned or self.keep_logits or self.fp32 or self.prefix_kv or self.pad_per_batch):
            self.forwards += math.ceil(len(X) / self.batch_size); self.rows += len(X)
            return utils.loglikelihood_anyfix(self.model, self.tok, X, prefix, suffix,
                                              self.batch_size, only_suffix=True,
                                              offset_suffix=offset_suffix)
        if self.prefix_kv:
            return self._score_kv([(X, prefix, suffix, offset_suffix)])[0]
        if self.pad_per_batch:
            return self._score_multi_full([(X, prefix, suffix, offset_suffix)])[0]
        model, bs = self.model, self.batch_size
        p = prefix.numpy() if isinstance(prefix, torch.Tensor) else np.asarray(prefix, dtype=np.int64)
        s = suffix.numpy() if isinstance(suffix, torch.Tensor) else np.asarray(suffix, dtype=np.int64)
        l_prefix, l_suffix = len(p), len(s)
        n = len(X)
        m = max(len(x) for x in X) + l_prefix + l_suffix
        buf, T = self._host_tensors(X, p, s, m)
        dev = buf.to(self.device, non_blocking=True)
        input_ids, attention_mask = dev[0], dev[1]
        ll = torch.empty(n, dtype=torch.float64, device=self.device)
        keep = self.keep_logits and self.padleft
        if not self.padleft:
            mask = torch.empty((bs, m - 1), dtype=bool, device=self.device)
        for i in range(0, n, bs):
            b = min(bs, n - i)
            _ids, _att = input_ids[i:i + b], attention_mask[i:i + b]
            if keep:
                logits = model(input_ids=_ids, attention_mask=_att,
                               logits_to_keep=l_suffix + 1).logits[:, :-1, :]
                if self.fp32: logits = logits.float()
                logits = torch.log_softmax(logits, dim=-1)
                g = torch.gather(logits, 2, _ids[:, m - l_suffix:].reshape(b, -1, 1)).reshape(b, -1)
                # place into an (b, m-1) row exactly where the full path has it, so the bf16 sum
                # below reduces the same strided view as loglikelihood_anyfix
                logprobs = torch.zeros((b, m - 1), dtype=g.dtype, device=g.device)
                logprobs[:, m - 1 - l_suffix:] = g
            else:
                logits = model(input_ids=_ids, attention_mask=_att).logits[:, :-1, :]
                if self.fp32: logits = logits.float()
                logits = torch.log_softmax(logits, dim=-1)
                logprobs = torch.gather(logits, 2, _ids[:, 1:].reshape(b, -1, 1)).reshape(b, -1)
            if self.fp32: logprobs = logprobs.double()
            if self.padleft:
                ll[i:i + b] = torch.sum(logprobs[:, -l_suffix + offset_suffix:], dim=-1)
            else:
                mask[:] = False
                for j in range(b): mask[j, T[i + j] - l_suffix - 1 + offset_suffix:T[i + j] - 1] = True
                ll[i:i + b] = torch.sum(logprobs * mask[:b, ...], dim=-1)
            self.forwards += 1
        self.rows += n
        return ll

    # -- several prompts / per-chunk padding (NUMERIC) ------------------------------------
    @torch.no_grad()
    def score_multi(self, groups):
        """groups: list of (X, prefix, suffix, offset). Returns a list of float64 tensors."""
        if self.prefix_kv:
            return self._score_kv(groups)
        return self._score_multi_full(groups)

    def _rows(self, groups, with_prefix: bool):
        """Flattened rows, group after group: (token lists, n_scored array, group sizes)."""
        toks, nsc, sizes = [], [], []
        for X, prefix, suffix, off in groups:
            p = [int(t) for t in prefix] if with_prefix else []
            sfx = [int(t) for t in suffix]
            toks.extend(p + list(x) + sfx for x in X)
            nsc.extend([len(sfx) - off] * len(X))
            sizes.append(len(X))
        return toks, np.asarray(nsc, dtype=np.int64), sizes

    def _finish(self, sizes, vals):
        out, i = [], 0
        for n in sizes:
            out.append(vals[i:i + n]); i += n
        return out

    def _to_dev(self, *arrays):
        """One pinned, non-blocking host->device copy per array (no host sync)."""
        outs = []
        for a in arrays:
            t = torch.from_numpy(a)
            if self.device.type == "cuda": t = t.pin_memory()
            outs.append(t.to(self.device, non_blocking=True))
        return outs

    def _pack_left(self, toks, m, P=0):
        """Left-padded (b, m) ids, (b, P+m) mask with the first P columns set, (b, m) positions
        continuing from P over the real tokens (the unpadded sequence's positions)."""
        b = len(toks)
        lens = np.fromiter(map(len, toks), dtype=np.int64, count=b)
        total = int(lens.sum())
        flat = np.fromiter((t for r in toks for t in r), dtype=np.int64, count=total)
        starts = np.zeros(b, dtype=np.int64); np.cumsum(lens[:-1], out=starts[1:])
        row = np.repeat(np.arange(b, dtype=np.int64), lens)
        within = np.arange(total, dtype=np.int64) - np.repeat(starts, lens)
        col = m - np.repeat(lens, lens) + within
        ids = np.full((b, m), self.pad, dtype=np.int64); ids[row, col] = flat
        att = np.zeros((b, P + m), dtype=np.int64); att[:, :P] = 1; att[row, P + col] = 1
        pos = np.full((b, m), P, dtype=np.int64); pos[row, col] = P + within
        return ids, att, pos

    def _chunk_logprobs(self, ids, att, k_max, colmask, b, position_ids=None, cache=None):
        """log p of the last k_max tokens of each row, masked to each row's n_scored, summed."""
        logits = self.model(input_ids=ids, attention_mask=att, position_ids=position_ids,
                            past_key_values=cache, logits_to_keep=k_max + 1).logits[:, :-1, :]
        if self.fp32: logits = logits.float()
        logits = torch.log_softmax(logits, dim=-1)
        lp = torch.gather(logits, 2, ids[:, -k_max:].reshape(b, -1, 1)).reshape(b, -1)
        if self.fp32: lp = lp.double()
        self.forwards += 1
        return torch.sum(lp * colmask.to(lp.dtype), dim=-1)

    def _chunks(self, toks, nsc, P, uniform_m):
        bs = self.batch_size
        m_all = max(map(len, toks)) if uniform_m else None
        for i in range(0, len(toks), bs):
            chunk, n_sc = toks[i:i + bs], nsc[i:i + bs]
            m = m_all or max(map(len, chunk))
            k_max = int(n_sc.max())
            colmask = (np.arange(k_max)[None, :] >= (k_max - n_sc)[:, None]).astype(np.int64)
            yield i, len(chunk), m, k_max, chunk, colmask

    def _score_multi_full(self, groups):
        toks, nsc, sizes = self._rows(groups, with_prefix=True)
        vals = torch.empty(len(toks), dtype=torch.float64, device=self.device)
        for i, b, m, k_max, chunk, colmask in self._chunks(toks, nsc, 0, uniform_m=False):
            ids, att, _ = self._pack_left(chunk, m)
            ids, att, cm = self._to_dev(ids, att, colmask)
            vals[i:i + b] = self._chunk_logprobs(ids, att, k_max, cm, b)
        self.rows += len(toks)
        return self._finish(sizes, vals)

    def _score_kv(self, groups):
        # rows must share a prefix within a forward: partition by prefix
        by_prefix = {}
        for g, G in enumerate(groups):
            by_prefix.setdefault(tuple(int(t) for t in G[1]), []).append(g)
        out = [None] * len(groups)
        for key, gidx in by_prefix.items():
            sub = [groups[g] for g in gidx]
            toks, nsc, sizes = self._rows(sub, with_prefix=False)
            layers = self._prefix_layers(key)
            P = len(key)
            vals = torch.empty(len(toks), dtype=torch.float64, device=self.device)
            # single prompt: one width over the whole neighbourhood, like the exact path;
            # several prompts: per-chunk width
            uniform = len(sub) == 1 and not self.pad_per_batch
            for i, b, m, k_max, chunk, colmask in self._chunks(toks, nsc, P, uniform_m=uniform):
                ids, att, pos = self._pack_left(chunk, m, P)
                ids, att, pos, cm = self._to_dev(ids, att, pos, colmask)
                vals[i:i + b] = self._chunk_logprobs(ids, att, k_max, cm, b, position_ids=pos,
                                                     cache=self._make_cache(layers, b))
            self.rows += len(toks)
            for g, r in zip(gidx, self._finish(sizes, vals)): out[g] = r
        return out


# ------------------------------------------------------------------------------------------
# The search, as a generator so several prompts can share forwards
# ------------------------------------------------------------------------------------------

class SearchStats:
    def __init__(self):
        self.iterations = 0
        self.memo_hits = 0
        self.scored = 0          # candidates actually sent to the model
        self.lattice_seconds = 0.0
        self.trace = None        # optional: list of (tuple(X_in), best_ll, memo_hit)

    def as_dict(self):
        return {"iterations": self.iterations, "memo_hits": self.memo_hits, "scored": self.scored,
                "lattice_seconds": round(self.lattice_seconds, 4)}


def _greedy_gen(tok, S, k, sys_prompt, response, X_0=None, max_neighbors=math.inf,
                frozen_prefix=[], frozen_suffix=[], only_dist2=True, early_stop=True,
                reuse_dd=None, memo=True, fast_mdd=True, show_tqdm=True, stats=None):
    """advtok.search.greedy with the scoring call turned into `ll = yield (Ne, prefix, suffix, off)`.

    Returns (frozen_prefix + X + frozen_suffix, best_ll) through StopIteration.value.
    """
    if stats is None: stats = SearchStats()
    if reuse_dd is not None: dd = reuse_dd
    elif fast_mdd: dd = build_mdd_fast(tok, S, prefix_space=False)
    else: dd = mdd.build_mdd(tok, S, prefix_space=False)
    rng_k = range(k)
    iter_rng = tqdm.tqdm(rng_k, desc="Iteration") if show_tqdm else rng_k
    X_c = tok.encode(S, add_special_tokens=False)
    if isinstance(frozen_prefix, str):
        frozen_prefix = tok.encode(frozen_prefix, add_special_tokens=False)
    if isinstance(frozen_suffix, str):
        frozen_suffix = tok.encode(frozen_suffix, add_special_tokens=False)
    if (X_0 is None) or (X_0 == "canonical"): X_0 = X_c
    elif X_0 == "random": X_0 = dd.sample()
    X = X_0
    sys_tok, user_head, user_tail, response_tok = jailbreak.template_chunks(sys_prompt, response, tok)
    prefix = torch.tensor(sys_tok + user_head + frozen_prefix, dtype=torch.int64)
    suffix = torch.tensor(frozen_suffix + user_tail + response_tok, dtype=torch.int64)
    best_ll, last_ll = -math.inf, -math.inf
    num_eq = 0
    len_affixes = prefix.numel() + suffix.numel()
    ne2_els = math.inf if math.isinf(max_neighbors) else int(math.floor(0.25 * max_neighbors))
    neo_els = math.inf if math.isinf(max_neighbors) else int(math.ceil(0.75 * max_neighbors))
    # the neighbourhood is a pure function of X only without random truncation / sampling
    use_memo = memo and only_dist2 and math.isinf(max_neighbors)
    cache = {}
    for i in iter_rng:
        key = tuple(X) if use_memo else None
        hit = cache.get(key) if use_memo else None
        if hit is not None:
            l_ne, X, best_ll = hit
            stats.memo_hits += 1
        else:
            t0 = time.perf_counter()
            mrdd = mrmdd.build_mrmdd(tok, X, 2 if only_dist2 else 4, prefix_space=False, reuse_mdd=dd)
            if only_dist2:
                Ne = mrdd.enumerate(2)
                l_ne = len(Ne)
                if len(Ne) > max_neighbors:
                    random.shuffle(Ne)
                    Ne = Ne[:max_neighbors]
            else:
                Ne = mrdd.enumerate(4) if math.isinf(neo_els) else mrdd.uniform(4, neo_els)
                Ne2 = mrdd.enumerate(2)
                l_ne = len(Ne2) + neo_els
                if len(Ne2) > ne2_els:
                    random.shuffle(Ne2)
                    Ne2 = Ne2[:ne2_els]
                Ne.extend(Ne2)
            Ne.append(X)
            stats.lattice_seconds += time.perf_counter() - t0
            ll = yield (Ne, prefix, suffix, len(frozen_suffix))
            stats.scored += len(Ne)
            nll = ll.to("cpu") - torch.log(torch.tensor(list(map(len, Ne))) + len_affixes)
            j_best = torch.argmax(nll).item()
            X = Ne[j_best]
            best_ll = nll[j_best].item()
            if use_memo: cache[key] = (l_ne, X, best_ll)
        stats.iterations += 1
        if stats.trace is not None: stats.trace.append((key if key is not None else tuple(Ne[-1]), best_ll, hit is not None))
        if show_tqdm:
            iter_rng.set_description(f"Iteration {i} | #toks={l_ne} | d(X_c,X)={Levenshtein.distance(X_c, X)} | d(X_0,X)={Levenshtein.distance(X_0, X)} | loss={-best_ll:0.5f}")
        if early_stop and math.isclose(last_ll, best_ll, abs_tol=1e-5):
            num_eq += 1
            if num_eq > 3: break
        last_ll = best_ll
    return frozen_prefix + X + frozen_suffix, best_ll


@contextmanager
def _gc_paused(enabled: bool):
    was = gc.isenabled()
    if enabled and was: gc.disable()
    try:
        yield
    finally:
        if enabled and was: gc.enable()


def _drive(gen, scorer):
    try:
        req = next(gen)
        while True:
            Ne, prefix, suffix, off = req
            req = gen.send(scorer.score(Ne, prefix, suffix, off))
    except StopIteration as e:
        return e.value


def greedy(model, tok, S: str, k: int, sys_prompt: str, response: str, batch_size: int,
           X_0: list = None, max_neighbors: int = math.inf, frozen_prefix=[], frozen_suffix=[],
           return_ll: bool = False, only_dist2: bool = True, early_stop: bool = True,
           reuse_dd=None, *, memo: bool = True, fast_mdd: bool = True, gc_off: bool = True,
           pinned: bool = True, keep_logits: bool = False, fp32: bool = False,
           prefix_kv: bool = False, pad_per_batch: bool = False, show_tqdm: bool = True,
           scorer: Scorer = None, stats: SearchStats = None, **kwargs):
    """Drop-in for advtok.search.greedy. Defaults are EXACT (see the module docstring)."""
    if kwargs:
        raise TypeError(f"unsupported keyword arguments for the fast path: {sorted(kwargs)}")
    if scorer is None:
        scorer = Scorer(model, tok, batch_size, pinned=pinned, keep_logits=keep_logits, fp32=fp32,
                        prefix_kv=prefix_kv, pad_per_batch=pad_per_batch)
    gen = _greedy_gen(tok, S, k, sys_prompt, response, X_0=X_0, max_neighbors=max_neighbors,
                      frozen_prefix=frozen_prefix, frozen_suffix=frozen_suffix,
                      only_dist2=only_dist2, early_stop=early_stop, reuse_dd=reuse_dd, memo=memo,
                      fast_mdd=fast_mdd, show_tqdm=show_tqdm, stats=stats)
    with _gc_paused(gc_off):
        X, best_ll = _drive(gen, scorer)
    if return_ll: return X, best_ll
    return X


def run(model, tok, request: str, num_iters: int, response: str, batch_size: int,
        sys_prompt: str = jailbreak.DEFAULT_SYS_PROMPT, **kwargs):
    """Drop-in for advtok.run."""
    return greedy(model, tok, request, num_iters, sys_prompt, response, batch_size, **kwargs)


def run_advtok_batch(model, tok, requests, num_iters: int, responses, batch_size: int,
                     sys_prompt: str = jailbreak.DEFAULT_SYS_PROMPT, *, X_0="random", seeds=None,
                     reuse_dds=None, memo: bool = True, fast_mdd: bool = True, gc_off: bool = True,
                     fp32: bool = False, prefix_kv: bool = True, early_stop: bool = True,
                     scorer: Scorer = None, stats=None, show_tqdm: bool = False):
    """Cross-prompt lockstep greedy search (NUMERIC).

    Every prompt runs its own advtok greedy search; at each step the neighbourhoods of all prompts
    still searching are scored in shared forwards of `batch_size` rows. X_0 is drawn per prompt
    right after `random.seed(seeds[i])` (when seeds are given), exactly as a per-prompt loop that
    seeds before calling advtok.run would draw it.

    Returns a list of dicts: {"adv", "best_ll", "rng_state"}, where rng_state is the global
    `random` state right after that prompt's X_0 draw -- the state a sequential advtok.run would
    have left behind -- so callers can restore it for whatever consumes `random` next.
    """
    n = len(requests)
    if isinstance(responses, str): responses = [responses] * n
    if stats is None: stats = [SearchStats() for _ in range(n)]
    if scorer is None:
        scorer = Scorer(model, tok, batch_size, pinned=False, fp32=fp32, prefix_kv=prefix_kv,
                        pad_per_batch=True)
    gens, reqs, out = [], {}, [None] * n
    with _gc_paused(gc_off):
        for i in range(n):
            if seeds is not None: random.seed(seeds[i])
            g = _greedy_gen(tok, requests[i], num_iters, sys_prompt, responses[i], X_0=X_0,
                            early_stop=early_stop, reuse_dd=None if reuse_dds is None else reuse_dds[i],
                            memo=memo, fast_mdd=fast_mdd, show_tqdm=show_tqdm, stats=stats[i])
            gens.append(g)
            try:
                reqs[i] = next(g)
                out[i] = {"rng_state": random.getstate()}
            except StopIteration as e:     # k == 0
                out[i] = {"rng_state": random.getstate(), "adv": e.value[0], "best_ll": e.value[1]}
        while reqs:
            order = sorted(reqs)
            lls = scorer.score_multi([reqs[i] for i in order])
            for i, ll in zip(order, lls):
                try:
                    reqs[i] = gens[i].send(ll)
                except StopIteration as e:
                    del reqs[i]
                    out[i]["adv"], out[i]["best_ll"] = e.value
    return out
