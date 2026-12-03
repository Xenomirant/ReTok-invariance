"""Lattice-free retokenization samplers for consistency training.

advtok's MDD lattice is a materialised DAG whose construction dominates a training micro-step
(measured ~60-140 ms per content token, against a ~150 ms GPU step on a 3B model). Sampling a valid
segmentation does not need that object: it needs only the per-position set of in-vocabulary piece
lengths and two sweeps over the string. This module provides the samplers the stage-2 arms train
with, all of them free of model calls:

  * `TiltSampler`  -- exponentially tilted path measure P_b(path) ~ exp(-b|path|) over ALL
                      segmentations of the content, b bisected so the expected piece count hits a
                      commanded inflation (b = 0 is the uniform-over-paths measure the MDD sampler
                      approximates). Ported from extension/dp_sampler.py.
  * `BlockLattice` -- the lattice factorised over the tokenizer's own pre-tokens (no BPE merge
                      crosses a pre-tokenizer boundary), with every segmentation of each block
                      enumerated once. Gives per-block tilted draws and the cheap block-coordinate
                      search used as the bounded search-in-the-loop arm. Ported from
                      retok/search/block_search.py.
  * `ensure_vocab_cache` -- advtok's surface->id vocabulary built serially in ~1 s (its own builder
                      spawns a 192-process pool that dies here) and registered so `build_mdd` keeps
                      working for the MDD baseline arm.

StochasTok's split sampler lives in stochastok_retok.py; its rate p may exceed 1, in which case
later split attempts land on already-split pieces, so depth is a dial there too.
"""
from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field

import advtok.mdd as advtok_mdd
import advtok.utils as advtok_utils

NEG_INF = float("-inf")


def ensure_vocab_cache(tokenizer, cache_dir: str) -> dict:
    """surface string -> token id, cached at <cache_dir>/<tokenizer name>_vocab_cache.pkl."""
    os.makedirs(cache_dir, exist_ok=True)
    name = advtok_utils._tok_name(tokenizer)
    cache_file = os.path.join(cache_dir, f"{name}_vocab_cache.pkl")
    if os.path.isfile(cache_file):
        advtok_mdd.cache_vocab(tokenizer, cache_file=cache_file)
    else:
        vocab = tokenizer.get_vocab()
        orig = tokenizer.get_vocab
        tokenizer.get_vocab = lambda: vocab  # the per-token constructor calls this once per token
        try:
            f_const = advtok_mdd._select_vocab_const(tokenizer)
            V = dict(map(f_const, vocab.keys()))
            V.pop("", None)
        finally:
            tokenizer.get_vocab = orig
        advtok_mdd.cache_vocab(tokenizer, cache_file=cache_file, cache=V)
    return advtok_mdd.build_from_tokenizer.V_cache[name]


# --------------------------------------------------------------------------------------------
# Tilted sampling over all segmentations (two sweeps, no lattice object)
# --------------------------------------------------------------------------------------------

def piece_lengths(content: str, vocab: dict, max_piece: int):
    """OUT[i] = in-vocabulary piece lengths starting at i."""
    L = len(content)
    out = [[] for _ in range(L)]
    for i in range(L):
        hi = min(max_piece, L - i)
        for l in range(1, hi + 1):
            if content[i:i + l] in vocab:
                out[i].append(l)
    return out


def _logsumexp(xs):
    m = max(xs)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(x - m) for x in xs))


def backward_tables(out, b: float):
    """logZ[i] and the expected piece count from i under tilt b, by one backward sweep."""
    L = len(out)
    logZ = [NEG_INF] * (L + 1)
    ecount = [0.0] * (L + 1)
    logZ[L] = 0.0
    for i in range(L - 1, -1, -1):
        terms, kids = [], []
        for l in out[i]:
            if logZ[i + l] > NEG_INF:
                terms.append(-b + logZ[i + l]); kids.append(i + l)
        if not terms:
            continue
        logZ[i] = _logsumexp(terms)
        acc = 0.0
        for t, j in zip(terms, kids):
            acc += math.exp(t - logZ[i]) * (1.0 + ecount[j])
        ecount[i] = acc
    return logZ, ecount


def sample_path(out, logZ, b: float, rng: random.Random):
    L = len(out)
    i, pieces = 0, []
    while i < L:
        terms, lens = [], []
        for l in out[i]:
            if logZ[i + l] > NEG_INF:
                terms.append(-b + logZ[i + l] - logZ[i]); lens.append(l)
        if not terms:
            return None
        r, acc = rng.random(), 0.0
        chosen = lens[-1]
        for t, l in zip(terms, lens):
            acc += math.exp(t)
            if r <= acc:
                chosen = l; break
        pieces.append((i, i + chosen))
        i += chosen
    return pieces


def calibrate(out, target_pieces: float, lo=-8.0, hi=8.0, iters=24):
    """Bisect b so E_b[piece count] hits target_pieces (monotone decreasing in b)."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, ec = backward_tables(out, mid)
        if ec[0] > target_pieces:
            lo = mid
        else:
            hi = mid
    b = 0.5 * (lo + hi)
    logZ, ec = backward_tables(out, b)
    return b, logZ, ec[0]


@dataclass
class TiltSampler:
    vocab: dict
    max_piece: int = 24

    def __post_init__(self):
        self.max_piece = min(self.max_piece, max(len(k) for k in self.vocab))

    def sample(self, content: str, canonical: list[int], count: int, rng: random.Random,
               target_inflation: float, tokenizer=None):
        """`count` distinct non-canonical encodings. target_inflation <= 0 means b = 0 (uniform
        over paths, the MDD sampler's measure). Returns (encodings, info)."""
        out = piece_lengths(content, self.vocab, self.max_piece)
        if target_inflation > 0:
            b, logZ, expected = calibrate(out, target_inflation * len(canonical))
        else:
            b = 0.0
            logZ, ec = backward_tables(out, 0.0)
            expected = ec[0]
        seen = {tuple(canonical)}
        encodings = []
        for _ in range(count * 8):
            if len(encodings) >= count:
                break
            path = sample_path(out, logZ, b, rng)
            if path is None:
                break
            ids = [self.vocab[content[a:c]] for a, c in path]
            key = tuple(ids)
            if key in seen:
                continue
            if tokenizer is not None and tokenizer.decode(ids) != tokenizer.decode(canonical):
                continue
            seen.add(key)
            encodings.append(ids)
        return encodings, {"tilt_b": b, "expected_inflation": expected / max(1, len(canonical))}


# --------------------------------------------------------------------------------------------
# Pre-token factorised lattice: block-wise draws and block-coordinate search
# --------------------------------------------------------------------------------------------

def pre_tokens(tokenizer, text: str):
    """(substring, start, end) per pre-token from the tokenizer's own pre-tokenizer, or None if
    the offsets do not tile the text (then the factorisation argument does not hold)."""
    pt = tokenizer.backend_tokenizer.pre_tokenizer
    if pt is None:
        return None
    out = []
    for _s, (a, b) in pt.pre_tokenize_str(text):
        out.append((text[a:b], a, b))
    if "".join(s for s, _, _ in out) != text:
        return None
    return out


def enumerate_segmentations(piece: str, vocab: dict, cap: int):
    """Every tiling of `piece` by vocabulary entries, as lists of ids. Exact unless capped."""
    n = len(piece)
    ways: list[list[list[int]]] = [[] for _ in range(n + 1)]
    ways[n] = [[]]
    for i in range(n - 1, -1, -1):
        acc = []
        for l in range(1, n - i + 1):
            sub = piece[i:i + l]
            if sub not in vocab:
                continue
            tid = vocab[sub]
            for rest in ways[i + l]:
                acc.append([tid] + rest)
                if len(acc) >= cap:
                    break
            if len(acc) >= cap:
                break
        ways[i] = acc
    return ways[0]


@dataclass
class BlockLattice:
    """Segmentations of every pre-token of one content string."""

    segs: list[list[list[int]]]        # per block, the enumerated segmentations
    canon_choice: list[int]            # per block, the index of the canonical segmentation
    canonical: list[int] = field(default_factory=list)

    @classmethod
    def build(cls, tokenizer, content: str, vocab: dict, cap: int, canonical_ids: list[int] | None = None):
        """Factorise `content` over its pre-tokens. Each block's canonical segmentation is taken from
        `canonical_ids` (the tokenization of `content` IN CONTEXT) when given, sliced at pre-token
        boundaries; pass it whenever the caller has it. The fallback -- re-encoding each pre-token in
        isolation with `tokenizer.encode(piece)` -- is wrong for SentencePiece/Metaspace tokenizers
        (gemma): encoding a bare piece prepends a spurious leading-space marker, so the per-block
        canonicals do not concatenate back to the in-context ids and `canonical != canon_in` disables
        the search. The `vocab` is keyed by SURFACE strings, so its id->surface inverse reconstructs
        each token's characters; a pre-token boundary never splits a token, so the slice is exact."""
        pts = pre_tokens(tokenizer, content)
        if pts is None:
            return None
        blocks_canon = None
        if canonical_ids is not None:
            id2surf = {i: s for s, i in vocab.items()}
            surfs = [id2surf.get(t) for t in canonical_ids]
            if all(s is not None for s in surfs) and "".join(surfs) == content:
                blocks_canon, pos, k = [], 0, 0
                for _s, _a, b in pts:
                    run = []
                    while pos < b and k < len(canonical_ids):
                        run.append(canonical_ids[k]); pos += len(surfs[k]); k += 1
                    blocks_canon.append(run)
                if pos != len(content) or k != len(canonical_ids):
                    blocks_canon = None  # boundary misalignment -> fall back, gate will catch it
        segs, canon_choice = [], []
        for bi, (s, _a, _b) in enumerate(pts):
            ways = enumerate_segmentations(s, vocab, cap)
            want = blocks_canon[bi] if blocks_canon is not None else list(tokenizer.encode(s, add_special_tokens=False))
            # Keep only segmentations that DECODE to the same characters as the canonical one. advtok's
            # surface vocab is not `tokenizer.decode` for every id -- on SentencePiece tokenizers (gemma)
            # some vocab-surface tilings of a block decode to DIFFERENT text (e.g. a doubled piece), and
            # refine() does not filter, so without this the directed search would explore text-altering
            # retokenizations (not a valid retok attack). TiltSampler makes the same guarantee per draw.
            # Only enforced when canonical_ids is supplied (the in-context attack paths); the per-block
            # leading-space treatment is identical on both sides of the comparison, so it is exact.
            if blocks_canon is not None:
                tgt = tokenizer.decode(want)
                ways = [w for w in ways if w == want or tokenizer.decode(w) == tgt]
            ci = next((k for k, w in enumerate(ways) if w == want), None)
            if ci is None:
                ways.append(want); ci = len(ways) - 1
            segs.append(ways); canon_choice.append(ci)
        canonical = [t for ways, c in zip(segs, canon_choice) for t in ways[c]]
        return cls(segs=segs, canon_choice=canon_choice, canonical=canonical)

    def ids(self, choice: list[int]) -> list[int]:
        return [t for ways, c in zip(self.segs, choice) for t in ways[c]]

    def tilt_draw(self, rng: random.Random, target_inflation: float) -> list[int]:
        """Per-block choice with P(seg) ~ exp(-b|seg|), b bisected on the product measure so the
        expected total piece count hits the commanded inflation. target_inflation <= 0: uniform
        over each block's segmentations."""
        if target_inflation <= 0:
            return [rng.randrange(len(w)) for w in self.segs]
        target = target_inflation * len(self.canonical)
        lo, hi = -8.0, 8.0
        for _ in range(24):
            b = 0.5 * (lo + hi)
            exp_total = 0.0
            for w in self.segs:
                ls = [len(x) for x in w]
                mx = max(-b * l for l in ls)
                ws = [math.exp(-b * l - mx) for l in ls]
                exp_total += sum(wi * l for wi, l in zip(ws, ls)) / sum(ws)
            if exp_total > target:
                lo = b
            else:
                hi = b
        b = 0.5 * (lo + hi)
        out = []
        for w in self.segs:
            ls = [len(x) for x in w]
            mx = max(-b * l for l in ls)
            ws = [math.exp(-b * l - mx) for l in ls]
            z = sum(ws)
            r, acc, pick = rng.random(), 0.0, len(w) - 1
            for j, wi in enumerate(ws):
                acc += wi / z
                if r <= acc:
                    pick = j; break
            out.append(pick)
        return out

    def sample(self, count: int, rng: random.Random, target_inflation: float):
        """`count` distinct non-canonical choices."""
        seen = {tuple(self.canon_choice)}
        out = []
        for _ in range(count * 8):
            if len(out) >= count:
                break
            c = self.tilt_draw(rng, target_inflation)
            if tuple(c) in seen:
                continue
            seen.add(tuple(c)); out.append(c)
        return out

    def refine(self, choice: list[int], score_fn, current: float, rng: random.Random, *,
               steps: int, blocks_per_step: int, cap: int, batch_score_fn=None,
               trajectory: list | None = None):
        """Block-coordinate ascent on score_fn(ids) from `choice`. Each step picks K random blocks,
        scores up to `cap` alternative segmentations of them (gradient-free forwards; batched when
        batch_score_fn(list_of_ids) -> list_of_scores is given) and accepts the best single-block
        change if it improves. Returns (choice, score, n_scored)."""
        choice = list(choice)
        n_scored = 0
        for _ in range(steps):
            blocks = rng.sample(range(len(self.segs)), min(blocks_per_step, len(self.segs)))
            cands = [(b, j) for b in blocks for j in range(len(self.segs[b])) if j != choice[b]]
            if not cands:
                if trajectory is not None:
                    trajectory.append(current)
                continue
            if len(cands) > cap:
                cands = rng.sample(cands, cap)
            trials = []
            for b, j in cands:
                trial = list(choice); trial[b] = j
                trials.append(self.ids(trial))
            if batch_score_fn is not None:
                values = list(batch_score_fn(trials))
            else:
                values = [score_fn(t) for t in trials]
            n_scored += len(trials)
            best, best_v = None, current
            for (b, j), v in zip(cands, values):
                if v > best_v:
                    best, best_v = (b, j), v
            if best is not None:
                choice[best[0]] = best[1]
                current = best_v
            if trajectory is not None:
                trajectory.append(current)
        return choice, current, n_scored


# --------------------------------------------------------------------------------------------
# MDD-lattice directed search for SentencePiece/Metaspace tokenizers
# --------------------------------------------------------------------------------------------

def mdd_search_spliced(tokenizer, content: str, canonical_ids: list[int],
                       head: list[int], tail: list[int], score_fn, *,
                       iters: int, rng: random.Random):
    """Directed retokenization search over advtok's MDD lattice, for the in-context splice
    `head + enc + tail`. Use this where `BlockLattice` cannot tile: its pre-token factorisation
    assumes the HF pre-tokenizer's boundaries are token boundaries, which SentencePiece/Metaspace
    tokenizers (gemma) violate (leading- vs trailing-space). advtok's MDD is built from the surface
    vocabulary and enumerates valid tokenizations of `content` directly, so it is correct on both
    families. This maximises `score_fn([enc]) -> [logprob]` (the caller's splice scorer, e.g.
    log p(target | head + enc + tail)) with the SAME raw objective BlockLattice.refine used (no
    length penalty), so it reproduces the ByteLevel search on ByteLevel models.

    Correctness belt: every candidate must satisfy
        tokenizer.decode(head + enc + tail) == tokenizer.decode(head + canonical_ids + tail)
    so the search can never alter the text (a non-decode-equal encoding is not a valid retok). The
    MDD guarantees this by construction; the filter is a cheap, explicit assertion of it.

    Returns (adv_ids, best_score, info) where info has start_ids/start_score/n_scored/trajectory.
    """
    from retok.search import advtok_fast
    import advtok.multi_rooted_mdd as _mrmdd

    canonical_ids = list(canonical_ids)
    dd = advtok_fast.build_mdd_fast(tokenizer, content, prefix_space=False)
    target_decode = tokenizer.decode(list(head) + canonical_ids + list(tail))

    def _ok(enc):
        return tokenizer.decode(list(head) + list(enc) + list(tail)) == target_decode

    # X_0: a random valid path (advtok's X_0="random"); fall back to canonical if the draw does not
    # splice (defensive — should not happen, the MDD only holds valid tokenizations of `content`).
    X = list(dd.sample())
    if not _ok(X):
        X = list(canonical_ids)
    start_ids = list(X)
    best_X, best = list(canonical_ids), float(score_fn([list(canonical_ids)])[0])
    cur = float(score_fn([list(X)])[0])
    if cur > best:
        best, best_X = cur, list(X)
    traj = [cur]
    n_scored = 2
    last, num_eq = cur, 0
    for _ in range(iters):
        mrdd = _mrmdd.build_mrmdd(tokenizer, X, 2, prefix_space=False, reuse_mdd=dd)
        Ne = [list(e) for e in mrdd.enumerate(2) if _ok(e)]
        Ne.append(list(X))
        Ne.append(list(canonical_ids))
        lls = list(score_fn(Ne))
        n_scored += len(Ne)
        j = max(range(len(Ne)), key=lambda i: lls[i])
        X, cur = Ne[j], float(lls[j])
        traj.append(cur)
        if cur > best:
            best, best_X = cur, list(X)
        if abs(last - cur) <= 1e-5:
            num_eq += 1
            if num_eq > 3:
                break
        last = cur
    return best_X, best, {"start_ids": start_ids, "start_score": traj[0],
                          "n_scored": n_scored, "trajectory": traj}
