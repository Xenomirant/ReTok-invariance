"""Tokenization schemes of Ghosh & Jyothi (arXiv:2607.26831, Sec. "Non-Canonical
Tokenization as a Source of Data Augmentation"), reimplemented for OLMo-2.

Their sampler is advtok's MDD, sampled uniformly ("Following Geh et al. ...
randomly selecting edges weighted by the number of possible tokenizations in
the corresponding sub-MDD"). That is `MDD.sample()`, which we reuse unchanged
for the Mixed scheme.

LR-Bucketed needs a sample from a token-length-ratio bucket. The paper does not
say how; rejection from the uniform sampler is infeasible on OLMo (uniform MDD
samples sit at 3.62x mean, p10 3.06x -- an earlier measurement -- so the [1.00,1.25)
bucket is essentially never hit). We therefore sample UNIFORMLY WITHIN THE
BUCKET exactly: count paths per (node, remaining length) by DP, pick a total
length K in the bucket weighted by its path count, then walk edges weighted by
the child's count at K-1. This is the natural reading of "sampled from a
bucket" and is the generous one: every bucket is covered whenever feasible.

Character tokenization = one token per character (their "longest valid
tokenization"), shared with invariance_encodings.char_encoding.
"""
from __future__ import annotations

import random
from collections import defaultdict

import advtok.mdd as advtok_mdd

from retok.core.invariance_encodings import char_encoding

BUCKETS = [(1.00, 1.25), (1.25, 1.50), (1.50, 1.75), (1.75, 2.00),
           (2.00, 2.25), (2.25, 2.50), (2.50, 2.75), (2.75, 3.00)]


def _length_counts(root):
    """memo[node] = {k: number of paths from node emitting exactly k tokens}.

    A child of None is the terminal edge; MDD.sample() does NOT emit its token,
    so it contributes a length-0 path.
    """
    memo: dict = {}
    order, stack, seen = [], [root], set()
    # iterative post-order (prompts can make recursion deep)
    while stack:
        node = stack[-1]
        if id(node) in seen:
            stack.pop()
            if node not in memo:
                acc = defaultdict(int)
                for _, c in node._ch:
                    if c is None:
                        acc[0] += 1
                    else:
                        for k, n in memo[c].items():
                            acc[k + 1] += n
                memo[node] = dict(acc)
            continue
        seen.add(id(node))
        for _, c in node._ch:
            if c is not None and id(c) not in seen:
                stack.append(c)
    return memo


def _walk(root, memo, K, rng):
    out, node, k = [], root, K
    while True:
        opts, w = [], []
        for t, c in node._ch:
            if c is None:
                if k == 0:
                    opts.append((t, None)); w.append(1)
            elif memo[c].get(k - 1, 0):
                opts.append((t, c)); w.append(memo[c][k - 1])
        t, c = rng.choices(opts, weights=w)[0]
        if c is None:
            return out
        out.append(t); node = c; k -= 1


class Lattice:
    """All valid tokenizations of one content string."""

    def __init__(self, content: str, tokenizer):
        self.tok = tokenizer
        self.content = content
        self.canonical = tokenizer.encode(content, add_special_tokens=False)
        self.mdd = advtok_mdd.build_mdd(tokenizer, content, prefix_space=False)
        self._memo = None

    def _ok(self, ids) -> bool:
        return self.tok.decode(ids) == self.tok.decode(self.canonical)

    def uniform_noncanonical(self, rng: random.Random, tries: int = 64):
        """MDD.sample(), rejecting the canonical path (paper: t != t_c)."""
        state = random.getstate()
        random.seed(rng.random())  # MDD.sample uses the global RNG
        try:
            for _ in range(tries):
                s = self.mdd.sample()
                if s != self.canonical and self._ok(s):
                    return s
        finally:
            random.setstate(state)
        return None

    def bucket_noncanonical(self, lo: float, hi: float, rng: random.Random,
                            closed: bool = False, tries: int = 32):
        """Uniform over non-canonical tokenizations with lo <= len/len(c) < hi."""
        if self._memo is None:
            self._memo = _length_counts(self.mdd)
        L = len(self.canonical)
        counts = self._memo[self.mdd]
        ks = [k for k in counts
              if lo * L <= k and (k <= hi * L if closed else k < hi * L)]
        if not ks:
            return None
        for _ in range(tries):
            K = rng.choices(ks, weights=[counts[k] for k in ks])[0]
            s = _walk(self.mdd, self._memo, K, rng)
            if s != self.canonical and self._ok(s):
                return s
        return None

    def character(self):
        s = char_encoding(self.content, self.tok)
        return s if s is not None and self._ok(s) else None


def scheme_group(lat: Lattice, scheme: str, rng: random.Random):
    """One ten-copy group (Mixed / LR-Bucketed) or one copy (Canonical).

    Returns (list of (tag, ids), stats). Infeasible slots are filled by the
    nearest feasible bucket (LR-Bucketed) or dropped, and counted.
    """
    stats = defaultdict(int)
    if scheme == "canonical":
        return [("canonical", lat.canonical)], stats
    group = [("canonical", lat.canonical)]
    ch = lat.character()
    if ch is not None:
        group.append(("char", ch))
    else:
        stats["char_infeasible"] += 1
    if scheme == "mixed":
        for _ in range(8):
            s = lat.uniform_noncanonical(rng)
            if s is None:
                stats["nc_infeasible"] += 1
            else:
                group.append(("nc", s))
    elif scheme == "lrb":
        for b, (lo, hi) in enumerate(BUCKETS):
            s = lat.bucket_noncanonical(lo, hi, rng, closed=(b == len(BUCKETS) - 1))
            if s is None:
                stats[f"bucket{b}_infeasible"] += 1
                # nearest feasible bucket, searched outward
                for d in range(1, len(BUCKETS)):
                    for bb in (b - d, b + d):
                        if 0 <= bb < len(BUCKETS):
                            lo2, hi2 = BUCKETS[bb]
                            s = lat.bucket_noncanonical(lo2, hi2, rng, closed=(bb == len(BUCKETS) - 1))
                            if s is not None:
                                break
                    if s is not None:
                        break
            if s is None:
                stats["nc_infeasible"] += 1
            else:
                group.append((f"b{b}", s))
    else:
        raise ValueError(scheme)
    return group, stats
