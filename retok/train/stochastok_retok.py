"""Faithful StochasTok retokenization (Sims et al., arXiv:2506.01687).

The algorithm, verbatim from the paper and matching both in-repo references
(`stochtok.sampler._sample_pair_splits`, `stochastok_rlvr.tokinv.moves.stochastok`):

    for _ in range(round(p * len(ids))):
        i = rng.randrange(len(ids))          # ONE random position
        options = split_options(ids[i])      # all in-vocab 2-way splits
        if options:                          # skip if none -- do NOT retry
            ids[i:i+1] = rng.choice(options)

Three properties that a careless reimplementation loses, all preserved here:

  * SPLITS ONLY. Never merges, never boundary shifts. Every applied move adds
    exactly one token, so sequence length inflates.
  * IT COMPOUNDS. A token produced by an earlier split can be selected and
    split again; this is what gives StochasTok its heavy-fragmentation tail.
  * ONE ATTEMPT PER DRAW. An unsplittable position is skipped, not retried at
    another index. Retrying would raise the effective rate above p.

PROTECTED SPANS. The paper operates on plain pretraining text. In a chat
setting the template scaffolding is an artifact of our setup, and on OLMo it is
NOT protected by `all_special_ids`: `<|user|>` and `<|assistant|>` tokenize as
ordinary text (`<`, `|`, `user`, `|`, `>\\n`), so an unguarded sampler will
happily split `user` -> `us` + `er`. Byte-identity survives, but the role
markers stop being the tokens the model was aligned on, which is a different
intervention from the one being tested. Scaffolding is therefore pinned by
default and only the content span and the response are retokenized -- the same
choice `stochastok_rlvr` made ("PROTECTED TOKENS ... an unguarded sampler
will").
"""
from __future__ import annotations

import random
from functools import lru_cache


class SplitTable:
    """All in-vocabulary 2-way splits of each token's surface, memoised."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self._cache: dict[int, tuple[tuple[int, int], ...]] = {}

    def options(self, token_id: int) -> tuple[tuple[int, int], ...]:
        hit = self._cache.get(token_id)
        if hit is not None:
            return hit
        surface = self.tok.decode([token_id])
        out = []
        if len(surface) >= 2:
            for cut in range(1, len(surface)):
                left = self.tok.encode(surface[:cut], add_special_tokens=False)
                right = self.tok.encode(surface[cut:], add_special_tokens=False)
                if len(left) == 1 and len(right) == 1:
                    # Round-trip guard: the pair must reproduce the surface.
                    if self.tok.decode(left + right) == surface:
                        out.append((left[0], right[0]))
        self._cache[token_id] = tuple(out)
        return self._cache[token_id]


def retokenize(ids, table: SplitTable, rng: random.Random, p: float,
               protect: set[int] | None = None):
    """Return (new_ids, n_applied, n_attempted). Surface is preserved exactly."""
    out = list(ids)
    protect = protect or set()
    attempts = round(p * len(ids))
    applied = 0
    for _ in range(attempts):
        if not out:
            break
        i = rng.randrange(len(out))
        if out[i] in protect:
            continue
        options = table.options(out[i])
        if not options:
            continue
        out[i:i + 1] = list(options[rng.randrange(len(options))])
        applied += 1
    return out, applied, attempts


def retokenize_spans(prefix_ids, content_ids, suffix_ids, answer_ids,
                     table, rng, p, protect=None):
    """Retokenize ONLY the content span and the answer; pin the scaffolding."""
    c, ca, cn = retokenize(content_ids, table, rng, p, protect)
    a, aa, an = retokenize(answer_ids, table, rng, p, protect)
    return (list(prefix_ids) + c + list(suffix_ids), a,
            {"applied": ca + aa, "attempted": cn + an,
             "content_tokens_before": len(content_ids), "content_tokens_after": len(c),
             "answer_tokens_before": len(answer_ids), "answer_tokens_after": len(a)})
