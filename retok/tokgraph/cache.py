"""Bounded caches for lattices and tempered targets.

:class:`~stochtok.graph.TokenizationGraph` construction scans a byte trie over
every position of the input, and the samplers in :mod:`stochtok.sampler` rebuild
it once per drawn sample (``sampler.py:112``, ``sampler.py:364``) and recompute
:meth:`TokenizationGraph.path_counts` inside the sample loop
(``sampler.py:573``). Training draws ``K`` tokenizations of the same string per
step and revisits every string once per epoch, so without caching the CPU side
becomes the bottleneck before the GPU does.

A cache instance is **not** thread-safe or process-shared by design: keep one per
dataloader worker so it stays lock-free, and seed each worker's RNG separately.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Sequence

from .graph import TokenizationGraph
from .targets import CostKind, TemperedTarget
from .vocabulary import (
    AlignedVocabulary,
    SurfaceVocabulary,
    TokenizerVocabulary,
    cached_vocabulary,
)

DEFAULT_MAX_BYTES = 8_000_000


@dataclass
class CacheStats:
    """Graph-cache and target-cache counters, kept separate on purpose.

    A single ``hit_rate`` over both caches would be ambiguous, because one
    target miss normally produces one graph hit. ``hit_rate`` therefore refers to
    targets, which is the lookup the training loop actually performs.
    """

    hits: int = 0
    misses: int = 0
    target_hits: int = 0
    target_misses: int = 0
    evictions: int = 0
    cached_bytes: int = 0
    entries: int = 0

    def as_dict(self) -> dict[str, float]:
        graph_total = self.hits + self.misses
        target_total = self.target_hits + self.target_misses
        return {
            "graph_hits": float(self.hits),
            "graph_misses": float(self.misses),
            "graph_hit_rate": (self.hits / graph_total) if graph_total else 0.0,
            "target_hits": float(self.target_hits),
            "target_misses": float(self.target_misses),
            "hit_rate": (self.target_hits / target_total) if target_total else 0.0,
            "evictions": float(self.evictions),
            "cached_bytes": float(self.cached_bytes),
            "entries": float(self.entries),
        }


TargetKey = tuple[bytes, float, str, tuple[bytes, ...] | None]


@dataclass
class GraphCache:
    """LRU cache over lattices and tempered targets, bounded by cached bytes.

    ``max_bytes`` bounds the summed byte length of the cached input strings, not
    the true heap footprint. It is a proxy: graph size is linear in the input
    length for a fixed vocabulary, so bounding total input bytes bounds memory
    up to a constant factor, and it is cheap and predictable to compute.
    """

    vocabulary: AlignedVocabulary | SurfaceVocabulary
    max_bytes: int = DEFAULT_MAX_BYTES
    _graphs: "OrderedDict[bytes, TokenizationGraph]" = field(
        default_factory=OrderedDict, repr=False
    )
    _targets: "OrderedDict[TargetKey, TemperedTarget]" = field(
        default_factory=OrderedDict, repr=False
    )
    stats: CacheStats = field(default_factory=CacheStats)

    def __post_init__(self) -> None:
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be positive")

    @classmethod
    def for_tokenizer(
        cls, tokenizer, *, max_bytes: int = DEFAULT_MAX_BYTES
    ) -> "GraphCache":
        """Build a single-tokenizer cache, matching the grouped sampler's setup."""
        return cls(
            vocabulary=SurfaceVocabulary(cached_vocabulary(tokenizer)),
            max_bytes=max_bytes,
        )

    @property
    def tokenizer_vocabulary(self) -> TokenizerVocabulary:
        return self.vocabulary.vocabularies[0]

    # ------------------------------------------------------------------ graphs

    def graph(self, text: bytes | str) -> TokenizationGraph:
        raw = text.encode("utf-8") if isinstance(text, str) else text
        existing = self._graphs.get(raw)
        if existing is not None:
            self._graphs.move_to_end(raw)
            self.stats.hits += 1
            return existing
        self.stats.misses += 1
        graph = TokenizationGraph(raw, self.vocabulary)
        self._graphs[raw] = graph
        self.stats.cached_bytes += len(raw)
        self.stats.entries = len(self._graphs)
        self._evict()
        return graph

    # ----------------------------------------------------------------- targets

    def target(
        self,
        text: bytes | str,
        *,
        beta: float,
        cost: CostKind | str = CostKind.DISTANCE,
        canonical_surfaces: Sequence[bytes] | None = None,
    ) -> TemperedTarget:
        raw = text.encode("utf-8") if isinstance(text, str) else text
        cost = CostKind(cost)
        canonical = (
            tuple(canonical_surfaces) if canonical_surfaces is not None else None
        )
        key: TargetKey = (raw, float(beta), cost.value, canonical)
        existing = self._targets.get(key)
        if existing is not None:
            self._targets.move_to_end(key)
            # A target hit must also refresh the graph it holds, or a hot string's
            # lattice can be evicted from under its own cached targets.
            if raw in self._graphs:
                self._graphs.move_to_end(raw)
            self.stats.target_hits += 1
            return existing
        self.stats.target_misses += 1
        target = TemperedTarget(
            self.graph(raw),
            beta=beta,
            cost=cost,
            canonical_surfaces=canonical,
        )
        self._targets[key] = target
        self._evict()
        return target

    def canonical_target(
        self,
        text: str,
        *,
        beta: float,
        cost: CostKind | str = CostKind.DISTANCE,
    ) -> TemperedTarget:
        """As :meth:`target`, deriving the canonical surfaces from the tokenizer.

        Only ``CostKind.DISTANCE`` needs them, but they are also what
        :meth:`TemperedTarget.canonical_log_prob` and the distance statistics
        require, so they are attached for both costs.
        """
        _ids, surfaces = self.tokenizer_vocabulary.canonical_surfaces(text)
        return self.target(
            text,
            beta=beta,
            cost=cost,
            canonical_surfaces=surfaces,
        )

    # ---------------------------------------------------------------- eviction

    def _evict(self) -> None:
        while self.stats.cached_bytes > self.max_bytes and self._graphs:
            oldest, _graph = self._graphs.popitem(last=False)
            self.stats.cached_bytes -= len(oldest)
            self.stats.evictions += 1
            for key in [key for key in self._targets if key[0] == oldest]:
                del self._targets[key]
        self.stats.entries = len(self._graphs)

    def clear(self) -> None:
        self._graphs.clear()
        self._targets.clear()
        self.stats = CacheStats()
