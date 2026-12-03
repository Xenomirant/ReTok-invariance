from __future__ import annotations

import random
from dataclasses import dataclass

from .vocabulary import (
    AlignedToken,
    AlignedVocabulary,
    ByteTrie,
    SurfaceVocabulary,
    TokenSurfaceError,
)


@dataclass(frozen=True)
class Edge:
    end: int
    token: AlignedToken


class TokenizationGraph:
    """A compact DAG over byte positions in one input string."""

    def __init__(
        self,
        text: bytes,
        vocabulary: AlignedVocabulary | SurfaceVocabulary,
        *,
        trie: ByteTrie | None = None,
    ):
        self.text = text
        self.vocabulary = vocabulary
        trie = trie or vocabulary.trie
        self.edges = tuple(
            tuple(Edge(end, token) for end, token in trie.matches(text, start))
            for start in range(len(text))
        )

    def shortest_path(self, start: int = 0, stop: int | None = None) -> list[AlignedToken]:
        stop = len(self.text) if stop is None else stop
        distance = [stop + 1] * (stop + 1)
        choice: list[Edge | None] = [None] * (stop + 1)
        distance[stop] = 0
        for position in range(stop - 1, start - 1, -1):
            for edge in self.edges[position]:
                if edge.end > stop or distance[edge.end] + 1 >= distance[position]:
                    continue
                distance[position] = distance[edge.end] + 1
                choice[position] = edge
        if choice[start] is None:
            raise TokenSurfaceError(
                f"No shared tokenization covers input bytes [{start}:{stop}]"
            )
        path: list[AlignedToken] = []
        position = start
        while position < stop:
            edge = choice[position]
            if edge is None:
                raise TokenSurfaceError("Shared tokenization graph contains an unreachable suffix")
            path.append(edge.token)
            position = edge.end
        return path

    def path_counts(
        self,
        start: int,
        stop: int,
        max_segments: int,
    ) -> list[list[int]]:
        counts = [[0] * (max_segments + 1) for _ in range(stop + 1)]
        counts[stop][0] = 1
        for position in range(stop - 1, start - 1, -1):
            for edge in self.edges[position]:
                if edge.end > stop:
                    continue
                child = counts[edge.end]
                current = counts[position]
                for segments in range(1, max_segments + 1):
                    current[segments] += child[segments - 1]
        return counts

    def sample_segments(
        self,
        start: int,
        stop: int,
        segments: int,
        rng: random.Random,
        counts: list[list[int]] | None = None,
    ) -> list[AlignedToken]:
        counts = counts or self.path_counts(start, stop, segments)
        if segments < 1 or counts[start][segments] == 0:
            raise ValueError(
                f"No shared tokenization with {segments} segments covers bytes [{start}:{stop}]"
            )
        path: list[AlignedToken] = []
        position = start
        remaining = segments
        while position < stop:
            candidates: list[tuple[Edge, int]] = []
            total = 0
            for edge in self.edges[position]:
                if edge.end > stop:
                    continue
                weight = counts[edge.end][remaining - 1]
                if weight:
                    candidates.append((edge, weight))
                    total += weight
            selected = _weighted_choice(candidates, total, rng)
            path.append(selected.token)
            position = selected.end
            remaining -= 1
        return path

    def uniform_k_counts(
        self,
        canonical_surfaces: list[bytes],
        distance: int,
    ) -> tuple[list[list[int]], set[tuple[int, int, bytes]]]:
        canonical_edges: set[tuple[int, int, bytes]] = set()
        position = 0
        for surface in canonical_surfaces:
            end = position + len(surface)
            canonical_edges.add((position, end, surface))
            position = end

        stop = len(self.text)
        counts = [[0] * (distance + 1) for _ in range(stop + 1)]
        counts[stop][0] = 1
        for position in range(stop - 1, -1, -1):
            for edge in self.edges[position]:
                cost = int((position, edge.end, edge.token.surface) not in canonical_edges)
                for remaining in range(cost, distance + 1):
                    counts[position][remaining] += counts[edge.end][remaining - cost]
        return counts, canonical_edges

    def sample_uniform_k(
        self,
        canonical_surfaces: list[bytes],
        distance: int,
        rng: random.Random,
    ) -> list[AlignedToken]:
        counts, canonical_edges = self.uniform_k_counts(canonical_surfaces, distance)
        if distance < 0 or counts[0][distance] == 0:
            raise ValueError(
                f"No shared tokenization exists at Uniform-K distance {distance}"
            )

        path: list[AlignedToken] = []
        position = 0
        remaining = distance
        while position < len(self.text):
            candidates: list[tuple[Edge, int]] = []
            total = 0
            for edge in self.edges[position]:
                cost = int((position, edge.end, edge.token.surface) not in canonical_edges)
                if cost > remaining:
                    continue
                weight = counts[edge.end][remaining - cost]
                if weight:
                    candidates.append((edge, weight))
                    total += weight
            selected = _weighted_choice(candidates, total, rng)
            path.append(selected.token)
            cost = int(
                (position, selected.end, selected.token.surface) not in canonical_edges
            )
            remaining -= cost
            position = selected.end
        return path


def _weighted_choice(
    candidates: list[tuple[Edge, int]],
    total: int,
    rng: random.Random,
) -> Edge:
    if not candidates or total <= 0:
        raise RuntimeError("Attempted to sample from an empty tokenization state")
    draw = rng.randrange(total)
    cumulative = 0
    for edge, weight in candidates:
        cumulative += weight
        if draw < cumulative:
            return edge
    raise RuntimeError("Integer weighted sampling failed")
