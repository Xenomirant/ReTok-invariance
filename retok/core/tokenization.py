from __future__ import annotations

import math
import random
from dataclasses import dataclass

from retok.tokgraph.vocabulary import TokenSurfaceError, cached_vocabulary


@dataclass(frozen=True)
class LatticeToken:
    token_id: int
    surface: bytes


@dataclass(frozen=True)
class LatticeEdge:
    end: int
    token: LatticeToken


class TokenizationLattice:
    """All ordinary-token paths that decode to one exact byte string.

    Special tokens are deliberately outside the lattice. Callers append the
    model's terminal token after a path reaches the final byte position.
    """

    _TERMINALS = -1

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocabulary = cached_vocabulary(tokenizer)
        self._tokens_by_surface: dict[bytes, tuple[LatticeToken, ...]] = {}
        grouped: dict[bytes, list[LatticeToken]] = {}
        for token_id, surface in self.vocabulary.id_to_surface.items():
            if not surface:
                continue
            grouped.setdefault(surface, []).append(
                LatticeToken(token_id=token_id, surface=surface)
            )
        self._tokens_by_surface = {
            surface: tuple(sorted(tokens, key=lambda token: token.token_id))
            for surface, tokens in grouped.items()
        }

        self._trie: dict[int, dict] = {}
        for surface, tokens in self._tokens_by_surface.items():
            node = self._trie
            for byte in surface:
                node = node.setdefault(byte, {})
            node[self._TERMINALS] = tokens

    def graph(self, text: str) -> "LatticeGraph":
        raw = text.encode("utf-8")
        if not raw:
            raise ValueError("A tokenization lattice requires non-empty text")
        edges = tuple(self._matches(raw, start) for start in range(len(raw)))
        return LatticeGraph(
            text=text,
            raw=raw,
            edges=edges,
            vocabulary=self.vocabulary,
            tokens_by_surface=self._tokens_by_surface,
        )

    def _matches(
        self,
        raw: bytes,
        start: int,
    ) -> tuple[LatticeEdge, ...]:
        node = self._trie
        matches: list[LatticeEdge] = []
        for position in range(start, len(raw)):
            child = node.get(raw[position])
            if child is None:
                break
            node = child
            for token in node.get(self._TERMINALS, ()):
                matches.append(LatticeEdge(end=position + 1, token=token))
        return tuple(matches)


class LatticeGraph:
    def __init__(
        self,
        *,
        text: str,
        raw: bytes,
        edges: tuple[tuple[LatticeEdge, ...], ...],
        vocabulary,
        tokens_by_surface: dict[bytes, tuple[LatticeToken, ...]],
    ):
        self.text = text
        self.raw = raw
        self.edges = edges
        self.vocabulary = vocabulary
        self.tokens_by_surface = tokens_by_surface
        self._suffix_counts = self._count_suffixes()
        if self._suffix_counts[0] == 0:
            raise TokenSurfaceError(
                "No ordinary-token path reconstructs the requested text"
            )

    @property
    def path_count(self) -> int:
        return self._suffix_counts[0]

    @property
    def log_path_count(self) -> float:
        return math.log(self.path_count)

    @property
    def maximum_path_length(self) -> int:
        # Every ordinary token emits at least one byte.
        return len(self.raw)

    def canonical_path(self) -> list[int]:
        token_ids, surfaces = self.vocabulary.canonical_surfaces(self.text)
        if b"".join(surfaces) != self.raw:
            raise TokenSurfaceError(
                "Canonical token surfaces do not reconstruct the lattice text"
            )
        return token_ids

    def sample_uniform(self, rng: random.Random) -> list[int]:
        """Sample exactly uniformly over complete token-ID paths."""
        path: list[int] = []
        position = 0
        while position < len(self.raw):
            candidates = [
                (edge, self._suffix_counts[edge.end])
                for edge in self.edges[position]
                if self._suffix_counts[edge.end] > 0
            ]
            total = sum(weight for _, weight in candidates)
            if total <= 0:
                raise RuntimeError("Reached an unproductive lattice state")
            draw = rng.randrange(total)
            cumulative = 0
            selected = None
            for edge, weight in candidates:
                cumulative += weight
                if draw < cumulative:
                    selected = edge
                    break
            if selected is None:
                raise RuntimeError("Integer-weighted lattice sampling failed")
            path.append(selected.token.token_id)
            position = selected.end
        return path

    def sample_stochtok(
        self,
        rng: random.Random,
        *,
        expansion: float,
    ) -> tuple[list[int], int]:
        """Apply StochasTok's iterative random pair splitting."""
        if expansion < 0:
            raise ValueError("expansion must be non-negative")
        canonical_ids, canonical_surfaces = (
            self.vocabulary.canonical_surfaces(self.text)
        )
        path = [
            LatticeToken(token_id=token_id, surface=surface)
            for token_id, surface in zip(
                canonical_ids, canonical_surfaces, strict=True
            )
        ]
        attempts = math.ceil(expansion * len(path))
        successful = 0
        for _ in range(attempts):
            index = rng.randrange(len(path))
            pairs = self._split_pairs(path[index])
            if not pairs:
                continue
            left, right = rng.choice(pairs)
            path[index : index + 1] = (left, right)
            successful += 1
        token_ids = [token.token_id for token in path]
        self._validate(token_ids)
        return token_ids, successful

    def split_one_canonical_token(
        self, rng: random.Random
    ) -> tuple[list[int], int] | None:
        """Split exactly one canonical token into a left+right pair.

        Unlike sample_stochtok (which picks a random index and gives up if
        it has no valid split), this only chooses among indices that
        actually have one, so it always succeeds unless no canonical token
        in the whole text is splittable. Returns
        (perturbed_token_ids, split_index), where split_index is the
        canonical token position that was split — every canonical token
        boundary other than that one is untouched, so it stays a valid
        shared checkpoint between the canonical and perturbed sequences.
        """
        canonical_ids, canonical_surfaces = self.vocabulary.canonical_surfaces(
            self.text
        )
        path = [
            LatticeToken(token_id=token_id, surface=surface)
            for token_id, surface in zip(
                canonical_ids, canonical_surfaces, strict=True
            )
        ]
        splittable = [
            index for index in range(len(path)) if self._split_pairs(path[index])
        ]
        if not splittable:
            return None
        index = splittable[rng.randrange(len(splittable))]
        left, right = rng.choice(self._split_pairs(path[index]))
        path[index : index + 1] = (left, right)
        token_ids = [token.token_id for token in path]
        self._validate(token_ids)
        return token_ids, index

    def sample_at_distance(self, rng: random.Random, distance: int) -> list[int]:
        """Sample exactly uniformly among paths at exactly `distance` from canonical.

        Distance is edge-count: how many (start, end) breakpoints the path
        uses that the canonical path doesn't (matching stochtok's own
        `_edge_distance` convention). This is exact, unlike sample_stochtok's
        attempt-and-hope random pair-splitting — every path at the requested
        distance is equally likely, via the same weighted-walk technique
        sample_uniform uses, but weighted by a distance-indexed count table
        instead of the plain suffix-count table.

        Not every distance is reachable: canonical BPE segmentation is
        already "merge-maximal" (if two adjacent canonical tokens could
        merge into one vocabulary token, BPE's own construction would have
        used it), so a pure single-edge merge — distance 1 — is frequently
        impossible even though every larger distance is fine. Use
        sample_uniform_over_distance to sample only from distances that
        actually have a path, rather than assuming a contiguous range.
        """
        if distance < 0:
            raise ValueError("distance must be non-negative")
        breakpoints = self._canonical_breakpoints()
        table = self._count_by_distance(distance)
        if table[0][distance] <= 0:
            raise ValueError(f"No path exists at distance {distance}")
        return self._walk_at_distance(rng, distance, table, breakpoints)

    def sample_uniform_over_distance(
        self, rng: random.Random, max_distance: int
    ) -> tuple[list[int], int]:
        """Uniform over achievable distance, then uniform among paths there.

        Deliberately not the same distribution as sample_uniform, which puts
        almost all its mass on heavily-fragmented paths since there are
        combinatorially more of those — this instead treats every reachable
        distance value as equally likely first, then samples uniformly among
        the (typically far fewer) paths at that distance.
        """
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative")
        breakpoints = self._canonical_breakpoints()
        table = self._count_by_distance(max_distance)
        achievable = [d for d in range(max_distance + 1) if table[0][d] > 0]
        if not achievable:
            raise RuntimeError(
                "No achievable distance found up to max_distance "
                f"{max_distance} (distance 0 should always exist)"
            )
        distance = achievable[rng.randrange(len(achievable))]
        path = self._walk_at_distance(rng, distance, table, breakpoints)
        return path, distance

    def _walk_at_distance(
        self,
        rng: random.Random,
        distance: int,
        table: list[list[int]],
        breakpoints: set[tuple[int, int]],
    ) -> list[int]:
        path: list[int] = []
        position = 0
        remaining = distance
        while position < len(self.raw):
            candidates = []
            for edge in self.edges[position]:
                cost = 0 if (position, edge.end) in breakpoints else 1
                if cost > remaining:
                    continue
                weight = table[edge.end][remaining - cost]
                if weight > 0:
                    candidates.append((edge, cost, weight))
            total = sum(weight for _, _, weight in candidates)
            if total <= 0:
                raise RuntimeError("Reached an unproductive lattice state")
            draw = rng.randrange(total)
            cumulative = 0
            selected = None
            selected_cost = 0
            for edge, cost, weight in candidates:
                cumulative += weight
                if draw < cumulative:
                    selected = edge
                    selected_cost = cost
                    break
            if selected is None:
                raise RuntimeError("Integer-weighted lattice sampling failed")
            path.append(selected.token.token_id)
            position = selected.end
            remaining -= selected_cost
        return path

    def _canonical_breakpoints(self) -> set[tuple[int, int]]:
        _, canonical_surfaces = self.vocabulary.canonical_surfaces(self.text)
        breakpoints: set[tuple[int, int]] = set()
        position = 0
        for surface in canonical_surfaces:
            stop = position + len(surface)
            breakpoints.add((position, stop))
            position = stop
        return breakpoints

    def _count_by_distance(self, max_distance: int) -> list[list[int]]:
        """table[position][d] = path-completions from position using exactly d
        non-canonical edges, for d in [0, max_distance]."""
        breakpoints = self._canonical_breakpoints()
        n = len(self.raw)
        table = [[0] * (max_distance + 1) for _ in range(n + 1)]
        table[n][0] = 1
        for position in range(n - 1, -1, -1):
            dest = table[position]
            for edge in self.edges[position]:
                cost = 0 if (position, edge.end) in breakpoints else 1
                if cost > max_distance:
                    continue
                row = table[edge.end]
                for d in range(max_distance + 1 - cost):
                    if row[d]:
                        dest[d + cost] += row[d]
        return table

    def _split_pairs(
        self,
        token: LatticeToken,
    ) -> tuple[tuple[LatticeToken, LatticeToken], ...]:
        pairs: list[tuple[LatticeToken, LatticeToken]] = []
        for boundary in range(1, len(token.surface)):
            left_tokens = self.tokens_by_surface.get(token.surface[:boundary], ())
            right_tokens = self.tokens_by_surface.get(token.surface[boundary:], ())
            pairs.extend(
                (left, right)
                for left in left_tokens
                for right in right_tokens
            )
        return tuple(pairs)

    def _count_suffixes(self) -> list[int]:
        counts = [0] * (len(self.raw) + 1)
        counts[-1] = 1
        for position in range(len(self.raw) - 1, -1, -1):
            counts[position] = sum(
                counts[edge.end] for edge in self.edges[position]
            )
        return counts

    def _validate(self, token_ids: list[int]) -> None:
        self.vocabulary.validate(token_ids, self.raw)


def sample_uniform_from_union(
    graphs: list[LatticeGraph],
    rng: random.Random,
) -> tuple[list[int], float, int]:
    """Sample a path uniformly from the disjoint terminal union."""
    if not graphs:
        raise ValueError("At least one response lattice is required")
    total = sum(graph.path_count for graph in graphs)
    draw = rng.randrange(total)
    cumulative = 0
    selected_index = 0
    for index, graph in enumerate(graphs):
        cumulative += graph.path_count
        if draw < cumulative:
            selected_index = index
            break
    return (
        graphs[selected_index].sample_uniform(rng),
        math.log(total),
        selected_index,
    )


def response_fits_exact_lattice(
    prompt_length: int,
    response: str,
    *,
    terminal_length: int,
    max_length: int,
) -> bool:
    """Whether every possible response tokenization fits the context.

    An ordinary token emits at least one byte, so the UTF-8 byte length is a
    tokenizer-independent upper bound on the number of response tokens.
    """
    if not response:
        return False
    return (
        prompt_length + len(response.encode("utf-8")) + terminal_length
        <= max_length
    )

