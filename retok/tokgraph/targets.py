"""Exactly tractable tempered distributions over the tokenizations of one string.

The target is ``R(tau) ∝ exp(-beta * c(tau))`` over complete paths of a
:class:`~stochtok.graph.TokenizationGraph`, where the cost ``c`` is additive over
lattice edges. Two costs are supported:

``CostKind.DISTANCE``
    ``c(tau)`` counts edges that are not part of the canonical tokenization, i.e.
    the AdvTok asymmetric edit distance (insertion cost 1, deletion cost 0). The
    canonical path has cost zero, so ``beta -> inf`` concentrates on the
    canonical tokenization and ``beta = 0`` is uniform over all tokenizations.
    This is the default because it makes canonical training and uniform
    "GFlowNet" training the two endpoints of a single one-parameter family.

``CostKind.SEGMENTS``
    ``c(tau) = len(tau)``, the number of tokens. Directly controls granularity,
    which is the quantity that biases uniform sampling toward near-byte-level
    splits. Note that ``beta -> inf`` concentrates on the *minimum-token*
    segmentation, which for BPE is generally **not** the canonical tokenization
    (BPE is merge-order greedy, not fewest-tokens). Use ``DISTANCE`` when the
    canonical path must be the limit.

Because the cost is additive over edges, the unnormalized weight factorizes as
``W(tau) = prod_e exp(-beta * v(e))``, so the whole target is a Markov measure
over byte positions and one backward pass in log space yields *exact* answers:

    Zsuf[n] = 0
    Zsuf[p] = logsumexp_e( -beta * v(e) + Zsuf[e.end] )
    log Z   = Zsuf[0]
    q(e|p)  = exp( -beta * v(e) + Zsuf[e.end] - Zsuf[p] )
    log q(tau) = -beta * c(tau) - log Z

This costs ``O(n * deg)`` floating point operations, where the equivalent
stratified computation over :meth:`TokenizationGraph.path_counts` costs
``O(n^2)`` arbitrary-precision integer operations. The stratified helpers in this
module are retained as exact oracles for the tests and for stratified
evaluation, not for sampling.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable, Sequence

from .graph import Edge, TokenizationGraph
from .vocabulary import AlignedToken, TokenSurfaceError

NEGATIVE_INFINITY = float("-inf")

CanonicalEdges = frozenset[tuple[int, int, bytes]]


class CostKind(str, Enum):
    SEGMENTS = "segments"
    DISTANCE = "distance"


@dataclass(frozen=True)
class Segmentation:
    """One complete tokenization, with its exact reward and probability."""

    tokens: tuple[AlignedToken, ...]
    byte_offsets: tuple[tuple[int, int], ...]
    segments: int
    distance: int
    log_reward: float
    log_prob: float

    @property
    def surfaces(self) -> tuple[bytes, ...]:
        return tuple(token.surface for token in self.tokens)

    @property
    def ids(self) -> tuple[int, ...]:
        """Token IDs for the first vocabulary the graph was built over."""
        return tuple(token.ids[0] for token in self.tokens)

    def ids_for(self, vocabulary_index: int) -> tuple[int, ...]:
        return tuple(token.ids[vocabulary_index] for token in self.tokens)

    @property
    def text(self) -> bytes:
        return b"".join(token.surface for token in self.tokens)


def canonical_edge_set(canonical_surfaces: Sequence[bytes]) -> CanonicalEdges:
    """The ``(start, end, surface)`` triples of the canonical tokenization."""
    edges: list[tuple[int, int, bytes]] = []
    position = 0
    for surface in canonical_surfaces:
        end = position + len(surface)
        edges.append((position, end, surface))
        position = end
    return frozenset(edges)


def _logsumexp(values: Iterable[float]) -> float:
    finite = [value for value in values if value != NEGATIVE_INFINITY]
    if not finite:
        return NEGATIVE_INFINITY
    largest = max(finite)
    if largest == float("inf"):
        return largest
    total = sum(math.exp(value - largest) for value in finite)
    return largest + math.log(total)


class TemperedTarget:
    """``R(tau) ∝ exp(-beta * c(tau))`` over one lattice. Exact by construction."""

    def __init__(
        self,
        graph: TokenizationGraph,
        *,
        beta: float,
        cost: CostKind | str = CostKind.DISTANCE,
        canonical_surfaces: Sequence[bytes] | None = None,
    ):
        self.graph = graph
        self.beta = float(beta)
        self.cost = CostKind(cost)
        if not math.isfinite(self.beta):
            raise ValueError("beta must be finite; use a large value to approach the limit")

        length = len(graph.text)
        if length == 0:
            raise ValueError("A tempered target requires a non-empty input string")

        if self.cost is CostKind.DISTANCE:
            if canonical_surfaces is None:
                raise ValueError(
                    "canonical_surfaces is required for CostKind.DISTANCE"
                )
            if b"".join(canonical_surfaces) != graph.text:
                raise TokenSurfaceError(
                    "canonical_surfaces do not reconstruct the graph input bytes"
                )
            self.canonical_edges = canonical_edge_set(canonical_surfaces)
        else:
            self.canonical_edges = frozenset()
        self.canonical_surfaces = (
            tuple(canonical_surfaces) if canonical_surfaces is not None else None
        )

        self._edge_costs: tuple[tuple[int, ...], ...] = tuple(
            tuple(self._cost_of(position, edge) for edge in graph.edges[position])
            for position in range(length)
        )
        self._log_suffix = self._backward_partition()
        if self._log_suffix[0] == NEGATIVE_INFINITY:
            raise TokenSurfaceError(
                "No valid tokenization covers the input under this vocabulary"
            )
        self._conditional_cache: dict[int, tuple[tuple[Edge, int, float], ...]] = {}

    # ------------------------------------------------------------------ costs

    def _cost_of(self, position: int, edge: Edge) -> int:
        if self.cost is CostKind.SEGMENTS:
            return 1
        return int(
            (position, edge.end, edge.token.surface) not in self.canonical_edges
        )

    def path_cost(self, tokens: Sequence[AlignedToken]) -> int:
        """The additive cost of an explicit path, validated against the lattice."""
        position = 0
        total = 0
        for token in tokens:
            end = position + len(token.surface)
            if self.graph.text[position:end] != token.surface:
                raise TokenSurfaceError(
                    f"Path diverges from the graph input at byte {position}"
                )
            if self.cost is CostKind.SEGMENTS:
                total += 1
            else:
                total += int(
                    (position, end, token.surface) not in self.canonical_edges
                )
            position = end
        if position != len(self.graph.text):
            raise TokenSurfaceError(
                "Path does not cover the whole input string"
            )
        return total

    def segments_and_distance(
        self, tokens: Sequence[AlignedToken]
    ) -> tuple[int, int]:
        """Both statistics for a path, regardless of which cost is tempered."""
        segments = len(tokens)
        if self.canonical_edges:
            canonical = self.canonical_edges
        elif self.canonical_surfaces is not None:
            canonical = canonical_edge_set(self.canonical_surfaces)
        else:
            return segments, -1
        position = 0
        distance = 0
        for token in tokens:
            end = position + len(token.surface)
            distance += int((position, end, token.surface) not in canonical)
            position = end
        return segments, distance

    # -------------------------------------------------------------- partition

    def _backward_partition(self) -> list[float]:
        length = len(self.graph.text)
        log_suffix = [NEGATIVE_INFINITY] * (length + 1)
        log_suffix[length] = 0.0
        for position in range(length - 1, -1, -1):
            edges = self.graph.edges[position]
            costs = self._edge_costs[position]
            terms = [
                -self.beta * cost + log_suffix[edge.end]
                for edge, cost in zip(edges, costs)
                if log_suffix[edge.end] != NEGATIVE_INFINITY
            ]
            log_suffix[position] = _logsumexp(terms)
        return log_suffix

    @property
    def log_partition(self) -> float:
        """``log Z_R = log sum_tau exp(-beta * c(tau))``, exact."""
        return self._log_suffix[0]

    def log_suffix_partition(self, position: int) -> float:
        """``log Zsuf[position]``: the closed-form suffix flow at a byte offset."""
        return self._log_suffix[position]

    # ------------------------------------------------------------ conditionals

    def _conditionals(self, position: int) -> tuple[tuple[Edge, int, float], ...]:
        cached = self._conditional_cache.get(position)
        if cached is not None:
            return cached
        parent = self._log_suffix[position]
        if parent == NEGATIVE_INFINITY:
            self._conditional_cache[position] = ()
            return ()
        rows: list[tuple[Edge, int, float]] = []
        for edge, cost in zip(
            self.graph.edges[position], self._edge_costs[position]
        ):
            child = self._log_suffix[edge.end]
            if child == NEGATIVE_INFINITY:
                continue
            rows.append((edge, cost, -self.beta * cost + child - parent))
        result = tuple(rows)
        self._conditional_cache[position] = result
        return result

    def edge_log_conditionals(
        self, position: int
    ) -> tuple[tuple[int, int, float], ...]:
        """``(end_byte, token_id, log q(edge | position))`` for every legal edge.

        This is the exact per-position target distribution consumed by the
        lattice-KL objective. It sums to one over the legal edge set.
        """
        return tuple(
            (edge.end, edge.token.ids[0], log_q)
            for edge, _cost, log_q in self._conditionals(position)
        )

    def edge_log_conditionals_full(
        self, position: int
    ) -> tuple[tuple[int, tuple[int, ...], float], ...]:
        """As :meth:`edge_log_conditionals`, keeping every vocabulary's ID."""
        return tuple(
            (edge.end, edge.token.ids, log_q)
            for edge, _cost, log_q in self._conditionals(position)
        )

    # -------------------------------------------------------------- log-probs

    def log_reward(self, tokens: Sequence[AlignedToken]) -> float:
        return -self.beta * self.path_cost(tokens)

    def log_prob(self, tokens: Sequence[AlignedToken]) -> float:
        """``log q(tau)``, exact and closed-form."""
        return self.log_reward(tokens) - self.log_partition

    def canonical_log_prob(self) -> float:
        """``log q(canonical)`` — the invariance tax at this beta."""
        if self.canonical_surfaces is None:
            raise ValueError(
                "canonical_surfaces are required to score the canonical path"
            )
        by_surface = self.graph.vocabulary.by_surface
        try:
            tokens = [by_surface[surface] for surface in self.canonical_surfaces]
        except KeyError as exc:
            raise TokenSurfaceError(
                f"Canonical surface {exc.args[0]!r} is absent from the lattice vocabulary"
            ) from exc
        return self.log_prob(tokens)

    # --------------------------------------------------------------- sampling

    def sample(self, rng: random.Random) -> Segmentation:
        """Draw one tokenization exactly from the target."""
        tokens: list[AlignedToken] = []
        offsets: list[tuple[int, int]] = []
        position = 0
        total_cost = 0
        length = len(self.graph.text)
        while position < length:
            rows = self._conditionals(position)
            if not rows:
                raise TokenSurfaceError(
                    f"Reached an unproductive lattice state at byte {position}"
                )
            edge, cost, _log_q = _sample_row(rows, rng)
            tokens.append(edge.token)
            offsets.append((position, edge.end))
            total_cost += cost
            position = edge.end

        segments, distance = self.segments_and_distance(tokens)
        log_reward = -self.beta * total_cost
        return Segmentation(
            tokens=tuple(tokens),
            byte_offsets=tuple(offsets),
            segments=segments,
            distance=distance,
            log_reward=log_reward,
            log_prob=log_reward - self.log_partition,
        )

    def sample_group(
        self, rng: random.Random, size: int
    ) -> tuple[Segmentation, ...]:
        """``size`` independent tokenizations of the same string."""
        if size < 1:
            raise ValueError("size must be at least 1")
        return tuple(self.sample(rng) for _ in range(size))

    # ------------------------------------------------------------- statistics

    def _additive_moments(
        self, value_of: Callable[[int, Edge, int], float]
    ) -> tuple[float, float]:
        """Exact mean and variance of an additive edge statistic under the target.

        Uses the normalized recursion ``a[p] = sum_e q(e|p) (a[e.end] + v(e))``
        and ``b[p] = sum_e q(e|p) (b[e.end] + 2 v(e) a[e.end] + v(e)^2)``, which
        stays in probability space and cannot overflow.
        """
        length = len(self.graph.text)
        first = [0.0] * (length + 1)
        second = [0.0] * (length + 1)
        for position in range(length - 1, -1, -1):
            rows = self._conditionals(position)
            if not rows:
                continue
            mean = 0.0
            square = 0.0
            for edge, cost, log_q in rows:
                weight = math.exp(log_q)
                value = value_of(position, edge, cost)
                child_mean = first[edge.end]
                child_square = second[edge.end]
                mean += weight * (child_mean + value)
                square += weight * (
                    child_square + 2.0 * value * child_mean + value * value
                )
            first[position] = mean
            second[position] = square
        expectation = first[0]
        variance = max(0.0, second[0] - expectation * expectation)
        return expectation, variance

    @property
    def mean_cost(self) -> float:
        return self._additive_moments(lambda _p, _e, cost: float(cost))[0]

    @property
    def var_cost(self) -> float:
        return self._additive_moments(lambda _p, _e, cost: float(cost))[1]

    @property
    def sd_cost(self) -> float:
        return math.sqrt(self.var_cost)

    @property
    def mean_segments(self) -> float:
        return self._additive_moments(lambda _p, _e, _c: 1.0)[0]

    @property
    def sd_segments(self) -> float:
        return math.sqrt(self._additive_moments(lambda _p, _e, _c: 1.0)[1])

    @property
    def mean_distance(self) -> float:
        canonical = self._distance_edges()
        return self._additive_moments(
            lambda position, edge, _cost: float(
                (position, edge.end, edge.token.surface) not in canonical
            )
        )[0]

    @property
    def sd_distance(self) -> float:
        canonical = self._distance_edges()
        return math.sqrt(
            self._additive_moments(
                lambda position, edge, _cost: float(
                    (position, edge.end, edge.token.surface) not in canonical
                )
            )[1]
        )

    def _distance_edges(self) -> CanonicalEdges:
        if self.canonical_edges:
            return self.canonical_edges
        if self.canonical_surfaces is None:
            raise ValueError(
                "canonical_surfaces are required for distance statistics"
            )
        return canonical_edge_set(self.canonical_surfaces)

    @property
    def entropy(self) -> float:
        """``H(q)`` in nats, exact: ``beta * E[c] + log Z``."""
        return self.beta * self.mean_cost + self.log_partition


def _sample_row(
    rows: Sequence[tuple[Edge, int, float]], rng: random.Random
) -> tuple[Edge, int, float]:
    draw = rng.random()
    cumulative = 0.0
    for row in rows:
        cumulative += math.exp(row[2])
        if draw < cumulative:
            return row
    return rows[-1]


# --------------------------------------------------------------------- counting


def log_path_count(graph: TokenizationGraph) -> float:
    """``log N(s)``: the log number of tokenizations, in floating point.

    This is the ``beta = 0`` partition function. Prefer it over
    :func:`path_count` for long strings, where the exact integer has thousands
    of bits.
    """
    length = len(graph.text)
    log_suffix = [NEGATIVE_INFINITY] * (length + 1)
    log_suffix[length] = 0.0
    for position in range(length - 1, -1, -1):
        log_suffix[position] = _logsumexp(
            log_suffix[edge.end] for edge in graph.edges[position]
        )
    if log_suffix[0] == NEGATIVE_INFINITY:
        raise TokenSurfaceError(
            "No valid tokenization covers the input under this vocabulary"
        )
    return log_suffix[0]


def path_count(graph: TokenizationGraph, start: int = 0, stop: int | None = None) -> int:
    """``N(s)`` exactly, as an arbitrary-precision integer. Oracle / diagnostics."""
    stop = len(graph.text) if stop is None else stop
    counts = graph.path_counts(start, stop, stop - start)
    return sum(counts[start])


def segment_count_counts(
    graph: TokenizationGraph, start: int = 0, stop: int | None = None
) -> list[int]:
    """``N_k`` indexed by segment count ``k``. Oracle / stratified evaluation."""
    stop = len(graph.text) if stop is None else stop
    return list(graph.path_counts(start, stop, stop - start)[start])


def distance_counts(
    graph: TokenizationGraph,
    canonical_surfaces: Sequence[bytes],
    max_distance: int,
) -> list[int]:
    """``D_d`` indexed by AdvTok distance ``d``. Oracle / stratified evaluation."""
    counts, _canonical = graph.uniform_k_counts(
        list(canonical_surfaces), max_distance
    )
    return list(counts[0])


def stratified_sample(
    graph: TokenizationGraph,
    rng: random.Random,
    *,
    segments: int | None = None,
    distance: int | None = None,
    canonical_surfaces: Sequence[bytes] | None = None,
) -> list[AlignedToken]:
    """Exactly uniform within one stratum. For evaluation, not training.

    Thin wrapper over :meth:`TokenizationGraph.sample_segments` and
    :meth:`TokenizationGraph.sample_uniform_k` so callers do not have to know
    which primitive backs which stratification.
    """
    if (segments is None) == (distance is None):
        raise ValueError("Pass exactly one of segments= or distance=")
    if segments is not None:
        return graph.sample_segments(0, len(graph.text), segments, rng)
    if canonical_surfaces is None:
        raise ValueError("canonical_surfaces is required for distance strata")
    return graph.sample_uniform_k(list(canonical_surfaces), distance, rng)


# ------------------------------------------------------------------ calibration


def calibrate_beta(
    graph: TokenizationGraph,
    *,
    target_mean: float,
    cost: CostKind | str = CostKind.DISTANCE,
    canonical_surfaces: Sequence[bytes] | None = None,
    statistic: str | None = None,
    tolerance: float = 1e-6,
    max_iterations: int = 200,
    beta_bounds: tuple[float, float] = (-64.0, 64.0),
) -> float:
    """Find ``beta`` such that the target's mean statistic equals ``target_mean``.

    ``d E[c] / d beta = -Var[c] <= 0``, so the tempered cost's own expectation is
    monotonically non-increasing in ``beta`` and bisection is exact. ``statistic``
    defaults to the tempered cost; asking for a different statistic (for example
    mean segments under distance tempering) is supported and monotone in practice.

    ``beta_bounds`` is a hard search interval, not a hint. Outside roughly
    ``+/- 64`` the target is numerically a point mass and the moment DP loses all
    precision, so an unreachable ``target_mean`` raises
    :class:`ValueError` reporting the achievable range instead of returning a
    meaningless extreme value.
    """
    cost = CostKind(cost)
    statistic = statistic or cost.value
    if statistic not in {"segments", "distance", "cost"}:
        raise ValueError("statistic must be 'segments', 'distance', or 'cost'")
    low, high = float(beta_bounds[0]), float(beta_bounds[1])
    if not low < high:
        raise ValueError("beta_bounds must be an increasing interval")

    def evaluate(beta: float) -> float:
        target = TemperedTarget(
            graph,
            beta=beta,
            cost=cost,
            canonical_surfaces=canonical_surfaces,
        )
        if statistic == "segments":
            return target.mean_segments
        if statistic == "distance":
            return target.mean_distance
        return target.mean_cost

    # Monotone non-increasing in beta, so the bounds give the achievable range.
    highest = evaluate(low)
    lowest = evaluate(high)
    if target_mean > highest + tolerance:
        raise ValueError(
            f"mean {statistic} of {target_mean:.6g} is unreachable: the maximum "
            f"attainable within beta >= {low:g} is {highest:.6g}"
        )
    if target_mean < lowest - tolerance:
        raise ValueError(
            f"mean {statistic} of {target_mean:.6g} is unreachable: the minimum "
            f"attainable within beta <= {high:g} is {lowest:.6g}"
        )

    for _ in range(max_iterations):
        middle = 0.5 * (low + high)
        value = evaluate(middle)
        if abs(value - target_mean) <= tolerance or high - low <= tolerance:
            return middle
        if value > target_mean:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)
