"""
The FULL segmentation lattice -- every valid tokenization of a byte string, not
just depth-1 splits of canonical tokens.

This is the object the literature means by retokenization (Zheng et al., Jain et
al., Geh et al.): any token sequence that decodes to s. The cube in subcube.py is
a thin slice of it (one binary choice per canonical token, split into its two BPE
merge-parents or not).

What we give up by coming here:
  - the exact Fourier decomposition. The lattice is the hypercube over boundary
    positions with corners MISSING (a boundary set is only valid if every piece it
    induces is in the vocabulary). Walsh functions are not orthogonal on a subset,
    so "degree-2 weight" is no longer a clean variance share.
  - the W_k variogram estimator, for the same reason: Walsh functions are not
    eigenfunctions of a walk on an induced subgraph.
  Replacement: fit an additive model, then additive+pairwise, compare held-out R^2.
  Model comparison instead of exact algebra. See fit_additive_vs_pairwise().

What we gain:
  - NO MCMC NEEDED for sampling. The counting DP gives exact uniform samples by
    backward sampling, and tilting by lambda^(#pieces) gives an exactly-sampleable
    p_retok knob. No burn-in, no autocorrelation, no proposal to justify.
  - the real object, comparable to what everyone else measures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


def byte_alphabet_string(hf_tokenizer, text: str) -> str:
    """Text -> the byte-level alphabet string BPE actually operates on.

    Byte-level BPE does not see raw bytes; it sees them mapped into a printable
    alphabet (space -> 'G-with-dot', etc). Vocabulary pieces live in THAT
    alphabet, so the lattice must be built over it, not over the raw text.
    """
    pre = hf_tokenizer.backend_tokenizer.pre_tokenizer
    if pre is None:
        raise ValueError("tokenizer has no pre_tokenizer; cannot recover byte alphabet")
    return "".join(piece for piece, _span in pre.pre_tokenize_str(text))


@dataclass
class Lattice:
    """All valid segmentations of one string. Exact counts, exact sampling."""

    text: str
    alpha: str  # the byte-alphabet string
    vocab: dict[str, int]
    max_piece: int

    # DP tables, filled in build()
    N: np.ndarray = None  # N[j] = number of valid segmentations of alpha[:j]
    valid: dict = None  # (i, j) -> token id, for pieces in vocab

    @classmethod
    def build(cls, text: str, hf_tokenizer, max_piece: int | None = None):
        spec = json.loads(hf_tokenizer.backend_tokenizer.to_str())
        vocab = spec["model"]["vocab"]
        alpha = byte_alphabet_string(hf_tokenizer, text)
        mp = max_piece or max(len(p) for p in vocab)
        lat = cls(text=text, alpha=alpha, vocab=vocab, max_piece=mp)
        lat._build_dp()
        return lat

    def _build_dp(self):
        L = len(self.alpha)
        self.valid = {}
        for j in range(1, L + 1):
            for i in range(max(0, j - self.max_piece), j):
                p = self.alpha[i:j]
                tid = self.vocab.get(p)
                if tid is not None:
                    self.valid[(i, j)] = tid

    # -- counting ------------------------------------------------------------

    def count(self, lam: float = 1.0) -> np.ndarray:
        """N[j] = sum over valid segmentations of alpha[:j] of lam^(#pieces).

        lam = 1 -> plain count. This is the partition function of the tilted
        distribution and the same table drives exact sampling.
        Computed in log space: counts overflow fast.
        """
        L = len(self.alpha)
        logN = np.full(L + 1, -np.inf)
        logN[0] = 0.0
        loglam = np.log(lam)
        for j in range(1, L + 1):
            terms = [logN[i] + loglam for i in range(max(0, j - self.max_piece), j)
                     if (i, j) in self.valid and logN[i] > -np.inf]
            if terms:
                m = max(terms)
                logN[j] = m + np.log(sum(np.exp(t - m) for t in terms))
        return logN

    def n_segmentations(self) -> float:
        return float(np.exp(self.count(1.0)[-1]))

    # -- exact sampling, no MCMC ---------------------------------------------

    def sample(self, lam: float, rng, n: int = 1) -> list[list[int]]:
        """Exact samples from P(seg) proportional to lam^(#pieces).

        Backward sampling through the DP table. Every draw is independent and
        exactly distributed -- no burn-in, no autocorrelation, no proposal.

        lam = 1    uniform over all valid segmentations (this is Zheng et al.)
        lam < 1    biased toward FEWER pieces (coarser, nearer canonical)
        lam -> inf biased toward MORE pieces (finer, toward byte-level)

        So lam is an exactly-sampleable p_retok knob.
        """
        logN = self.count(lam)
        loglam = np.log(lam)
        out = []
        for _ in range(n):
            j = len(self.alpha)
            cuts = [j]
            while j > 0:
                cands, logw = [], []
                for i in range(max(0, j - self.max_piece), j):
                    if (i, j) in self.valid and logN[i] > -np.inf:
                        cands.append(i)
                        logw.append(logN[i] + loglam)
                w = np.exp(np.array(logw) - max(logw))
                w /= w.sum()
                j = int(rng.choice(cands, p=w))
                cuts.append(j)
            out.append(sorted(cuts))
        return out

    # -- representation ------------------------------------------------------

    def cuts_to_ids(self, cuts: list[int]) -> list[int]:
        return [self.valid[(a, b)] for a, b in zip(cuts[:-1], cuts[1:])]

    def cuts_to_boundary_vec(self, cuts: list[int]) -> np.ndarray:
        """Binary vector over the L-1 internal positions. The regression design."""
        b = np.zeros(len(self.alpha) - 1, dtype=np.int8)
        for c in cuts[1:-1]:
            b[c - 1] = 1
        return b

    def boundary_vec_to_cuts(self, b: np.ndarray) -> list[int]:
        return [0] + [j + 1 for j in range(len(b)) if b[j]] + [len(self.alpha)]

    def is_valid(self, b: np.ndarray) -> bool:
        cuts = self.boundary_vec_to_cuts(b)
        return all((a, c) in self.valid for a, c in zip(cuts[:-1], cuts[1:]))

    def canonical_cuts(self, hf_tokenizer) -> list[int]:
        ids = hf_tokenizer.encode(self.text, add_special_tokens=False)
        inv = {v: k for k, v in self.vocab.items()}
        cuts, j = [0], 0
        for t in ids:
            j += len(inv[t])
            cuts.append(j)
        return cuts

    # -- cascade tree: distance-controlled, paired, from a common origin -----

    def split_neighbors(self, b: np.ndarray) -> list[np.ndarray]:
        """All valid ways to ADD one boundary. Monotone: never merges."""
        out = []
        for j in range(len(b)):
            if b[j]:
                continue
            c = b.copy()
            c[j] = 1
            if self.is_valid(c):
                out.append(c)
        return out

    def cascade_paths(self, b0: np.ndarray, n_paths: int, max_depth: int, rng) -> list[list[np.ndarray]]:
        """K INDEPENDENT monotone paths from a common origin.

        Use this, not cascade_tree. A tree branches from one root, so its nodes
        at depth d share ancestors -- with tapering widths the 2 nodes at depth
        20 shared 18 of their 20 splits, which is one segmentation with a coin
        flip on the end, not two samples of "a segmentation at distance 20".
        That is why the tree's deep end was pure noise.

        Here each path is an independent random monotone walk, so the K points at
        depth d are genuinely independent. Depth is still exactly distance, and
        consecutive points on a path are still matched pairs.
        """
        paths = []
        for _ in range(n_paths):
            b = b0.copy()
            path = [b.copy()]
            for _ in range(max_depth):
                nb = self.split_neighbors(b)
                if not nb:
                    break
                b = nb[rng.integers(len(nb))]
                path.append(b.copy())
            paths.append(path)
        return paths

    def cascade_tree(self, b0: np.ndarray, widths: list[int], rng) -> dict:
        """Grow a tree of increasingly-split segmentations from a common origin.

        Why this and not fixed-lambda sampling. At a fixed tilt, distance from
        canonical CONCENTRATES -- measured on a real tokenizer, the coefficient
        of variation of d is 45% at lam=0.2 but only 5.6% at lam=5, where every
        draw sits at d=30 +/- 1.7. So a tilted sample is a SLICE at one distance,
        not a curve over distance. Worse, lambda confounds distance with
        shattering: you cannot move one without the other.

        Here, depth IS distance, exactly. Every node at depth d differs from the
        origin in exactly d boundaries, and each node knows its parent, so the
        per-step increment f(child) - f(parent) is a matched pair at a known
        distance. That is what answers 'does splitting compound or diminish' --
        it is the increment as a function of depth.

        widths[d] = how many nodes to keep at depth d. Decreasing widths spend
        the budget near the origin, where the curve bends.

        Returns {depth: [(boundary_vec, parent_index_at_depth-1), ...]}.
        """
        tree = {0: [(b0.copy(), None)]}
        for d in range(1, len(widths)):
            nxt, seen = [], set()
            for pi, (b, _) in enumerate(tree[d - 1]):
                for c in self.split_neighbors(b):
                    k = tuple(c)
                    if k in seen:
                        continue
                    seen.add(k)
                    nxt.append((c, pi))
            if not nxt:
                break
            if len(nxt) > widths[d]:
                idx = rng.choice(len(nxt), size=widths[d], replace=False)
                nxt = [nxt[i] for i in idx]
            tree[d] = nxt
        return tree

    # -- local walk (only needed for l-curves) -------------------------------

    def neighbors(self, b: np.ndarray) -> list[np.ndarray]:
        """Add or remove one boundary, keeping validity."""
        out = []
        for j in range(len(b)):
            c = b.copy()
            c[j] ^= 1
            if self.is_valid(c):
                out.append(c)
        return out

    def walk(self, b0: np.ndarray, n_steps: int, rng, energy=None, beta: float = 1.0):
        """Metropolis walk with the degree (Hastings) correction.

        Without the |N(x)|/|N(y)| factor this is NOT reversible w.r.t. the target
        -- the lattice has wildly non-uniform degree, so this matters more here
        than it would on a cube.

        energy=None targets the UNIFORM distribution over valid segmentations.
        """
        b = b0.copy()
        traj = [b.copy()]
        nb = self.neighbors(b)
        for _ in range(n_steps):
            c = nb[rng.integers(len(nb))]
            nc = self.neighbors(c)
            log_acc = np.log(len(nb)) - np.log(len(nc))
            if energy is not None:
                log_acc += -beta * (energy(c) - energy(b))
            if np.log(rng.random()) < min(0.0, log_acc):
                b, nb = c, nc
            traj.append(b.copy())
        return traj


# ---------------------------------------------------------------------------
# analysis: model comparison replaces the exact decomposition
# ---------------------------------------------------------------------------


def fit_additive_vs_pairwise(
    B: np.ndarray, y: np.ndarray, seed: int = 0, n_folds: int = 5, collin_max: float = 0.9
) -> dict:
    """Do splits add up, or interfere? Answered by held-out fit, not by algebra.

    B: (n_samples, n_positions) binary boundary vectors
    y: (n_samples,) the measured number (f_write, f_read, ...)

    additive:  y ~ a0 + sum_j a_j b_j
    pairwise:  y ~ a0 + sum_j a_j b_j + sum_{j<k} a_jk b_j b_k

    THE IDENTIFIABILITY PROBLEM, which is the real cost of leaving the cube.
    On the cube every coordinate is free, so the product b_j*b_k is orthogonal
    to the linear terms and an interaction can never be mistaken for a main
    effect. On the lattice, validity constraints COUPLE positions: if a boundary
    at j forces a boundary at k (because the piece spanning them is not in the
    vocabulary), then b_j*b_k == b_j exactly, which is a linear term. Measured on
    a real tokenizer, the product of two boundaries is predictable from the linear
    terms with mean R^2 ~ 0.6 and max 1.0 -- so an additive model can silently
    absorb a planted interaction, and "additive fits fine" would be an artifact.

    So we screen: a pair is reported only if its product is NOT well predicted by
    the linear terms (R^2 < collin_max). Unidentifiable pairs are counted and
    excluded, never quietly fitted.

    Cross-validated, because the pairwise model has far more parameters and will
    always fit the training set better. Only held-out improvement counts.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    y = np.asarray(y, dtype=float)

    # A CONSTANT function has no R^2. Do not guard the divide and return 1.0 --
    # that would report a perfect additive fit for a function that never moved.
    # This fires for real: f_margin is exactly 0 whenever the target is the
    # model's top choice, so a model that is argmax-correct on every sample has
    # f_margin identically zero. Report it as degenerate and exclude it.
    if not np.isfinite(y).all():
        return {"status": "degenerate: non-finite values", "n_samples": n}
    if y.std() < 1e-12:
        return {"status": f"degenerate: constant at {y[0]:.6g}", "n_samples": n,
                "constant_value": float(y[0])}

    keep = B.std(axis=0) > 0
    if keep.sum() == 0:
        return {"status": "degenerate: no boundary position varies", "n_samples": n}
    Bk = B[:, keep].astype(float)
    pos = np.where(keep)[0]
    X_add = np.column_stack([np.ones(n), Bk])

    # candidate pairs: co-occur enough to estimate AND not collinear with linear terms
    pairs, n_cooccur, n_collinear = [], 0, 0
    for a in range(Bk.shape[1]):
        for c in range(a + 1, Bk.shape[1]):
            prod = Bk[:, a] * Bk[:, c]
            s = prod.sum()
            if not (5 <= s <= n - 5):
                continue
            n_cooccur += 1
            coef, *_ = np.linalg.lstsq(X_add, prod, rcond=None)
            resid = prod - X_add @ coef
            tot = ((prod - prod.mean()) ** 2).sum()
            r2 = 1 - (resid**2).sum() / max(tot, 1e-12)
            if r2 > collin_max:
                n_collinear += 1
                continue
            pairs.append((a, c))

    X_pair = (np.column_stack([X_add] + [Bk[:, a] * Bk[:, c] for a, c in pairs])
              if pairs else X_add)

    order = rng.permutation(n)
    folds = np.array_split(order, n_folds)

    def cv_r2(X):
        pred = np.zeros(n)
        for f in folds:
            tr = np.setdiff1d(order, f)
            coef, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
            pred[f] = X[f] @ coef
        ss_res = float(((y - pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return 1 - ss_res / ss_tot  # ss_tot > 0: guaranteed by the guard above

    r2_add, r2_pair = cv_r2(X_add), cv_r2(X_pair)
    return {
        "status": "ok",
        "n_samples": n,
        "n_positions": int(keep.sum()),
        "n_pairs_cooccurring": n_cooccur,
        "n_pairs_collinear_excluded": n_collinear,
        "n_pairs_identifiable": len(pairs),
        "frac_identifiable": len(pairs) / max(n_cooccur, 1),
        "cv_r2_additive": r2_add,
        "cv_r2_pairwise": r2_pair,
        "improvement": r2_pair - r2_add,
        "positions": pos.tolist(),
        "pairs": [(int(pos[a]), int(pos[c])) for a, c in pairs],
    }