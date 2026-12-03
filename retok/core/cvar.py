"""Tail selection for the consistency loss: biased top-k, an unbiased alternative, and two
smooth distributionally-robust weightings.

THE PROBLEM WITH TOP-K. The objective is

    L = 1/(k+1) * ( d_0 + k * CVaR_alpha{ d_i } ),    k = ceil(alpha * N),

and CVaR is estimated by ranking the N sampled encodings and averaging the worst k. That plug-in is
BIASED for finite N, because the threshold separating tail from body is itself estimated from the
same N samples that supply the gradient. The selection is also hard and non-differentiable, so on a
prompt whose encodings have similar losses the chosen pair can flip between steps for no reason.

THE FIX. Rockafellar & Uryasev (2000) give CVaR a variational form,

    CVaR_alpha(Z) = min_eta [ eta + (1/alpha) * E (Z - eta)_+ ].

The inner expectation is a *fixed function of the sample given eta*, so its empirical mean is an
unbiased estimator of the population quantity, and the gradient of the empirical objective with
respect to (theta, eta) is an unbiased estimator of the gradient of the population objective. There
is no quantile to estimate: eta becomes a parameter trained alongside the model.

With a single scalar eta and the sampled encodings d_1..d_N, the empirical objective contributes

    eta + (1/(alpha*N)) * sum_i (d_i - eta)_+

so only encodings above eta carry gradient, each with weight 1/(alpha*N), and eta has the analytic
gradient

    dL/deta = 1 - active_fraction / alpha.

That makes eta a self-stabilising quantile tracker: when nothing is active the gradient is +1 and
eta descends until something is; when everything is active it is 1 - 1/alpha < 0 and eta rises. At
equilibrium active_fraction = alpha, i.e. eta sits at the (1-alpha) quantile, which is exactly what
the hard ranking was trying to find -- but reached smoothly, and without the sample-reuse bias.

Weights are scaled so the two estimators put the same total mass on the non-canonical terms IN
EXPECTATION, once eta has settled and the active fraction averages alpha. Per step the RU mass
fluctuates with how many encodings are currently above eta -- three of eight active gives 1.5x the
mass of top-k's fixed two -- and that fluctuation is not a bug, it is exactly what removes the bias
the hard ranking introduces. A learning rate tuned on one estimator therefore transfers to the other
on average, but RU has a slightly noisier effective step size.

Caveats worth stating in the write-up rather than hiding:
  * Unbiasedness is for the gradient of the RU objective. That objective equals CVaR only at the
    optimal eta; while eta lags it is an upper bound, so training is conservative rather than wrong.
  * Joint convexity of the RU program needs the loss convex in theta, which a transformer is not.
    eta still tracks the quantile in practice, but nothing is guaranteed.
  * Neither estimator addresses the larger gap: CVaR over *uniform lattice draws* is a weak proxy
    for the maximum over the lattice. Depth-matched measurement puts the best of 16 such draws at
    53% of what a directed search reaches, so fixing the estimator does not make this worst-case.

SMOOTH ALTERNATIVES (softmax and chi2). Both drop the hard tail/body split and weight EVERY
sampled encoding, which also means no scoring pass is wasted: the N forwards that only ranked
before now all carry gradient.

  * `softmax`  w_i proportional to exp(d_i / tau). This is the entropic risk measure, equivalently
    the worst case over a KL ball around the empirical distribution. tau -> 0 recovers the maximum,
    tau -> infinity recovers the plain average, so it interpolates between worst-case and ERM.
  * `chi2`     w_i proportional to (d_i - lambda)_+. This is the exact optimal weighting for the
    worst case over a chi-squared ball (Namkoong & Duchi), a hinge rather than an exponential: it
    zeroes the clearly-safe encodings instead of giving them exponentially small weight.

CONCENTRATION IS MATCHED, NOT LEFT FREE. tau and lambda are each found by bisection so the weight
vector sits at a commanded chi-squared divergence from uniform, chi2(w||u) = N * sum (w_i - 1/N)^2.
The default target is the value top-k itself produces at the published setting: with N=8 and
alpha=0.25 top-k puts weight 1/2 on each of two encodings, giving a divergence of exactly 3.0. So
all four estimators concentrate equally hard by construction and differ only in the SHAPE of the
weighting, which is the thing being ablated. Without this the comparison would mostly measure how
peaked each default happened to be.

These are different risk measures, not debiased CVaR. Say so: softmax optimises entropic risk and
chi2 a chi-squared-ball worst case, so the "an attacker takes the worst encoding" story has to be
restated for them. They are included because they use every sample and have smooth gradients, and
because the published tail may not be the best operating point.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

# chi-squared divergence from uniform that top-k reaches at N=8, alpha=0.25 (two of eight at 1/2):
# N * [ 2*(1/2 - 1/8)^2 + 6*(1/8)^2 ] = 8 * 0.375 = 3.0
DEFAULT_RISK_RHO = 3.0


@dataclass
class TailSelection:
    """Which sampled encodings carry gradient, and with what weight."""

    indices: list[int]                 # indices into the sampled (non-canonical) encodings
    weights: list[float]               # per-encoding multiplier, before the canonical anchor
    canonical_weight: float            # multiplier for the anchored canonical term
    eta_term: float = 0.0              # additive eta contribution to the reported loss (RU only)
    eta: float | None = None           # current eta, for logging
    active_fraction: float | None = None


@dataclass
class TailSelector:
    """Shared by every CVaR site in the trainer so the two estimators cannot drift apart."""

    quantile: float
    estimator: str = "topk"            # "topk" (published), "ru", "softmax" or "chi2"
    eta_lr: float = 0.05
    risk_rho: float = DEFAULT_RISK_RHO  # commanded chi2(w||uniform) for softmax and chi2
    center: bool = True                 # RU only: threshold within-prompt deviation, see select()
    eta: float | None = None           # lazily initialised from the first batch
    _steps: int = field(default=0, repr=False)

    def __post_init__(self):
        if not 0.0 < self.quantile <= 1.0:
            raise ValueError("quantile must lie in (0, 1]")
        if self.estimator not in ("topk", "ru", "softmax", "chi2"):
            raise ValueError(f"unknown estimator {self.estimator!r}")

    def select(self, scores: list[float]) -> TailSelection:
        n = len(scores)
        if n == 0:
            return TailSelection(indices=[], weights=[], canonical_weight=1.0)
        k = max(1, math.ceil(self.quantile * n))

        if self.estimator == "topk":
            # Published behaviour: rank without gradients, keep the worst k, and give the canonical
            # anchor and each kept encoding equal weight 1/(k+1).
            order = sorted(range(n), key=lambda i: -scores[i])[:k]
            w = 1.0 / (k + 1)
            return TailSelection(indices=order, weights=[w] * len(order), canonical_weight=w)

        if self.estimator in ("softmax", "chi2"):
            w = _matched_weights(scores, self.estimator, self.risk_rho)
            mass = k / (k + 1)          # same non-canonical mass the other estimators use
            return TailSelection(
                indices=list(range(n)),
                weights=[mass * wi for wi in w],
                canonical_weight=1.0 / (k + 1),
                active_fraction=float(sum(1 for wi in w if wi > 1e-6)) / n,
            )

        # --- Rockafellar-Uryasev -------------------------------------------------------------
        # CENTER PER PROMPT FIRST, and note why this is not cosmetic. top-k selects the worst
        # encodings WITHIN a prompt, so it estimates the CVaR over encodings CONDITIONAL on the
        # prompt. A single persistent eta instead thresholds the UNCONDITIONAL distribution over
        # (prompt, encoding) pairs, and the score level is dominated by the prompt rather than the
        # encoding: measured on a real run, that made selection all-or-nothing per prompt -- every
        # encoding of a hard prompt active, none of an easy one -- so the objective reweighted
        # PROMPTS while leaving the encoding tail unselected, which is a different functional, not
        # a debiased version of top-k. Subtracting the prompt's own mean makes eta a threshold on
        # within-prompt deviation, which is the conditional quantity top-k targets, and makes it
        # scale-free into the bargain. softmax and chi2 need no such correction: both solve within
        # the prompt's own score vector (softmax is invariant to an additive constant, chi2
        # bisects its hinge per call), so they were conditional all along.
        if self.center:
            mean = sum(scores) / n
            scores = [x - mean for x in scores]
        if self.eta is None:
            # start at the (1-alpha) quantile of the first batch so eta begins in the right region
            self.eta = float(sorted(scores)[max(0, n - k)])
        active = [i for i in range(n) if scores[i] > self.eta]
        # k / (alpha * n) == 1 up to the ceil, so this matches top-k's per-encoding mass and lets a
        # learning rate tuned on one estimator transfer to the other.
        per = (k / (self.quantile * n)) / (k + 1)
        canonical_weight = 1.0 / (k + 1)
        eta_contrib = (k / (k + 1)) * self.eta
        frac = len(active) / n
        # analytic gradient of the RU objective in eta, descended directly: no autograd needed
        self.eta -= self.eta_lr * (1.0 - frac / self.quantile)
        self._steps += 1
        return TailSelection(
            indices=active,
            weights=[per] * len(active),
            canonical_weight=canonical_weight,
            eta_term=eta_contrib,
            eta=self.eta,
            active_fraction=frac,
        )


def _chi2_divergence(w) -> float:
    """chi2(w || uniform) = N * sum_i (w_i - 1/N)^2, zero for uniform and N-1 for a point mass."""
    n = len(w)
    return n * sum((wi - 1.0 / n) ** 2 for wi in w)


def _softmax_weights(scores, tau: float):
    m = max(scores)
    e = [math.exp((x - m) / tau) for x in scores]
    z = sum(e)
    return [x / z for x in e]


def _hinge_weights(scores, lam: float):
    p = [max(0.0, x - lam) for x in scores]
    z = sum(p)
    if z <= 0:                      # lambda above every score: fall back to the single worst
        out = [0.0] * len(scores)
        out[max(range(len(scores)), key=lambda i: scores[i])] = 1.0
        return out
    return [x / z for x in p]


def _matched_weights(scores, kind: str, rho: float, iters: int = 40):
    """Weights of the requested shape, bisected to the commanded chi-squared divergence.

    Concentration rises as tau falls (softmax) or lambda rises (chi2), monotonically in both, so a
    plain bisection on the divergence is enough. Degenerate inputs -- all scores equal, or a target
    at or above the point-mass limit -- fall back to uniform and to the single worst respectively,
    which are the two ends of the family.
    """
    n = len(scores)
    if n <= 1:
        return [1.0] * n
    spread = max(scores) - min(scores)
    if spread <= 0 or rho <= 0:
        return [1.0 / n] * n
    if rho >= n - 1:
        out = [0.0] * n
        out[max(range(n), key=lambda i: scores[i])] = 1.0
        return out
    if kind == "softmax":
        lo, hi = spread * 1e-3, spread * 1e3      # lo = peaked, hi = near uniform
        for _ in range(iters):
            mid = math.sqrt(lo * hi)              # geometric: tau spans orders of magnitude
            if _chi2_divergence(_softmax_weights(scores, mid)) > rho:
                lo = mid
            else:
                hi = mid
        return _softmax_weights(scores, math.sqrt(lo * hi))
    lo, hi = min(scores) - spread, max(scores)    # lo = near uniform, hi = peaked
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _chi2_divergence(_hinge_weights(scores, mid)) > rho:
            hi = mid
        else:
            lo = mid
    return _hinge_weights(scores, 0.5 * (lo + hi))
