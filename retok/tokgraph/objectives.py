"""Objectives for training toward a target distribution over tokenizations.

The ladder, cheapest to most exact:

``trajectory_balance_loss`` with a fixed ``log_z``
    The GFlowNet trajectory-balance residual ``log Z + log p_theta(tau) - log R(tau)``.
    Kept as a **negative control**: see the extended note on the function, which
    explains why a constant ``log Z`` silently couples an invariance constraint
    to a mode-collapse constraint.

``vargrad_loss``
    Minimizing trajectory balance analytically over ``log Z`` leaves exactly
    ``Var_tau[log p_theta(tau) - log R(tau)]``. Estimating that variance within a
    group of ``K`` tokenizations of the *same* string removes the ``log Z``
    parameter and the enormous constant offset with it. Note it carries **no
    likelihood signal** on its own -- see the function's note.

``lattice_kl_loss``
    Because the tempered target of :mod:`stochtok.targets` is edge-factorized, its
    per-position conditionals are available in closed form, so the objective the
    sampling estimators approximate can be written down directly:

        E_q[ sum_t leak_t ] + E_q[ sum_t KL(q_t || p~_t] )
            = -log p_theta(s) + KL(q || p_theta(.|s))

    where ``L_t`` is the legal edge set at the current byte position, ``q_t`` the
    exact target conditional on it, ``p~_t`` the model conditional renormalized
    over it, and ``leak_t = -log sum_{L_t} p_theta``. This splits into "put mass
    on the string" and "distribute that mass correctly", is Rao-Blackwellized
    over the edge choice, and needs neither ``log Z`` nor a group.

``subtb_loss``
    The same closed-form structure read as a GFlowNet rather than as a
    divergence. Because the reward factorizes over edges the *state flow* is
    exact -- ``F(u) = w(u) * Zsuf[b(u)]`` -- so sub-trajectory balance needs
    neither a learned flow head nor ``log Z``. Anchoring sub-trajectories at the
    canonical byte boundaries turns trajectory balance's single ``O(10^3)``-nat
    residual into one ``O(10)``-nat residual per canonical token; anchoring only
    at the endpoints recovers the ``tb_fixed_z`` control exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F

LossMixMode = Literal["lambda_1", "balanced"]
CenterMode = Literal["batch", "detached", "loo"]


@dataclass
class ObjectiveOutput:
    """What every objective returns, so any two are one flag apart."""

    loss: torch.Tensor
    metrics: dict[str, float] = field(default_factory=dict)
    residuals: torch.Tensor | None = None


def scalarize_loss(loss: torch.Tensor, *, name: str = "loss") -> torch.Tensor:
    """Return a rank-0 loss while preserving its autograd graph."""
    if loss.numel() != 1:
        raise ValueError(
            f"{name} must contain exactly one value, got shape {tuple(loss.shape)}"
        )
    return loss.reshape(())


def hierarchical_sample_mean(
    losses: torch.Tensor,
    *,
    num_rollouts: int,
    num_tokenizations: int,
) -> torch.Tensor:
    """Average tokenizations, then rollouts, then source prompts.

    The flattened batch must be laid out prompt-major, then rollout, then
    tokenization. For the teacher-forced setting ``num_rollouts`` is 1.

    Note that ``reshape`` forces every group to be full, and nested means over a
    complete balanced grid equal the grand mean exactly. So this is currently
    equivalent to ``losses.mean()``: it validates divisibility and documents
    intent, but it does not reweight anything. Reweighting would require variable
    group sizes (an explicit index rather than a reshape) or a non-mean reduction
    at one of the levels.
    """
    if num_rollouts < 1 or num_tokenizations < 1:
        raise ValueError("num_rollouts and num_tokenizations must be positive")
    samples_per_prompt = num_rollouts * num_tokenizations
    if losses.numel() % samples_per_prompt != 0:
        raise ValueError(
            "loss count must be divisible by num_rollouts * num_tokenizations"
        )
    grouped = losses.reshape(-1, num_rollouts, num_tokenizations)
    return grouped.mean(dim=2).mean(dim=1).mean()


def causal_lm_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    )
    if num_items_in_batch is None:
        denominator = (shift_labels != -100).sum().clamp_min(1)
    elif isinstance(num_items_in_batch, torch.Tensor):
        denominator = num_items_in_batch.to(loss_sum.device).sum().clamp_min(1)
    else:
        denominator = max(int(num_items_in_batch), 1)
    return loss_sum / denominator


def combine_losses(
    primary: torch.Tensor,
    secondary: torch.Tensor,
    *,
    mode: LossMixMode,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``primary + stopgrad(primary/secondary) * secondary``, or secondary alone.

    The ``balanced`` scale is detached, so it re-weights the two terms to equal
    magnitude without contributing gradient of its own. Mirrors
    ``experiments/smollm_cuda/losses.py::combine_ce_and_distillation``.
    """
    if mode == "lambda_1":
        return secondary, secondary.detach().new_tensor(1.0)
    if mode != "balanced":
        raise ValueError("mode must be 'lambda_1' or 'balanced'")
    scale = primary.detach() / secondary.detach().clamp_min(eps)
    return primary + scale * secondary, scale


def trajectory_log_probabilities(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint causal log probability of each supervised trajectory.

    The ``.float()`` upcast is load-bearing and must not be removed: a log-softmax
    in fp16/bf16 accumulated over several hundred positions drifts by a
    non-trivial fraction of a nat, while the signal these objectives chase is a
    few nats of *within-group* spread.
    """
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("Expected logits [B, T, V] and labels [B, T]")
    if logits.shape[:2] != labels.shape:
        raise ValueError("Logit and label sequence shapes differ")
    shifted_logits = _at_least_float32(logits[:, :-1])
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    safe_labels = shifted_labels.masked_fill(~mask, 0)
    selected = (
        shifted_logits.log_softmax(dim=-1)
        .gather(dim=-1, index=safe_labels.unsqueeze(-1))
        .squeeze(-1)
    )
    return (selected * mask).sum(dim=-1), mask.sum(dim=-1)


def trajectory_balance_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    log_z: torch.Tensor,
    *,
    log_reward: torch.Tensor | None = None,
    reduction: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Trajectory balance with a deterministic backward policy.

    The residual is ``log Z + log p_theta(tau) - log R(tau)``. Each tokenization
    corresponds to exactly one left-to-right path through the byte lattice, so
    ``P_B == 1`` and no backward term appears.

    **On a constant ``log_z``.** The self-consistent fixed point is
    ``p_theta(tau) = p_theta(s) R(tau) / Z_R``, because a language model is
    normalized over all token sequences rather than over one string's
    tokenizations: ``sum_{tau in T(s)} p_theta(tau) = p_theta(s) <= 1``. Hence
    ``log Z* = log Z_R - log p_theta(s)``. Passing ``log Z_R`` alone (for example
    ``log N(s)`` in the uniform case) therefore asserts ``p_theta(s) = 1`` -- it
    conjoins the invariance constraint with a demand that the string carry all
    the model's probability mass. The two constraints differ in scale by orders
    of magnitude, the residual is biased by ``-log p_theta(s)``, and under
    gradient clipping the run degenerates into normalized-gradient ascent on the
    sampled tokenizations. Prefer :func:`vargrad_loss` or a learned ``log_z``;
    keep this path only as an explicit negative control.
    """
    trajectory_log_prob, _count = trajectory_log_probabilities(logits, labels)
    residual = trajectory_log_prob + _match(log_z, trajectory_log_prob)
    if log_reward is not None:
        residual = residual - _match(log_reward, trajectory_log_prob)
    values = residual.square()
    if reduction == "none":
        loss = values
    elif reduction == "sum":
        loss = values.sum()
    elif reduction == "mean":
        loss = values.mean()
    else:
        raise ValueError("reduction must be 'none', 'sum', or 'mean'")
    return loss, residual


def _match(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return value.to(device=reference.device, dtype=reference.dtype).reshape_as(
        reference
    )


def _at_least_float32(tensor: torch.Tensor) -> torch.Tensor:
    """Promote reduced precision to fp32, but never downcast fp64.

    A bare ``.float()`` would silently truncate a float64 input, which matters
    for the exactness tests and for any float64 diagnostic path.
    """
    if tensor.dtype in (torch.float32, torch.float64):
        return tensor
    return tensor.to(torch.float32)


def _chunked_logsumexp(logits: torch.Tensor, *, chunk_size: int) -> torch.Tensor:
    """``logsumexp`` over the vocabulary in fp32, in bounded-memory slices.

    Upcasting the whole ``[B, T, V]`` tensor at once is the memory hazard; the
    result is only ``[B, T]``, so slicing along time keeps the fp32 intermediate
    to ``B * chunk_size * V`` while giving bit-identical output.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    length = logits.shape[1]
    if length <= chunk_size:
        return torch.logsumexp(_at_least_float32(logits), dim=-1)
    pieces = [
        torch.logsumexp(_at_least_float32(logits[:, start : start + chunk_size]), dim=-1)
        for start in range(0, length, chunk_size)
    ]
    return torch.cat(pieces, dim=1)


def group_centered_residuals(
    residuals: torch.Tensor,
    *,
    group_size: int,
    center: CenterMode = "detached",
) -> torch.Tensor:
    """Subtract each group's mean residual, which is the implied ``-log Z``.

    ``center="detached"`` is the default and is **exact**, not an approximation:
    for ``V = mean_k (r_k - rbar)^2`` the identity ``sum_k (r_k - rbar) = 0``
    annihilates the ``d rbar / d theta`` term, so differentiating through the mean
    changes nothing. ``center="loo"`` uses each element's leave-one-out mean,
    which is only a constant rescale (``r_k - mean_{-k} = K/(K-1) (r_k - rbar)``)
    and is provided so that equivalence is testable rather than assumed.
    """
    if group_size < 2:
        raise ValueError("group_size must be at least 2 to estimate a spread")
    if residuals.numel() % group_size != 0:
        raise ValueError("residual count must be divisible by group_size")
    grouped = residuals.reshape(-1, group_size)
    total = grouped.sum(dim=1, keepdim=True)
    if center == "loo":
        others = (total - grouped) / (group_size - 1)
        return grouped - others.detach()
    mean = total / group_size
    if center == "detached":
        return grouped - mean.detach()
    if center == "batch":
        return grouped - mean
    raise ValueError("center must be 'batch', 'detached', or 'loo'")


def vargrad_loss(
    residuals: torch.Tensor,
    *,
    group_size: int,
    center: CenterMode = "detached",
    unbiased: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Within-group variance of ``log p_theta(tau) - log R(tau)``.

    This is trajectory balance with ``log Z`` profiled out: the minimizer is
    ``log Z* = -mean_k r_k`` and the minimum value is the group variance. It is
    therefore well conditioned where a fixed ``log Z`` is not, and at ``beta = 0``
    it is numerically the same quantity as the evaluation metric
    "std of joint log-prob across retokenizations".

    **It carries no likelihood signal.** The variance is invariant to adding a
    constant to every ``r_k``, hence to scaling ``p_theta(s)``: a model that puts
    almost no mass on the target string but divides that mass in the right
    proportions scores perfectly. Always combine it with a likelihood term via
    :func:`combine_losses`.

    Returns ``(loss, centered)`` where ``centered`` has shape
    ``(groups, group_size)``.
    """
    centered = group_centered_residuals(
        residuals, group_size=group_size, center=center
    )
    denominator = (group_size - 1) if unbiased else group_size
    per_group = centered.square().sum(dim=1) / denominator
    return per_group.mean(), centered


def lattice_kl_loss(
    logits: torch.Tensor,
    *,
    edge_ids: torch.Tensor,
    edge_log_q: torch.Tensor,
    edge_mask: torch.Tensor,
    step_mask: torch.Tensor,
    leak_weight: float = 1.0,
    kl_weight: float = 1.0,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Exact per-position distillation of the tempered lattice posterior.

    ``E_q[sum_t leak_t] + E_q[sum_t KL(q_t || p~_t)] = -log p_theta(s) + KL(q || p_theta(.|s))``

    Args:
        logits: ``[B, T, V]`` model logits. Position ``t`` predicts the token
            emitted at lattice step ``t``, i.e. these must already be shifted by
            the caller so that ``logits[:, t]`` scores ``edge_ids[:, t]``.
        edge_ids: ``[B, T, D]`` legal token IDs at the byte position reached
            after ``t`` steps, padded arbitrarily where ``edge_mask`` is False.
        edge_log_q: ``[B, T, D]`` exact target conditional ``log q(edge | pos)``,
            summing to zero in log space over the masked-in entries.
        edge_mask: ``[B, T, D]`` True on legal edges.
        step_mask: ``[B, T]`` True on supervised lattice steps.

    Returns ``(loss, parts)`` with ``parts`` holding the separate ``leak`` and
    ``kl`` terms in nats per supervised sequence, for logging.
    """
    if logits.ndim != 3:
        raise ValueError("Expected logits [B, T, V]")
    if edge_ids.shape != edge_log_q.shape or edge_ids.shape != edge_mask.shape:
        raise ValueError("edge_ids, edge_log_q and edge_mask must share a shape")
    if edge_ids.shape[:2] != logits.shape[:2]:
        raise ValueError("Edge tables and logits must share [B, T]")
    if step_mask.shape != edge_ids.shape[:2]:
        raise ValueError("step_mask must have shape [B, T]")

    # Gather the <= D legal edges first, then normalize. A full log_softmax over
    # the vocabulary would materialize a [B, T, V] fp32 tensor -- about a gigabyte
    # for a 49k vocabulary at these shapes -- whereas D is roughly the longest
    # token in bytes, so the gathered tensor is negligible and the normalizer is
    # computed in bounded-memory chunks.
    gathered = _at_least_float32(logits.gather(dim=-1, index=edge_ids.clamp_min(0)))
    normalizer = _chunked_logsumexp(logits, chunk_size=chunk_size)
    gathered = gathered - normalizer.unsqueeze(-1)
    neg_inf = torch.finfo(gathered.dtype).min
    masked = gathered.masked_fill(~edge_mask, neg_inf)

    # log M_t: the model mass that stays inside the lattice at this position.
    log_mass = torch.logsumexp(masked, dim=-1)
    leak = -log_mass

    # KL(q_t || p~_t) = sum_e q(e) [log q(e) - (log p(e) - log M_t)]
    log_q = edge_log_q.masked_fill(~edge_mask, neg_inf)
    q = log_q.exp() * edge_mask
    renormalized = masked - log_mass.unsqueeze(-1)
    kl = (q * (log_q - renormalized)).masked_fill(~edge_mask, 0.0).sum(dim=-1)

    steps = step_mask.to(leak.dtype)
    leak_per_sequence = (leak * steps).sum(dim=1)
    kl_per_sequence = (kl * steps).sum(dim=1)
    loss = leak_weight * leak_per_sequence + kl_weight * kl_per_sequence
    parts = {
        "leak": leak_per_sequence.detach(),
        "kl": kl_per_sequence.detach(),
        "steps": steps.sum(dim=1).detach(),
    }
    return loss.mean(), parts


def step_log_probabilities(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position causal log probability, ``[B, T-1]``, plus its mask.

    ``trajectory_log_probabilities`` is the sum of this. The normalizer is taken
    in chunks so that no ``[B, T, V]`` fp32 tensor is ever materialized, which
    matters once several objectives want per-step quantities at once.
    """
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("Expected logits [B, T, V] and labels [B, T]")
    if logits.shape[:2] != labels.shape:
        raise ValueError("Logit and label sequence shapes differ")
    shifted_logits = logits[:, :-1]
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    safe_labels = shifted_labels.masked_fill(~mask, 0)
    gathered = _at_least_float32(
        shifted_logits.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    )
    normalizer = _chunked_logsumexp(shifted_logits, chunk_size=chunk_size)
    return (gathered - normalizer) * mask, mask


def lattice_log_mass(
    logits: torch.Tensor,
    *,
    edge_ids: torch.Tensor,
    edge_mask: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """``log sum_{e legal at t} p_theta(e)``, i.e. minus the leak, as ``[B, T]``.

    Non-positive by construction: it is the share of the model's next-token mass
    that stays inside the lattice. Positions with no legal edge -- padding, and
    the deterministic terminal action -- return exactly ``0``, meaning "this
    position imposes no lattice constraint", rather than ``-inf``.
    """
    gathered = _at_least_float32(logits.gather(dim=-1, index=edge_ids.clamp_min(0)))
    normalizer = _chunked_logsumexp(logits, chunk_size=chunk_size)
    masked = (gathered - normalizer.unsqueeze(-1)).masked_fill(
        ~edge_mask, torch.finfo(torch.float32).min
    )
    constrained = edge_mask.any(dim=-1)
    return torch.logsumexp(masked, dim=-1) * constrained


ANCHOR_KINDS = ("canonical", "all", "endpoints")


def derive_anchor_mask(
    step_mask: torch.Tensor,
    canonical_anchors: torch.Tensor,
    *,
    kind: str = "canonical",
) -> torch.Tensor:
    """Choose where sub-trajectories are cut.

    ``endpoints`` keeps only the terminal anchor, which reduces sub-trajectory
    balance to trajectory balance at a constant ``log Z_R`` -- see
    :func:`subtb_loss`. ``all`` cuts at every lattice step, which is detailed
    balance. ``canonical`` cuts at the byte positions the canonical tokenization
    visits, which is the intermediate the caller usually wants.
    """
    if kind == "canonical":
        return canonical_anchors & step_mask
    if kind == "all":
        return step_mask.clone()
    if kind == "endpoints":
        last = _last_true_index(step_mask)
        out = torch.zeros_like(step_mask)
        rows = torch.arange(step_mask.shape[0], device=step_mask.device)
        has_any = step_mask.any(dim=1)
        out[rows[has_any], last[has_any]] = True
        return out
    raise ValueError(f"kind must be one of {ANCHOR_KINDS}")


def _last_true_index(mask: torch.Tensor) -> torch.Tensor:
    length = mask.shape[1]
    positions = torch.arange(length, device=mask.device).expand_as(mask)
    return positions.masked_fill(~mask, -1).max(dim=1).values.clamp_min(0)


def subtb_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    step_log_q: torch.Tensor,
    step_mask: torch.Tensor,
    anchor_mask: torch.Tensor,
    log_lattice_mass: torch.Tensor | None = None,
    normalize: str = "none",
    chunk_size: int = 64,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Sub-trajectory balance over the byte lattice, with **exact** state flows.

    The reward factorizes over lattice edges, so the GFlowNet state flow is
    closed-form rather than learned. For a partial tokenization ``u`` ending at
    byte ``b(u)``, every completion of ``u`` is a tokenization of the remaining
    suffix and ``R(tau) = prod_e w(e)``, hence

        F(u) = w(u) * Zsuf[b(u)]

    with ``Zsuf`` the suffix partition function already computed by
    :mod:`stochtok.targets`. Substituting that into the sub-trajectory balance
    constraint ``F(u_i) * prod p_theta(e) = F(u_j)`` and telescoping ``Zsuf``
    through the segment collapses the residual to

        r_i = sum_{e in segment} [ log p_theta(e | context) - log q(e | byte pos) ]

    so **no ``log Z`` parameter and no flow head appear anywhere**. The loss is
    the mean of ``r_i^2`` over segments and then over rows.

    Anchoring is the only knob, and it interpolates the whole family:

    * one anchor at the end -> ``r = log p_theta(tau) - log q(tau)``, which is
      exactly :func:`trajectory_balance_loss` at ``log_z = log Z_R``, i.e. the
      ``tb_fixed_z`` negative control. The pathology of that control is therefore
      *the absence of intermediate anchors*, not the residual's algebra.
    * an anchor at every step -> detailed balance, one squared residual per edge.
    * anchors at the canonical boundaries -> the intermediate.

    ``log_lattice_mass`` (from :func:`lattice_log_mass`) switches the residual to
    the lattice-renormalized policy ``p~``. Without it the fixed point demands
    zero leak, hence ``p_theta(s) = 1``, so raw sub-trajectory balance still
    conjoins invariance with mode collapse -- it only bounds the *scale* of the
    resulting gradient. With it, the objective constrains conditionals alone and
    carries no likelihood signal, so it must be combined with cross-entropy.
    """
    log_p, label_mask = step_log_probabilities(
        logits, labels, chunk_size=chunk_size
    )
    width = log_p.shape[1]
    steps = (step_mask[:, :width] & label_mask).to(log_p.dtype)
    anchors = anchor_mask[:, :width] & steps.bool()

    delta = (log_p - step_log_q[:, :width].to(log_p.dtype)) * steps
    if log_lattice_mass is not None:
        delta = delta - log_lattice_mass[:, :width].to(log_p.dtype) * steps

    # Exclusive prefix count of anchors: every step shares a segment id with the
    # anchor that terminates it.
    anchor_int = anchors.long()
    segment_id = anchor_int.cumsum(dim=1) - anchor_int

    zeros = torch.zeros(
        log_p.shape[0], width + 1, dtype=log_p.dtype, device=log_p.device
    )
    residual = zeros.scatter_add(1, segment_id, delta)
    counts = zeros.detach().scatter_add(1, segment_id, steps)
    valid = counts > 0

    if normalize == "tokens":
        residual = residual / counts.clamp_min(1.0)
    elif normalize != "none":
        raise ValueError("normalize must be 'none' or 'tokens'")

    per_segment = residual.square() * valid
    segments_per_row = valid.sum(dim=1)
    per_row = per_segment.sum(dim=1) / segments_per_row.clamp_min(1)
    parts = {
        "residual_abs": (residual.detach().abs() * valid).sum(dim=1)
        / segments_per_row.clamp_min(1),
        "segments": segments_per_row.detach().to(log_p.dtype),
        "steps": steps.sum(dim=1).detach(),
    }
    return per_row.mean(), parts


def group_effective_sample_size(
    residuals: torch.Tensor, *, group_size: int
) -> torch.Tensor:
    """``(sum w)^2 / sum w^2`` per group for ``w = exp(-r + max(-r))``, in ``[1, K]``.

    A value near 1 means one tokenization dominates its group, so the group
    variance carries almost no information and ``K`` should be raised.
    """
    if residuals.numel() % group_size != 0:
        raise ValueError("residual count must be divisible by group_size")
    grouped = residuals.reshape(-1, group_size).detach().float()
    shifted = -grouped
    weights = (shifted - shifted.max(dim=1, keepdim=True).values).exp()
    return weights.sum(dim=1).square() / weights.square().sum(dim=1).clamp_min(
        torch.finfo(weights.dtype).tiny
    )
