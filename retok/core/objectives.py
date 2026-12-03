"""The objective ladder for setting S2 (answer-only retokenization).

Every objective consumes the same batch, so any two are one CLI flag apart. The
shared mathematics lives in :mod:`stochtok.objectives`; this module is the
registry plus the batch plumbing.

``trajectory_log_probabilities`` and ``trajectory_balance_loss`` are re-exported
so the legacy ``gflownet`` code path and the existing tests keep importing them
from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from retok.tokgraph.objectives import (
    ObjectiveOutput,
    causal_lm_cross_entropy,
    combine_losses,
    derive_anchor_mask,
    group_effective_sample_size,
    lattice_kl_loss,
    lattice_log_mass,
    scalarize_loss,
    subtb_loss,
    trajectory_balance_loss,
    trajectory_log_probabilities,
    vargrad_loss,
)

__all__ = [
    "LogZHead",
    "OBJECTIVES",
    "ObjectiveSpec",
    "answer_span_kl",
    "causal_lm_loss",
    "compute_objective",
    "dpo_loss",
    "ladder_methods",
    "residual_diagnostics",
    "sdpo_answer_span_kl",
    "trajectory_balance_loss",
    "trajectory_log_probabilities",
]

SamplerKind = Literal["canonical", "stochtok", "tempered"]
InvarianceMode = Literal["lambda_1", "balanced"]


@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    sampler: SamplerKind
    #: needs K > 1 tokenizations of the *same* string inside one batch
    needs_group: bool = False
    #: needs per-position exact target conditionals
    needs_edge_tables: bool = False
    #: needs the taken edge's exact log q plus the canonical-boundary anchors
    needs_step_targets: bool = False
    #: where sub-trajectory balance cuts; see ``stochtok.objectives.ANCHOR_KINDS``
    subtb_anchors: str | None = None
    #: use the lattice-renormalized policy, decoupling invariance from the leak
    subtb_renormalize: bool = False
    #: add cross-entropy through :func:`combine_losses`
    combine_with_ce: bool = False
    #: needs the learned log Z head
    needs_learned_log_z: bool = False
    #: uses a constant log Z; kept only as a documented negative control
    negative_control: bool = False
    #: reproduces a frozen run and is excluded from the round-1 ladder
    legacy: bool = False
    description: str = ""


def answer_span_kl(
    logits_a: torch.Tensor,
    labels_a: torch.Tensor,
    logits_b: torch.Tensor,
    labels_b: torch.Tensor,
) -> torch.Tensor:
    """Mean symmetric KL between two next-token distributions over one answer.

    ``logits_a``/``labels_a`` and ``logits_b``/``labels_b`` are two full
    sequences (single example, unpadded: [T, V] and [T]) whose prompts differ
    — e.g. a canonical prompt vs. the same prompt with its instruction
    re-tokenized — but whose supervised (non -100) answer tokens are
    identical. Because the prompts differ in length, the answer sits at
    different absolute positions in each sequence; this aligns them by answer
    token index rather than by absolute position before comparing.

    A caller wanting reading-side invariance (does the model predict the same
    continuation regardless of how the prompt was segmented) should hold the
    scored continuation fixed, as this function requires, rather than scoring
    the model's log-probability of generating that continuation itself.
    """
    answer_mask_a = labels_a != -100
    answer_mask_b = labels_b != -100
    answer_ids_a = labels_a[answer_mask_a]
    answer_ids_b = labels_b[answer_mask_b]
    if not torch.equal(answer_ids_a, answer_ids_b):
        raise ValueError(
            "logits_a/logits_b must supervise the identical answer token "
            "sequence; only the prompt encoding may differ"
        )
    if answer_ids_a.numel() == 0:
        raise ValueError("At least one supervised answer token is required")

    positions_a = answer_mask_a.nonzero(as_tuple=True)[0] - 1
    positions_b = answer_mask_b.nonzero(as_tuple=True)[0] - 1
    log_p = logits_a[positions_a].float().log_softmax(dim=-1)
    log_q = logits_b[positions_b].float().log_softmax(dim=-1)
    p = log_p.exp()
    q = log_q.exp()
    kl_pq = (p * (log_p - log_q)).sum(dim=-1)
    kl_qp = (q * (log_q - log_p)).sum(dim=-1)
    return (0.5 * (kl_pq + kl_qp)).mean()



def sdpo_answer_span_kl(
    student_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_labels: torch.Tensor,
    *,
    symmetric: bool = False,
) -> torch.Tensor:
    """Stop-gradient (SDPO-style) KL between two next-token distributions.

    Same alignment contract as :func:`answer_span_kl` — two full unpadded
    single-example sequences ([T, V] and [T]) whose prompts differ but whose
    supervised (non -100) answer tokens are identical, aligned by answer-token
    index rather than absolute position — with two differences:

    * the teacher branch is detached, so this loss can only move the student
      branch's distribution toward the teacher's, never the reverse;
    * by default the divergence is the asymmetric ``KL(student || teacher)``
      of Kleine Buening et al. (arXiv:2603.12273) Eq. 4 — their off-policy,
      teacher-forced SDPO surrogate — rather than the symmetric average
      :func:`answer_span_kl` computes.

    ``symmetric=True`` keeps the symmetric average but still detaches the
    teacher, isolating the stop-gradient from the change of KL direction.

    Mapping onto reading invariance: the *student* is the resegmented-prompt
    branch (the paper's less-informed context ``x``) and the *teacher* is the
    canonical-prompt branch (their more-informed ``x, o``).

    Averaged over answer tokens, not summed as the paper writes it, so the
    value stays on the same per-token scale as ``answer_span_kl`` and the
    precomputed ``control_disagreement`` gate it is compared against.
    """
    answer_mask_s = student_labels != -100
    answer_mask_t = teacher_labels != -100
    answer_ids_s = student_labels[answer_mask_s]
    answer_ids_t = teacher_labels[answer_mask_t]
    if not torch.equal(answer_ids_s, answer_ids_t):
        raise ValueError(
            "student/teacher logits must supervise the identical answer token "
            "sequence; only the prompt encoding may differ"
        )
    if answer_ids_s.numel() == 0:
        raise ValueError("At least one supervised answer token is required")

    positions_s = answer_mask_s.nonzero(as_tuple=True)[0] - 1
    positions_t = answer_mask_t.nonzero(as_tuple=True)[0] - 1
    log_student = student_logits[positions_s].float().log_softmax(dim=-1)
    log_teacher = (
        teacher_logits[positions_t].detach().float().log_softmax(dim=-1)
    )
    student = log_student.exp()
    kl_student_teacher = (student * (log_student - log_teacher)).sum(dim=-1)
    if not symmetric:
        return kl_student_teacher.mean()
    teacher = log_teacher.exp()
    kl_teacher_student = (teacher * (log_teacher - log_student)).sum(dim=-1)
    return (0.5 * (kl_student_teacher + kl_teacher_student)).mean()


def dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    reference_chosen_logp: torch.Tensor,
    reference_rejected_logp: torch.Tensor,
    *,
    beta: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard DPO loss (Rafailov et al., 2023) over precomputed sequence
    log-probabilities — each argument is one value per batch example, e.g.
    trajectory_log_probabilities()'s first return value applied separately
    to a chosen and a rejected sequence under policy and reference models.

    What "chosen" and "rejected" are conditioned on is entirely the
    caller's choice — this function only ever compares the four numbers it
    is given. DPOCollator's two variants (context_matched vs.
    shared_canonical, an earlier measurement) differ in which prompt the rejected
    sequence was scored under, not in this loss.

    Returns (batch-mean loss, per-example implicit reward margin) so a
    caller can log the margin — positive means the policy prefers chosen
    over rejected more than the frozen reference does — as a training
    diagnostic separately from the scalar loss.
    """
    policy_logratios = policy_chosen_logp - policy_rejected_logp
    reference_logratios = reference_chosen_logp - reference_rejected_logp
    logits = beta * (policy_logratios - reference_logratios)
    loss = -torch.nn.functional.logsigmoid(logits)
    return loss.mean(), logits.detach()


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Standard shifted cross-entropy loss, matching HF's own labels= path."""
    shifted_logits = logits[:, :-1, :].float()
    shifted_labels = labels[:, 1:]
    return torch.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        ignore_index=-100,
    )


_SPECS: tuple[ObjectiveSpec, ...] = (
    ObjectiveSpec(
        "canonical",
        sampler="canonical",
        description="Cross-entropy on the canonical tokenization; the beta -> inf endpoint.",
    ),
    ObjectiveSpec(
        "stochtok",
        sampler="stochtok",
        description="StochasTok iterative random pair splitting; the literature control.",
    ),
    ObjectiveSpec(
        "stochtok_uni",
        sampler="tempered",
        description=(
            "Cross-entropy on exact tempered samples. At beta = 0 this is the "
            "variational bound on the byte marginal plus the invariance divergence."
        ),
    ),
    ObjectiveSpec(
        "tb_fixed_z",
        sampler="tempered",
        negative_control=True,
        description=(
            "Trajectory balance with log Z = log Z_R. Asserts p_theta(s) = 1, so the "
            "residual equals log p_theta(s) even when invariance is already perfect."
        ),
    ),
    ObjectiveSpec(
        "tb_learned_z",
        sampler="tempered",
        needs_learned_log_z=True,
        description="Trajectory balance with a learned log Z on a separate parameter group.",
    ),
    ObjectiveSpec(
        "vargrad_pure",
        sampler="tempered",
        needs_group=True,
        description=(
            "Group variance alone. Ablation: scores perfectly while free to put "
            "arbitrarily little mass on the target string."
        ),
    ),
    ObjectiveSpec(
        "vargrad",
        sampler="tempered",
        needs_group=True,
        description="Cross-entropy combined with the group variance of the residual.",
    ),
    ObjectiveSpec(
        "lattice_kl",
        sampler="tempered",
        needs_edge_tables=True,
        description=(
            "Cross-entropy combined with the exact per-position leak + KL "
            "decomposition of -log p_theta(s) + KL(q || p_theta(.|s))."
        ),
    ),
    ObjectiveSpec(
        "subtb",
        sampler="tempered",
        needs_step_targets=True,
        subtb_anchors="canonical",
        description=(
            "Sub-trajectory balance with exact closed-form state flows, anchored "
            "at the canonical byte boundaries. One residual per canonical token "
            "instead of one per string; no log Z anywhere."
        ),
    ),
    ObjectiveSpec(
        "subtb_db",
        sampler="tempered",
        needs_step_targets=True,
        subtb_anchors="all",
        description=(
            "The anchoring limit: detailed balance, one squared residual per "
            "lattice edge."
        ),
    ),
    ObjectiveSpec(
        "subtb_ce",
        sampler="tempered",
        needs_step_targets=True,
        subtb_anchors="canonical",
        combine_with_ce=True,
        description=(
            "Canonical-anchored sub-trajectory balance combined with "
            "cross-entropy, matching how vargrad and lattice_kl are run."
        ),
    ),
    ObjectiveSpec(
        "subtb_renorm",
        sampler="tempered",
        needs_step_targets=True,
        needs_edge_tables=True,
        subtb_anchors="canonical",
        subtb_renormalize=True,
        combine_with_ce=True,
        description=(
            "As subtb_ce but on the lattice-renormalized policy, so the balance "
            "constraint no longer implies p_theta(s) = 1 and the likelihood is "
            "carried entirely by the cross-entropy term."
        ),
    ),
    ObjectiveSpec(
        "gflownet",
        sampler="canonical",
        negative_control=True,
        legacy=True,
        description=(
            "The frozen suite's condition, byte-for-byte: uniform sampling over the "
            "union of reference answers with log_z = log(token-ID path count)."
        ),
    ),
    ObjectiveSpec(
        "stochtok_uniform_distance",
        sampler="stochtok",
        legacy=True,
        description=(
            "ANSWER-side: uniform over edit distance from the canonical answer "
            "tokenization rather than over StochasTok split counts. Driven by "
            "train_distance_stochtok.sh; excluded from the ladder."
        ),
    ),
    ObjectiveSpec(
        "sft_retok_prompt",
        sampler="stochtok",
        legacy=True,
        description=(
            "PROMPT-side plain-CE SFT, identical to `canonical` except that the "
            "instruction span is replaced each epoch by an encoding sampled "
            "UNIFORMLY OVER ENCODINGS from the lattice -- the distribution the "
            "inv_* arms train on (~3.1x inflation), not prompt_uniform_distance's "
            "uniform-over-distance (~1.3x). Isolates exposure depth inside a "
            "plain-SFT objective."
        ),
    ),
    ObjectiveSpec(
        "prompt_uniform_distance",
        sampler="stochtok",
        legacy=True,
        description=(
            "PROMPT-side counterpart of stochtok_uniform_distance: retokenizes the "
            "instruction span and leaves the answer canonical, so it tests reading- "
            "rather than writing-side invariance. Driven by train_distance_prompt.sh."
        ),
    ),
)

OBJECTIVES: dict[str, ObjectiveSpec] = {spec.name: spec for spec in _SPECS}


def ladder_methods() -> tuple[str, ...]:
    """The round-1 ladder: everything except the frozen reproduction path."""
    return tuple(spec.name for spec in _SPECS if not spec.legacy)


class LogZHead(nn.Module):
    """``log Z_phi = log Z_R + n_bytes * softplus(a) + b``.

    ``log Z*`` is ``log Z_R - log p_theta(s)`` and runs to hundreds of nats,
    growing roughly linearly in byte length, so a bare scalar cannot span it.
    Supplying the exact ``log Z_R`` for free leaves the head to learn only
    ``-log p_theta(s)``, and the per-byte slope is what makes it transferable
    across lengths. ``softplus`` keeps the slope non-negative, which is the
    correct sign: longer strings carry less mass, never more.
    """

    def __init__(self, *, per_byte: bool = True, initial_per_byte: float = 0.5):
        super().__init__()
        self.per_byte = per_byte
        self.slope = nn.Parameter(_inverse_softplus(initial_per_byte))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(
        self, log_partition: torch.Tensor, n_bytes: torch.Tensor
    ) -> torch.Tensor:
        value = log_partition.float() + self.bias
        if self.per_byte:
            value = value + n_bytes.float() * nn.functional.softplus(self.slope)
        return value

    @torch.no_grad()
    def calibrate(self, residual_mean: float, mean_bytes: float) -> None:
        """Set the slope from an observed residual so training starts near balance.

        With ``log Z = log Z_R`` the residual is ``log p_theta(s)``, so the head
        needs a per-byte slope of ``-residual_mean / mean_bytes``.
        """
        if mean_bytes <= 0:
            return
        self.slope.copy_(_inverse_softplus(max(-residual_mean / mean_bytes, 1e-4)))
        self.bias.zero_()


def _inverse_softplus(value: float) -> torch.Tensor:
    return torch.log(torch.expm1(torch.tensor(float(max(value, 1e-6)))))


def compute_objective(
    spec: ObjectiveSpec,
    *,
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    group_size: int,
    log_z_head: LogZHead | None = None,
    invariance_mode: InvarianceMode = "balanced",
    leak_weight: float = 1.0,
    kl_weight: float = 1.0,
    num_items_in_batch: torch.Tensor | int | None = None,
) -> ObjectiveOutput:
    labels = batch["labels"]
    metrics: dict[str, float] = {}

    cross_entropy = causal_lm_cross_entropy(
        logits, labels, num_items_in_batch=num_items_in_batch
    )
    metrics["loss/ce"] = float(cross_entropy.detach())

    if spec.name in {
        "canonical",
        "stochtok",
        "stochtok_uni",
        "stochtok_uniform_distance",
        "prompt_uniform_distance",
        "sft_retok_prompt",
    }:
        return ObjectiveOutput(
            loss=scalarize_loss(cross_entropy), metrics=metrics, residuals=None
        )

    trajectory_log_prob, supervised = trajectory_log_probabilities(logits, labels)
    metrics["trajectory/log_prob_mean"] = float(trajectory_log_prob.detach().mean())
    metrics["trajectory/supervised_tokens_mean"] = float(supervised.float().mean())

    if spec.name == "lattice_kl":
        loss_value, parts = lattice_kl_loss(
            logits,
            edge_ids=batch["edge_ids"],
            edge_log_q=batch["edge_log_q"],
            edge_mask=batch["edge_mask"],
            step_mask=batch["step_mask"],
            leak_weight=leak_weight,
            kl_weight=kl_weight,
        )
        steps = parts["steps"].clamp_min(1.0)
        metrics["loss/leak"] = float((parts["leak"] / steps).mean())
        metrics["loss/kl"] = float((parts["kl"] / steps).mean())
        metrics["loss/leak_total"] = float(parts["leak"].mean())
        metrics["loss/kl_total"] = float(parts["kl"].mean())
        metrics["loss/invariance"] = float(loss_value.detach())
        total, scale = combine_losses(cross_entropy, loss_value, mode=invariance_mode)
        metrics["loss/balance_scale"] = float(scale)
        return ObjectiveOutput(
            loss=scalarize_loss(total), metrics=metrics, residuals=None
        )

    if spec.needs_step_targets:
        anchors = derive_anchor_mask(
            batch["subtb_step_mask"],
            batch["anchor_mask"],
            kind=spec.subtb_anchors or "canonical",
        )
        log_mass = None
        if spec.subtb_renormalize:
            log_mass = lattice_log_mass(
                logits[:, :-1],
                edge_ids=batch["edge_ids"][:, :-1],
                edge_mask=batch["edge_mask"][:, :-1],
            )
            steps = batch["subtb_step_mask"][:, :-1].to(log_mass.dtype)
            metrics["loss/leak"] = float(
                (
                    (-log_mass.detach() * steps).sum(dim=1)
                    / steps.sum(dim=1).clamp_min(1)
                ).mean()
            )
        loss_value, parts = subtb_loss(
            logits,
            labels,
            step_log_q=batch["step_log_q"],
            step_mask=batch["subtb_step_mask"],
            anchor_mask=anchors,
            log_lattice_mass=log_mass,
        )
        metrics["loss/invariance"] = float(loss_value.detach())
        metrics["subtb/segments"] = float(parts["segments"].mean())
        metrics["subtb/steps_per_segment"] = float(
            (parts["steps"] / parts["segments"].clamp_min(1)).mean()
        )
        metrics["subtb/residual_abs"] = float(parts["residual_abs"].mean())
        if not spec.combine_with_ce:
            metrics["loss/balance_scale"] = 0.0
            return ObjectiveOutput(
                loss=scalarize_loss(loss_value), metrics=metrics, residuals=None
            )
        total, scale = combine_losses(cross_entropy, loss_value, mode=invariance_mode)
        metrics["loss/balance_scale"] = float(scale)
        return ObjectiveOutput(
            loss=scalarize_loss(total), metrics=metrics, residuals=None
        )

    log_reward = batch["log_reward"].to(trajectory_log_prob.dtype)

    if spec.name in {"vargrad", "vargrad_pure"}:
        residual = trajectory_log_prob - log_reward
        loss_value, centered = vargrad_loss(residual, group_size=group_size)
        metrics["loss/invariance"] = float(loss_value.detach())
        metrics["residual/group_std_mean"] = float(
            centered.detach().pow(2).sum(dim=1).div(group_size - 1).sqrt().mean()
        )
        if spec.name == "vargrad_pure":
            metrics["loss/balance_scale"] = 0.0
            return ObjectiveOutput(
                loss=scalarize_loss(loss_value),
                metrics=metrics,
                residuals=residual.detach(),
            )
        total, scale = combine_losses(cross_entropy, loss_value, mode=invariance_mode)
        metrics["loss/balance_scale"] = float(scale)
        return ObjectiveOutput(
            loss=scalarize_loss(total),
            metrics=metrics,
            residuals=residual.detach(),
        )

    # Trajectory balance variants.
    if spec.needs_learned_log_z:
        if log_z_head is None:
            raise ValueError(f"{spec.name} requires a LogZHead")
        log_z = log_z_head(batch["log_partition"], batch["n_bytes"])
        metrics["logz/value"] = float(log_z.detach().mean())
        metrics["logz/implied_neg_log_marginal"] = float(
            (log_z.detach() - batch["log_partition"].float()).mean()
        )
    else:
        log_z = batch["log_partition"].to(trajectory_log_prob.dtype)
        metrics["logz/value"] = float(log_z.mean())
        metrics["logz/implied_neg_log_marginal"] = 0.0

    loss_value, residual = trajectory_balance_loss(
        logits, labels, log_z, log_reward=log_reward
    )
    metrics["loss/invariance"] = float(loss_value.detach())
    metrics["loss/balance_scale"] = 0.0
    return ObjectiveOutput(
        loss=scalarize_loss(loss_value),
        metrics=metrics,
        residuals=residual.detach(),
    )


def residual_diagnostics(
    residuals: torch.Tensor, *, group_size: int
) -> dict[str, float]:
    """Residual and group-health scalars shared by every trajectory objective."""
    detached = residuals.detach().float()
    out = {
        "residual/mean": float(detached.mean()),
        "residual/std": float(detached.std(unbiased=False)),
        "residual/max_abs": float(detached.abs().max()),
    }
    if group_size > 1 and detached.numel() % group_size == 0:
        ess = group_effective_sample_size(detached, group_size=group_size)
        out["group/ess"] = float(ess.mean())
        out["group/ess_fraction"] = float(ess.mean()) / group_size
    return out
