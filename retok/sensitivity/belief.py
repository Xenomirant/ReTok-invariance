"""
Belief coupling between segmentations.

Instead of asking "did the model get the answer right", ask "does the model still
believe the same things about what comes next". No task, no target, no correct
answer -- so it works on arbitrary natural text rather than counting puzzles.

    K(A || B) = how much does the model's picture of the future change
                when the SAME text is tokenized as B instead of A

WHY THIS IS KL, AND WHY THAT MATTERS.
Per-token log perplexity ratio is (1/|y|)[log p_A(y) - log p_B(y)]. Averaged over
y ~ p_A that is exactly KL(p_A || p_B)/|y|. So the quantity has a name, is
provably >= 0, is 0 iff the models agree, and is asymmetric for a reason rather
than by accident. Two consequences:

  - Average the LOG ratio, never the raw ratio. Averaging the raw likelihood
    ratio gives E_{y~p_A}[p_A(y)/p_B(y)] = 1 + chi-squared(p_A || p_B) -- a
    DIFFERENT divergence, not exp(KL), and one with famously bad sample
    complexity. Measured on a synthetic 20-position chain: the raw-ratio mean
    came out 174x larger than exp(KL*L), with a max 40,000x its own median.
    The mean is set by outliers, not by the divergence.
  - Sample at T=1 or it is not KL. Tempered sampling draws from p_A^(1/T)/Z and
    estimates a different (still valid, differently named) divergence.

THE VARIANCE FIX (free).
Chain rule: KL(p_A || p_B) = sum_t E_{y_<t ~ p_A}[ KL(p_A(.|y_<t) || p_B(.|y_<t)) ].
So at each position compute the EXACT KL over the whole vocabulary from logits we
already have, and sample only the prefix. Same cost as a one-token estimate,
dramatically lower variance. This is Rao-Blackwellization.

WHAT IT CANNOT DO.
KL >= 0 always, so it measures the MAGNITUDE of belief displacement, not its
direction. Retokenization sometimes helps (measured: it improved the task the
model was worst at by ~0.5 nats). This cannot see that. Keep a signed task
measure alongside.

WHAT IT FIXES.
The continuation is the SAME token sequence under both contexts, so this is
immune to the sequence-length confound that made hidden-state displacement
uninterpretable (different segmentations have different token counts, so nothing
lines up positionally).
"""

from __future__ import annotations

import numpy as np


def sample_continuations(meas, ctx_ids: list[int], n: int = 10, length: int = 48,
                         temperature: float = 1.0, seed: int = 0) -> list[list[int]]:
    """Draw n continuations from the model given a context.

    temperature=1.0 by default: only then do the resulting divergences estimate
    KL. Anything else estimates a tempered divergence -- fine, but say so.
    """
    import torch

    g = torch.Generator(device=meas.device).manual_seed(seed)
    x = torch.tensor([ctx_ids] * n, device=meas.device)
    out = []
    with torch.no_grad():
        past, cur = None, x
        toks = []
        for _ in range(length):
            o = meas.model(cur, past_key_values=past, use_cache=True)
            past = o.past_key_values
            logits = o.logits[:, -1, :].float() / max(temperature, 1e-6)
            p = torch.softmax(logits, dim=-1)
            nxt = torch.multinomial(p, 1, generator=g)
            toks.append(nxt)
            cur = nxt
    y = torch.cat(toks, dim=1).cpu().numpy()
    return [list(map(int, row)) for row in y]


def _continuation_logprobs(meas, ctx_ids: list[int], conts: list[list[int]],
                           batch_size: int = 8):
    """log p(. | ctx, y_<t) for every position t of every continuation.

    Returns (n_cont, length, vocab). The context length differs between A and B,
    but the continuation is the same token sequence, so the returned arrays are
    aligned position-by-position. That alignment is the whole point.
    """
    import torch

    rows = []
    for s in range(0, len(conts), batch_size):
        chunk = conts[s : s + batch_size]
        ids = [ctx_ids + c for c in chunk]
        x = torch.tensor(ids, device=meas.device)
        with torch.no_grad():
            logits = meas.model(x).logits.float()
        # position len(ctx)-1+t predicts continuation token t
        a = len(ctx_ids) - 1
        sl = logits[:, a : a + len(chunk[0]), :]
        rows.append(torch.log_softmax(sl, dim=-1))
    return torch.cat(rows, dim=0)


def belief_divergence(meas, ctx_a: list[int], ctx_b: list[int],
                      conts: list[list[int]], batch_size: int = 8) -> dict:
    """K(A || B): mean per-token KL between the two models' next-token beliefs,
    along continuations drawn from A.

    Exact over the vocabulary at each position; only the prefix is sampled.
    """
    import torch

    lpA = _continuation_logprobs(meas, ctx_a, conts, batch_size)
    lpB = _continuation_logprobs(meas, ctx_b, conts, batch_size)

    pA = lpA.exp()
    kl = (pA * (lpA - lpB)).sum(dim=-1)  # (n_cont, length) exact vocab KL
    kl = kl.clamp(min=0)  # >= 0 analytically; clamp float noise only

    # the sampled-token log-ratio, for comparison: this is what you get WITHOUT
    # Rao-Blackwellizing. Same expectation, much larger variance.
    tok = torch.tensor([c for c in conts], device=meas.device)
    lr = (lpA.gather(2, tok[:, :, None]).squeeze(2)
          - lpB.gather(2, tok[:, :, None]).squeeze(2))

    per_cont = kl.mean(dim=1)
    return {
        "kl_per_token": float(kl.mean()),
        "kl_per_token_sem": float(per_cont.std() / max(np.sqrt(len(per_cont)), 1)),
        "kl_by_position": kl.mean(dim=0).cpu().numpy().tolist(),
        "sampled_logratio_per_token": float(lr.mean()),
        "sampled_logratio_sem": float(lr.mean(dim=1).std() / max(np.sqrt(len(conts)), 1)),
        "n_continuations": len(conts),
        "length": len(conts[0]),
    }


def divergence_profile(meas, lat, tok, canonical_ids: list[int], states: list[list[int]],
                       n_cont: int = 10, length: int = 48, temperature: float = 1.0,
                       seed: int = 0, reverse_indices: list[int] | None = None) -> dict:
    """K(canonical || B) for many B, cheaply.

    THE EFFICIENCY TRICK: fix A = canonical. Then the continuations are drawn
    ONCE and scored under every B. Cost is n_cont generations total, plus one
    batched scoring pass per state -- the same order as the task measurement.
    Sampling continuations from every B instead would cost n_states * n_cont
    generations, which is what makes the naive pairwise version expensive.

    Direction matters and the two are different questions:
      K(canonical || B)  does B still expect what canonical expects?
      K(B || canonical)  has B started expecting things canonical would not?
    The second needs generations from B, so it is computed only for
    `reverse_indices` into `states`. Pass indices that are spread across depth
    and across independent paths -- `states[:n]` looks tempting but for a
    path-major list (as built from cascade_paths) that is one path's first n
    splits: a single nested trajectory confined to the shallow end, not n
    independent asymmetry samples.
    """
    conts = sample_continuations(meas, canonical_ids, n=n_cont, length=length,
                                temperature=temperature, seed=seed)
    out = {"n_cont": n_cont, "length": length, "temperature": temperature,
           "is_kl": abs(temperature - 1.0) < 1e-9, "forward": [], "reverse": []}

    for ids in states:
        out["forward"].append(belief_divergence(meas, canonical_ids, ids, conts))

    for i in (reverse_indices or []):
        ids = states[i]
        cb = sample_continuations(meas, ids, n=n_cont, length=length,
                                  temperature=temperature, seed=seed + 1000 + i)
        out["reverse"].append(belief_divergence(meas, ids, canonical_ids, cb))
    return out