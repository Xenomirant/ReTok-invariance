"""
The two numbers, per corner.

Layout of one sequence:

    [ C_pre ][ segmented text mu(x) ][ C_suf ][ target y* ]
               ^-- the only thing that varies across corners

  f_write(x) = -log P( tokens(mu(x)) | C_pre )
                 "would the model write this tokenization?"

  f_read(x)  = -log P( y* | C_pre, tokens(mu(x)), C_suf )
                 "given this tokenization, how surprised is the model
                  by the right answer?"

Both are in nats. Same corner, same forward pass. The only difference is
which slot mu(x) sits in: the event, or the condition.

No EOS: we never sum over all segmentations, so we never need the sum to
equal p(s). Each corner is its own well-defined conditional probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .subcube import SplitSubcube


def _belief_stats(logprob_row, logit_row, target_id: int) -> dict:
    """Everything readable off ONE next-token distribution.

    f_entropy  H(p) in nats. Low = the model has funneled onto an answer;
               high = it is spread over competing ones. This is the honest
               version of 'focusing vs fan-out': a function on the state,
               not a curvature of a fictitious interpolant.

    f_logodds  log p/(1-p). Unbounded, unlike -log p which floors at 0 when the
               model is confident and then measures float noise. Same information,
               no ceiling. Prefer this over f_read for the spectrum.

    f_margin   logit(top1) - logit(target) >= 0. Zero iff the target is argmax.
    """
    import torch

    p = torch.exp(logprob_row)
    ent = float(-(p * logprob_row).sum())
    lp_t = float(logprob_row[target_id])
    # log p - log(1-p), computed stably from log p
    log1m = float(torch.log1p(-torch.exp(torch.tensor(min(lp_t, -1e-7)))))
    return {
        "f_entropy": ent,
        "f_logodds": lp_t - log1m,
        "f_margin": float(logit_row.max() - logit_row[target_id]),
    }


@dataclass
class Task:
    """One (string, question, answer) triple.

    The segmented text is `subcube.text` and must appear between pre and suf.
    """

    pre: str  # everything before the segmented text
    suf: str  # everything after it, up to the answer
    target: str  # y*, the correct answer


@dataclass
class CornerResult:
    f_write: float      # -log P(tokens(mu(x)) | C_pre)          "would it write this?"
    f_read: float       # -log P(y* | ..., mu(x), C_suf)          "surprised by the answer?"
    f_entropy: float    # H(next-token dist at the answer slot)   "focused or fanned out?"
    f_logodds: float    # log p/(1-p) for the first target token  "unbounded f_read"
    f_margin: float     # logit(top1) - logit(target), >= 0       "how far from being right"
    n_tokens: int
    dist: np.ndarray | None = None  # full next-token distribution (post-softmax) at the answer slot, only if requested
    logits: np.ndarray | None = None  # raw (pre-softmax) logits at the answer slot, only if requested
    hidden: dict[int, np.ndarray] | None = None  # {layer: residual-stream vec at the answer slot}, only if requested


class Measurer:
    """Wraps a causal LM. Requires torch + transformers at run time."""

    def __init__(self, model, tokenizer, device: str = "cuda"):
        self.model = model
        self.tok = tokenizer
        self.device = device
        self.model.eval()

    def _ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def measure_corner(self, seg_ids: list[int], task: Task, want_dist: bool = False) -> CornerResult:
        import torch

        pre_ids = self._ids(task.pre)
        suf_ids = self._ids(task.suf)
        tgt_ids = self._ids(task.target)
        assert len(tgt_ids) >= 1, "empty target"

        ids = pre_ids + seg_ids + suf_ids + tgt_ids
        x = torch.tensor([ids], device=self.device)

        with torch.no_grad():
            logits = self.model(x).logits[0].float()
        logprobs = torch.log_softmax(logits, dim=-1)

        # logprobs[t] predicts token t+1
        def span_nll(start: int, end: int) -> float:
            """-sum log P(ids[start:end] | ids[:start]).  Requires start >= 1."""
            assert start >= 1, "need at least one token of context"
            tgt = torch.tensor(ids[start:end], device=self.device)
            lp = logprobs[start - 1 : end - 1].gather(1, tgt[:, None]).squeeze(1)
            return float(-lp.sum())

        a = len(pre_ids)
        b = a + len(seg_ids)
        c = b + len(suf_ids)
        d = c + len(tgt_ids)

        # the belief state at the answer slot: the distribution predicting the
        # FIRST target token. entropy/logodds/margin are all read off this one row.
        row = logprobs[c - 1]
        extra = _belief_stats(row, logits[c - 1], tgt_ids[0])
        dist = torch.exp(row).float().cpu().numpy().astype(np.float32) if want_dist else None

        return CornerResult(
            f_write=span_nll(a, b),
            f_read=span_nll(c, d),
            n_tokens=len(seg_ids),
            dist=dist,
            **extra,
        )

    def screen(self, cube: SplitSubcube, task: Task, lo: float = 0.05, hi: float = 0.95) -> dict:
        """Is the canonical case in the sensitive mid-band?

        If the model is already certain of the answer (or hopeless), splitting
        tokens moves f_read by nothing measurable and the corner values are
        float noise. Screen BEFORE spending 2^m forward passes.
        """
        r = self.measure_corner(cube.corner_ids(0), task)
        # per-token: exp(-f_read) is P(all n target tokens correct in a row),
        # which is ~0 for any multi-token target regardless of comprehension.
        n_tgt = max(len(self._ids(task.target)), 1)
        p = float(np.exp(-r.f_read / n_tgt))
        return {
            "n_target_tokens": n_tgt,
            "p_correct_canonical": p,
            "f_read_canonical": r.f_read,
            "f_write_canonical": r.f_write,
            "in_band": lo <= p <= hi,
            "band": (lo, hi),
        }

    def measure_cube(self, cube: SplitSubcube, task: Task, progress=None) -> dict:
        """All 2^m corners, one at a time. Returns arrays indexed by bitmask."""
        n = cube.n_corners
        fw = np.zeros(n)
        fr = np.zeros(n)
        nt = np.zeros(n, dtype=int)
        fe, fl, fm = np.zeros(n), np.zeros(n), np.zeros(n)
        for x, ids in cube.corners():
            r = self.measure_corner(ids, task)
            fw[x], fr[x], nt[x] = r.f_write, r.f_read, r.n_tokens
            fe[x], fl[x], fm[x] = r.f_entropy, r.f_logodds, r.f_margin
            if progress is not None:
                progress(x, n)
        return {"f_write": fw, "f_read": fr, "f_entropy": fe,
                "f_logodds": fl, "f_margin": fm, "n_tokens": nt}

    def measure_cube_batched(
        self, cube: SplitSubcube, task: Task, batch_size: int = 64, progress=None
    ) -> dict:
        """Same as measure_cube, batched.

        Right-padding is safe under causal attention: padding after the real
        tokens cannot influence earlier positions. Span boundaries differ per
        corner (splitting lengthens the sequence), so they are computed per row.
        """
        import torch

        pre_ids = self._ids(task.pre)
        suf_ids = self._ids(task.suf)
        tgt_ids = self._ids(task.target)
        pad_id = self.tok.pad_token_id
        if pad_id is None:
            pad_id = self.tok.eos_token_id or 0

        n = cube.n_corners
        fw, fr = np.zeros(n), np.zeros(n)
        fe, fl, fm = np.zeros(n), np.zeros(n), np.zeros(n)
        nt = np.zeros(n, dtype=int)

        rows = []
        for x, seg in cube.corners():
            ids = pre_ids + seg + suf_ids + tgt_ids
            a = len(pre_ids)
            b = a + len(seg)
            c = b + len(suf_ids)
            d = c + len(tgt_ids)
            rows.append((x, ids, a, b, c, d, len(seg)))

        assert all(r[2] >= 1 for r in rows), "task.pre must be non-empty (need context)"

        done = 0
        for start in range(0, n, batch_size):
            chunk = rows[start : start + batch_size]
            L = max(len(r[1]) for r in chunk)
            inp = torch.full((len(chunk), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), L), dtype=torch.long)
            for k, (_, ids, *_rest) in enumerate(chunk):
                inp[k, : len(ids)] = torch.tensor(ids)
                mask[k, : len(ids)] = 1
            inp, mask = inp.to(self.device), mask.to(self.device)

            with torch.no_grad():
                logits = self.model(inp, attention_mask=mask).logits.float()
            lp = torch.log_softmax(logits, dim=-1)

            for k, (x, ids, a, b, c, d, nseg) in enumerate(chunk):
                t = torch.tensor(ids, device=self.device)

                def span(s: int, e: int) -> float:
                    g = lp[k, s - 1 : e - 1].gather(1, t[s:e, None]).squeeze(1)
                    return float(-g.sum())

                fw[x], fr[x], nt[x] = span(a, b), span(c, d), nseg
                st = _belief_stats(lp[k, c - 1], logits[k, c - 1], ids[c])
                fe[x], fl[x], fm[x] = st["f_entropy"], st["f_logodds"], st["f_margin"]

            done += len(chunk)
            if progress is not None:
                progress(done, n)

        return {"f_write": fw, "f_read": fr, "f_entropy": fe,
                "f_logodds": fl, "f_margin": fm, "n_tokens": nt}

    def measure_corners_batched(
        self,
        cube: SplitSubcube,
        corner_list: list[tuple[int, list[int]]],
        task: Task,
        want_dist: bool = False,
        want_logits: bool = False,
        want_layers: list[int] | None = None,
        batch_size: int = 64,
        progress=None,
    ) -> dict[int, CornerResult]:
        """Same batching as measure_cube_batched, but over an explicit, possibly
        scoped, list of (x, seg_ids) corners instead of always all 2^m -- e.g.
        Delta2's "1 + m + C(m,2)" scoped enumeration. Returns {x: CornerResult},
        keyed by the same bitmask cube.corners() uses, with dist populated when
        want_dist is set (matches measure_corner's want_dist convention).

        want_logits: if given, also capture the RAW (pre-softmax) logit row at
        the answer slot. dist = softmax(logits) is a nonlinear function of
        logits, so a delta2 computed on dist is not the same quantity as one
        computed on logits -- softmax curvature alone produces a nonzero
        probability-space delta2 even with zero underlying logit interaction
        (see the fake-model delta2 test). Use this to
        compute delta2 upstream of that nonlinearity.

        want_layers: if given, also capture the residual-stream vector at each
        listed layer index, at the SAME "answer slot" position (c-1) already
        used for dist/_belief_stats -- the position right after reading
        pre+seg+suf, before the target begins. Same layer-indexing and
        final-comparable-position convention as experiments/residual_stream.py
        (hidden_states[L], 0=embeddings). Costs one extra flag
        (output_hidden_states=True) on the same forward pass, no extra passes.

        MUST run float32: batching + bf16 is not batch-invariant on this model
        (up to 0.7 nats of spurious error at batch>1 in bf16).
        The caller is responsible for loading the model that way; this method
        does not check dtype itself.
        """
        import torch

        pre_ids = self._ids(task.pre)
        suf_ids = self._ids(task.suf)
        tgt_ids = self._ids(task.target)
        pad_id = self.tok.pad_token_id
        if pad_id is None:
            pad_id = self.tok.eos_token_id or 0

        rows = []
        for x, seg in corner_list:
            ids = pre_ids + seg + suf_ids + tgt_ids
            a = len(pre_ids)
            b = a + len(seg)
            c = b + len(suf_ids)
            d = c + len(tgt_ids)
            rows.append((x, ids, a, b, c, d, len(seg)))

        assert all(r[2] >= 1 for r in rows), "task.pre must be non-empty (need context)"

        out: dict[int, CornerResult] = {}
        n = len(rows)
        done = 0
        for start in range(0, n, batch_size):
            chunk = rows[start : start + batch_size]
            L = max(len(r[1]) for r in chunk)
            inp = torch.full((len(chunk), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), L), dtype=torch.long)
            for k, (_, ids, *_rest) in enumerate(chunk):
                inp[k, : len(ids)] = torch.tensor(ids)
                mask[k, : len(ids)] = 1
            inp, mask = inp.to(self.device), mask.to(self.device)

            with torch.no_grad():
                model_out = self.model(inp, attention_mask=mask, output_hidden_states=want_layers is not None)
            logits = model_out.logits.float()
            lp = torch.log_softmax(logits, dim=-1)

            for k, (x, ids, a, b, c, d, nseg) in enumerate(chunk):
                t = torch.tensor(ids, device=self.device)

                def span(s: int, e: int) -> float:
                    g = lp[k, s - 1 : e - 1].gather(1, t[s:e, None]).squeeze(1)
                    return float(-g.sum())

                row = lp[k, c - 1]
                st = _belief_stats(row, logits[k, c - 1], ids[c])
                dist = row.float().exp().cpu().numpy().astype(np.float32) if want_dist else None
                logit_row = logits[k, c - 1].cpu().numpy().astype(np.float32) if want_logits else None
                hidden = None
                if want_layers is not None:
                    hidden = {
                        L: model_out.hidden_states[L][k, c - 1].float().cpu().numpy().astype(np.float32)
                        for L in want_layers
                    }
                out[x] = CornerResult(
                    f_write=span(a, b),
                    f_read=span(c, d),
                    n_tokens=nseg,
                    dist=dist,
                    logits=logit_row,
                    hidden=hidden,
                    **st,
                )

            done += len(chunk)
            if progress is not None:
                progress(done, n)

        return out


def load(model_name: str = "allenai/OLMo-2-1124-7B", device: str = "cuda", dtype: str = "bfloat16"):
    """Convenience loader. Import is lazy so the rest of the package works
    without torch (e.g. for testing the combinatorics and the transform)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=getattr(torch, dtype), device_map=device
    )
    return model, tok