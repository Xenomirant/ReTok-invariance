"""
Single-split sweep (identical construction to single_split_delta_measure.py
and consistency_sweep_measure.py: same 20 EXPANDED_NATURAL_TASKS sentences,
same PRE_NATURAL/SUF="" task, same Lattice.split_neighbors single-split-
neighbor set, same canonical baseline subtraction, same mean-target-entropy
measurement) run against post-training checkpoints, to test whether the
readability section's findings (measured on allenai/OLMo-2-1124-7B, a base
model) are specific to that training stage.

Two verified-comparable groups, kept separate:
  (1) OLMo-2-1124-7B-Instruct -- byte-identical tokenizer to the existing
      base-model data (vocab, merges, full backend serialization all
      confirmed identical), so this is a directly paired comparison against
      the existing Section 3 numbers.
  (2) The Olmo 3 ladder: Olmo-3-1025-7B (base), Olmo-3-7B-Instruct-SFT,
      Olmo-3-7B-Instruct-DPO, Olmo-3-7B-Instruct (RLVR). Verified mutually
      tokenizer-identical (vocab differs only in 4 unused <|extra_id_N|>
      placeholder slots that no ordinary text ever produces; merges and
      pre-tokenizer byte-identical; empirically confirmed all 20 sentences
      tokenize identically across all four). This ladder does NOT share a
      tokenizer with OLMo-2 and must not be pooled with (1) or the existing
      Section 3 numbers.
  Olmo-3-7B-RL-Zero-Mix was excluded after verification found a genuine
  pre-tokenizer difference from the other four ladder checkpoints (not just
  unused special tokens) -- confirmed to change the actual tokenization of
  one of the 20 sentences (a hyphenated compound splits differently). Not
  run.

Usage: python -m retok.sensitivity.experiments.posttraining_sweep_measure <arm_name> <model_path_or_hub_id>
"""
from __future__ import annotations
from retok.paths import OUTPUTS

import os
import sys

import numpy as np
import torch

from ..lattice import Lattice
from ..measure import Measurer, Task, load
from ..sweep_lattice import PRE_NATURAL, EXPANDED_NATURAL_TASKS

OUT_DIR = str(OUTPUTS / "sensitivity" / "posttraining_sweep")


def piece_at_cut(canon_cuts: list[int], j: int) -> int:
    pos = j + 1
    for i in range(len(canon_cuts) - 1):
        if canon_cuts[i] < pos < canon_cuts[i + 1]:
            return i
    return -1


def measure_with_entropy(meas, seg_ids_list, task, batch_size=32):
    """Same core as sweep_lattice.measure_ids_batched, but also returns,
    for the FIRST segmentation in seg_ids_list (assumed canonical), the
    mean entropy (nats) of the predictive distribution across every
    target-token position -- not just the first token, unlike the
    existing f_entropy field."""
    pre = meas.tok.encode(task.pre, add_special_tokens=False)
    suf = meas.tok.encode(task.suf, add_special_tokens=False)
    tgt = meas.tok.encode(task.target, add_special_tokens=False)
    pad_id = meas.tok.pad_token_id
    if pad_id is None:
        pad_id = meas.tok.eos_token_id or 0

    rows_meta = []
    for seg in seg_ids_list:
        ids = pre + seg + suf + tgt
        a, b = len(pre), len(pre) + len(seg)
        c, d = b + len(suf), b + len(suf) + len(tgt)
        rows_meta.append((ids, a, b, c, d))

    f_read_all = []
    canonical_mean_entropy = None
    for start in range(0, len(rows_meta), batch_size):
        chunk = rows_meta[start:start + batch_size]
        L = max(len(ids) for ids, *_ in chunk)
        inp = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, (ids, *_r) in enumerate(chunk):
            inp[k, :len(ids)] = torch.tensor(ids)
            mask[k, :len(ids)] = 1
        inp, mask = inp.to(meas.device), mask.to(meas.device)

        with torch.no_grad():
            res = meas.model(inp, attention_mask=mask)
        logits = res.logits.float()
        lp = torch.log_softmax(logits, dim=-1)

        for k, (ids, a, b, c, d) in enumerate(chunk):
            t = torch.tensor(ids, device=meas.device)
            g = lp[k, c - 1:d - 1].gather(1, t[c:d, None]).squeeze(1)
            f_read_all.append(float(-g.sum()))
            if start == 0 and k == 0:
                row_lp = lp[k, c - 1:d - 1]
                ent = -(row_lp.exp() * row_lp).sum(dim=-1)
                canonical_mean_entropy = float(ent.mean())

    return np.array(f_read_all, dtype=np.float64), canonical_mean_entropy


def measure_sentence(meas, tok, text: str, continuation: str) -> dict:
    lat = Lattice.build(text, tok)
    canon_cuts = lat.canonical_cuts(tok)
    canon_b = lat.cuts_to_boundary_vec(canon_cuts)
    neighbors = lat.split_neighbors(canon_b)

    seg_ids_list = [lat.cuts_to_ids(canon_cuts)] + \
        [lat.cuts_to_ids(lat.boundary_vec_to_cuts(b)) for b in neighbors]
    task = Task(pre=PRE_NATURAL, suf="", target=continuation)
    f_read_all, mean_entropy = measure_with_entropy(meas, seg_ids_list, task, batch_size=32)

    baseline = float(f_read_all[0])
    delta = f_read_all[1:] - baseline

    diffs = [int(np.nonzero(b - canon_b)[0][0]) for b in neighbors]
    pieces = [piece_at_cut(canon_cuts, j) for j in diffs]
    piece_text = [lat.alpha[canon_cuts[p]:canon_cuts[p + 1]] if p >= 0 else "?"
                  for p in pieces]
    n_tok = len(tok.encode(continuation, add_special_tokens=False))
    p_per_tok = float(np.exp(-baseline / max(n_tok, 1)))
    return {"baseline_f_read": baseline, "delta": delta, "n_target_tokens": n_tok,
            "p_per_token": p_per_tok, "canonical_mean_entropy": mean_entropy,
            "piece_index": np.array(pieces), "piece_text": piece_text}


def main():
    arm = sys.argv[1]
    model_path = sys.argv[2]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"arm={arm}  model_path={model_path}", flush=True)
    print("loading...", flush=True)
    model, tok = load(model_path, device="cuda", dtype="float32")
    meas = Measurer(model, tok, device="cuda")

    for idx, (text, cont) in enumerate(EXPANDED_NATURAL_TASKS):
        r = measure_sentence(meas, tok, text, cont)
        in_band = 0.05 <= r["p_per_token"] <= 0.95
        print(f"[{idx:2d}] n_tok={r['n_target_tokens']}  baseline={r['baseline_f_read']:.4f}  "
              f"p/tok={r['p_per_token']:.4f} {'IN' if in_band else 'OUT'}  "
              f"mean_entropy={r['canonical_mean_entropy']:.4f}  "
              f"Delta range=[{r['delta'].min():.4f},{r['delta'].max():.4f}]", flush=True)
        np.savez(os.path.join(OUT_DIR, f"{arm}_sentence_{idx}.npz"),
                 text=text, continuation=cont, arm=arm,
                 baseline_f_read=r["baseline_f_read"], delta=r["delta"],
                 n_target_tokens=r["n_target_tokens"], p_per_token=r["p_per_token"],
                 in_band=in_band, canonical_mean_entropy=r["canonical_mean_entropy"],
                 piece_index=r["piece_index"], piece_text=np.array(r["piece_text"], dtype=object))

    print(f"\nsaved -> {OUT_DIR}/{arm}_sentence_*.npz", flush=True)


if __name__ == "__main__":
    main()
