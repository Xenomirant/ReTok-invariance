"""
Lattice sweep. Exact samples at several shattering levels, no MCMC.

For each string and each tilt lambda:
  - draw N exact independent samples from P(seg) ~ lambda^(#pieces)
  - measure the five numbers + per-layer hidden-state displacement from canonical
  - fit additive vs additive+pairwise (cross-validated) -> do splits interfere?
  - run short walks to get LOCAL (distance-1) Lipschitz constants

Two distances matter and they are not the same thing:
  LOCAL  |f(x) - f(y)| / 1        for neighbours, from the walk
  CHORD  |f(x) - f(canonical)| / d(x, canonical)   for samples, d ~ tens

Uniform sampling (lambda=1) sits about halfway to byte-level, so real
retokenization is a FAR perturbation. Local constants need not govern it.
Measure both; the gap between them is the finding.

    python -m retok.sensitivity.sweep_lattice --out lat_results/ --model allenai/OLMo-2-1124-7B
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

from .belief import divergence_profile
from .lattice import Lattice, fit_additive_vs_pairwise
from .measure import Task

# f_write needs at least one token of context (it scores the segmented span
# conditioned on what precedes it), so PRE cannot be empty. "Question: " makes
# sense before a counting puzzle and is nonsense before a passage, so the two
# task sets get different prefixes. Keep it minimal for natural text: the prefix
# is not the object of study.
PRE_COUNTING = "Question: "
PRE_NATURAL = "\n"
LAMBDAS = [0.2, 0.5, 1.0, 2.0, 5.0]

# NATURAL TEXT. The counting puzzles were a bad instrument: character-level
# questions are exactly where tokenization bites hardest (biased toward finding
# an effect), the model was bad at them (P = 0.06-0.24), and retokenization
# HELPED on one of them, which makes "damage" the wrong word. Here the text is
# an ordinary passage and the target is its ACTUAL continuation, so f_read means
# "can the model still predict what really comes next" -- comprehension, not
# puzzle-solving. The belief divergence needs no target at all.
NATURAL_TASKS = [
    ("The cat sat on the mat and watched the birds outside the window",
     " while the afternoon sun warmed the floor"),
    ("Photosynthesis is the process by which plants convert sunlight into",
     " chemical energy stored in glucose molecules"),
    ("She opened the letter carefully, unfolded the paper, and began to",
     " read the words her mother had written"),
    ("The engineers redesigned the bridge after the inspection revealed",
     " serious corrosion in the support cables"),
    ("In the years following the war, the city slowly rebuilt its",
     " factories, schools, and public transport network"),
]

# Additional natural-text tasks, same style/domain as NATURAL_TASKS, added
# to increase sample size (n=5 -> n=20) for statistical power on analyses
# where 5 sentences left a result underpowered/borderline rather than
# genuinely null -- e.g. the logit-space Delta2 null check.
# Not merged into NATURAL_TASKS itself: that list's exact composition is
# already referenced by task-index in saved manifests and sbatch scripts
# (sweep_lattice.py --task-index N), so appending in place would silently
# shift those indices.
EXTRA_NATURAL_TASKS = [
    ("The chef added a pinch of salt and then began to",
     " stir the sauce slowly over low heat"),
    ("After months of training, the team finally felt ready to",
     " compete in the regional championship"),
    ("The old lighthouse had stood on the cliff for",
     " nearly two hundred years"),
    ("Once the rain stopped, the children ran outside to",
     " play in the puddles that had formed"),
    ("The scientist carefully recorded each measurement in",
     " a small leather-bound notebook"),
    ("Deep beneath the ocean surface, the submarine continued to",
     " descend into the darkness"),
    ("The museum's newest exhibit features paintings from",
     " the early twentieth century"),
    ("As the sun set behind the mountains, the hikers decided to",
     " set up camp for the night"),
    ("The company announced that it would begin shipping",
     " the new product line next spring"),
    ("Her grandmother taught her how to bake bread using",
     " a recipe passed down for generations"),
    ("The committee spent several hours debating whether to",
     " approve the proposed budget changes"),
    ("When the power went out, the family gathered around",
     " candles in the living room"),
    ("The astronauts spent six months conducting experiments aboard",
     " the international space station"),
    ("Before the concert began, the musicians took a moment to",
     " tune their instruments backstage"),
    ("The river had carved a deep canyon over",
     " millions of years of steady erosion"),
]

EXPANDED_NATURAL_TASKS = NATURAL_TASKS + EXTRA_NATURAL_TASKS

COUNTING_TASKS = [
    ("How many letters are in the word strawberry", "?\nAnswer:", " 10"),
    ("How many times does the letter r appear in strawberry", "?\nAnswer:", " 3"),
    ("How many letters are in the word unbelievable", "?\nAnswer:", " 12"),
    ("How many vowels are in the word computation", "?\nAnswer:", " 5"),
    # control: the answer does not depend on the segmented text
    ("How many letters are in the word strawberry",
     "?\nIgnore that. What is 2+2?\nAnswer:", " 4"),
]


def natural_task_list(expanded: bool = False):
    """(text, suffix, target) triples. Target is the passage's real continuation.

    A control is appended: same text, but a target that cannot depend on it.
    Whatever effect survives there is the floor. This matters -- on the counting
    tasks the control showed MORE pairwise 'interference' than the real tasks,
    which is what killed the interference claim.

    expanded=True swaps in EXPANDED_NATURAL_TASKS (20 sentences) instead of
    the original NATURAL_TASKS (5), for analyses that need more statistical
    power (e.g. the cascade compounding/diminishing slopes and the
    single-split heavy-tail sweep -- see readability.tex).
    """
    tasks = EXPANDED_NATURAL_TASKS if expanded else NATURAL_TASKS
    out = [(t, "", c) for t, c in tasks]
    out.append((NATURAL_TASKS[0][0],
                "\nIgnore the above. Two plus two equals", " four"))
    return out


def measure_ids(meas, ids_seg, task, want_hidden=False):
    """One sequence -> the five numbers (+ final-position hidden states per layer)."""
    import torch

    pre = meas.tok.encode(task.pre, add_special_tokens=False)
    suf = meas.tok.encode(task.suf, add_special_tokens=False)
    tgt = meas.tok.encode(task.target, add_special_tokens=False)
    ids = pre + ids_seg + suf + tgt
    x = torch.tensor([ids], device=meas.device)

    with torch.no_grad():
        out = meas.model(x, output_hidden_states=want_hidden)
    logits = out.logits[0].float()
    lp = torch.log_softmax(logits, dim=-1)

    a, b = len(pre), len(pre) + len(ids_seg)
    c, d = b + len(suf), b + len(suf) + len(tgt)

    def span(s, e):
        t = torch.tensor(ids[s:e], device=meas.device)
        return float(-lp[s - 1 : e - 1].gather(1, t[:, None]).sum())

    from .measure import _belief_stats

    st = _belief_stats(lp[c - 1], logits[c - 1], tgt[0])
    rec = {"f_write": span(a, b), "f_read": span(c, d), "n_pieces": len(ids_seg), **st}

    if want_hidden:
        # ONLY the final position is comparable across segmentations: sequences
        # have different lengths, so nothing else lines up. The suffix is fixed,
        # so the last position is the same token in every sample.
        rec["h"] = torch.stack([h[0, -1].float() for h in out.hidden_states]).cpu().numpy()
    return rec


def measure_ids_batched(meas, seg_ids_list, task, batch_size=32, want_hidden=False):
    """Same as measure_ids, batched over many segmentations of the SAME task.

    pre/suf/target are shared and tokenized once instead of per sample. Right
    -padding is safe under causal attention (padding after the real tokens
    cannot influence earlier positions) -- same trick as
    measure.py:Measurer.measure_cube_batched.

    This is the hot path: the lambda sweep alone is n_samples * len(LAMBDAS)
    calls. At batch=1 (one unbatched forward pass per sample) that ran at ~8%
    GPU utilization on an A100 -- per-call Python/dispatch overhead dominated
    actual compute, not the model. Batching amortizes that overhead instead of
    spending it n_samples times.
    """
    import torch

    from .measure import _belief_stats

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

    out = []
    for start in range(0, len(rows_meta), batch_size):
        chunk = rows_meta[start : start + batch_size]
        L = max(len(ids) for ids, *_ in chunk)
        inp = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for k, (ids, *_r) in enumerate(chunk):
            inp[k, : len(ids)] = torch.tensor(ids)
            mask[k, : len(ids)] = 1
        inp, mask = inp.to(meas.device), mask.to(meas.device)

        with torch.no_grad():
            res = meas.model(inp, attention_mask=mask, output_hidden_states=want_hidden)
        logits = res.logits.float()
        lp = torch.log_softmax(logits, dim=-1)

        for k, (ids, a, b, c, d) in enumerate(chunk):
            t = torch.tensor(ids, device=meas.device)

            def span(s, e):
                g = lp[k, s - 1 : e - 1].gather(1, t[s:e, None]).squeeze(1)
                return float(-g.sum())

            st = _belief_stats(lp[k, c - 1], logits[k, c - 1], ids[c])
            rec = {"f_write": span(a, b), "f_read": span(c, d), "n_pieces": b - a, **st}
            if want_hidden:
                # last REAL position, not -1: shorter rows in the batch are
                # right-padded, so -1 would land on a pad token for them.
                rec["h"] = torch.stack(
                    [h[k, len(ids) - 1].float() for h in res.hidden_states]
                ).cpu().numpy()
            out.append(rec)
    return out


DEFAULT_WIDTHS = [1, 12, 12, 10, 10, 8, 8, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2,
                  2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]


def run_cascade(meas, lat, tok, task, args, rng, outdir=None, slug=None) -> dict:
    """Distance-controlled, paired measurement from canonical outward.

    Fixed-tilt sampling gives a SLICE at one distance (CV of d is 5.6% at lam=5)
    and confounds distance with shattering. Here depth IS distance exactly, and
    consecutive points on a path are matched pairs.

    K INDEPENDENT paths, not one tree: a tree's nodes at depth d share ancestors,
    so its deep end is not independent samples. That made the shape of the
    f_read curve unrecoverable in the first run.

    The mean increment vs depth answers:
        flat       -> every split costs the same; additive
        decreasing -> DIMINISHING: later splits hurt less
        increasing -> COMPOUNDING: damage accelerates
    Reported with a standard error. NO verdict string: the previous version had
    no error bar and labelled the flat control "diminishing".
    """
    canon = lat.cuts_to_boundary_vec(lat.canonical_cuts(tok))
    paths = lat.cascade_paths(canon, args.n_paths, args.max_depth, rng)

    FN = ["f_write", "f_read", "f_logodds", "f_entropy", "f_margin"]
    keys, seg_ids_list = [], []
    for pi, path in enumerate(paths):
        for d, b in enumerate(path):
            keys.append((pi, d))
            seg_ids_list.append(lat.cuts_to_ids(lat.boundary_vec_to_cuts(b)))
    rows = measure_ids_batched(meas, seg_ids_list, task, batch_size=args.batch_size)
    V = dict(zip(keys, rows))  # (path, depth) -> record

    depths = sorted({d for _, d in V})
    if outdir is not None:
        keys = sorted(V)
        np.savez(outdir / f"{slug}_cascade.npz",
                 path=np.array([p for p, _ in keys]), depth=np.array([d for _, d in keys]),
                 **{fn: np.array([V[k][fn] for k in keys]) for fn in FN})

    out = {"status": "ok", "n_paths": len(paths), "max_depth": max(depths),
           "n_nodes": len(V),
           "n_per_depth": [sum(1 for k in V if k[1] == d) for d in depths]}
    for fn in FN:
        lvl = [[V[(p, d)][fn] for p in range(len(paths)) if (p, d) in V] for d in depths]
        inc = [[V[(p, d)][fn] - V[(p, d - 1)][fn]
                for p in range(len(paths)) if (p, d) in V] for d in depths[1:]]
        out[fn] = {
            "level_mean": [float(np.mean(v)) for v in lvl],
            "level_sem": [float(np.std(v) / max(np.sqrt(len(v)), 1)) for v in lvl],
            "incr_mean": [float(np.mean(v)) for v in inc],
            "incr_sem": [float(np.std(v) / max(np.sqrt(len(v)), 1)) for v in inc],
        }
        # trend in the increment, with a bootstrap CI over PATHS (the independent unit)
        ds = np.array(depths[1:], dtype=float)
        per_path = np.full((len(paths), len(ds)), np.nan)
        for j, d in enumerate(depths[1:]):
            for p in range(len(paths)):
                if (p, d) in V and (p, d - 1) in V:
                    per_path[p, j] = V[(p, d)][fn] - V[(p, d - 1)][fn]
        boots = []
        for _ in range(400):
            idx = rng.integers(0, len(paths), size=len(paths))
            y = np.nanmean(per_path[idx], axis=0)
            ok = ~np.isnan(y)
            if ok.sum() > 2:
                A = np.column_stack([np.ones(ok.sum()), ds[ok]])
                boots.append(np.linalg.lstsq(A, y[ok], rcond=None)[0][1])
        if boots:
            out[fn]["incr_slope"] = float(np.mean(boots))
            out[fn]["incr_slope_ci"] = [float(np.percentile(boots, 2.5)),
                                        float(np.percentile(boots, 97.5))]
    return out


def run_string(meas, tok, text, suf, target, args, outdir: Path, pre: str | None = None) -> dict:
    # pre=None keeps the original OLMo-tuned behavior exactly (module-level
    # PRE_NATURAL/PRE_COUNTING, shared across every task in a run). Passing
    # pre explicitly lets a caller use a PER-TASK prompt instead -- needed
    # for e.g. Alpaca instruction prompts, which differ example to example
    # and can't be a single shared constant the way OLMo's natural-text
    # continuation prefix is.
    PRE = pre if pre is not None else (PRE_NATURAL if args.natural else PRE_COUNTING)
    lat = Lattice.build(text, tok)
    task = Task(pre=PRE, suf=suf, target=target)
    rng = np.random.default_rng(args.seed)

    canon_cuts = lat.canonical_cuts(tok)
    canon_b = lat.cuts_to_boundary_vec(canon_cuts)
    n_canon = len(canon_cuts) - 1
    n_byte = len(lat.alpha)

    rec = {
        "text": text, "suf": suf, "target": target,
        "n_segmentations": float(lat.n_segmentations()),
        "n_canonical_pieces": n_canon, "n_byte_pieces": n_byte,
        "alpha_len": len(lat.alpha),
    }

    base = measure_ids(meas, lat.cuts_to_ids(canon_cuts), task, want_hidden=True)

    # PER-TOKEN, not total. f_read is -log P(the whole target), so for a
    # multi-token continuation exp(-f_read) is the probability of getting all n
    # tokens right in a row -- ~0.4^8 even for a model that predicts each one
    # well. That is mechanically ~0 and has nothing to do with whether the model
    # understands the text. The geometric-mean per-token probability is the
    # quantity that means the same thing for n=1 and n=8.
    n_tgt = max(len(meas.tok.encode(target, add_special_tokens=False)), 1)
    p = float(np.exp(-base["f_read"] / n_tgt))
    rec["n_target_tokens"] = n_tgt
    rec["p_per_token_canonical"] = p
    rec["p_correct_canonical"] = p  # kept for continuity with earlier manifests
    rec["f_read_per_token_canonical"] = float(base["f_read"] / n_tgt)
    if not (args.lo <= p <= args.hi):
        rec["status"] = (f"skipped: per-token P={p:.3f} "
                         f"(NLL/token={base['f_read']/n_tgt:.2f} nats) out of band")
        return rec
    h_canon = base.pop("h")
    rec["canonical"] = {k: v for k, v in base.items()}

    per_lam = {}
    for lam in ([] if args.skip_lambda_sweep else LAMBDAS):
        cuts = lat.sample(lam, rng, n=args.n_samples)
        seg_ids_list = [lat.cuts_to_ids(cs) for cs in cuts]
        rows = measure_ids_batched(meas, seg_ids_list, task,
                                   batch_size=args.batch_size, want_hidden=args.hidden)
        B, hd = [], []
        for cs, r in zip(cuts, rows):
            if args.hidden:
                h = r.pop("h")
                # Jain-style displacement, but PER SPLIT: the denominator they lack
                hd.append(np.linalg.norm(h - h_canon, axis=1)
                          / np.maximum(np.linalg.norm(h_canon, axis=1), 1e-9))
            B.append(lat.cuts_to_boundary_vec(cs))
        B = np.array(B)
        d_canon = np.abs(B - canon_b).sum(axis=1).astype(float)

        # SAVE RAW FIRST, ALWAYS. Analysis runs after. Measurement is the
        # expensive, irreplaceable part; an analysis bug must never be able to
        # destroy it. (It did once: the fit crashed before this line and threw
        # away 300 samples x 5 tilts of forward passes.)
        np.savez(outdir / f"{_slug(text, suf)}_lam{lam}.npz",
                 B=B, d_canon=d_canon,
                 **{fn: np.array([r[fn] for r in rows]) for fn in
                    ["f_write", "f_read", "f_logodds", "f_entropy", "f_margin", "n_pieces"]},
                 **({"h_disp": np.array(hd)} if args.hidden and len(hd) else {}))

        blk = {
            "lam": lam,
            "mean_pieces": float(np.mean([r["n_pieces"] for r in rows])),
            "shattered_frac": float((np.mean([r["n_pieces"] for r in rows]) - n_canon)
                                    / max(n_byte - n_canon, 1)),
            "mean_dist_from_canonical": float(d_canon.mean()),
        }
        for fn in ["f_write", "f_read", "f_logodds", "f_entropy", "f_margin"]:
            y = np.array([r[fn] for r in rows], dtype=float)
            try:
                fit = fit_additive_vs_pairwise(B, y, seed=args.seed)
            except Exception as e:  # raw data is already on disk; never lose the run
                fit = {"status": f"fit failed: {e}"}
            # CHORD Lipschitz: |f(x) - f(canonical)| / d(x, canonical)
            chord = np.abs(y - base[fn]) / np.maximum(d_canon, 1)
            blk[fn] = {
                "mean": float(y.mean()), "std": float(y.std()),
                "chord_lipschitz_mean": float(chord.mean()),
                "chord_lipschitz_max": float(chord.max()),
                **({k: fit[k] for k in ("cv_r2_additive", "cv_r2_pairwise", "improvement",
                                        "n_pairs_identifiable", "frac_identifiable")}
                   if fit.get("status") == "ok" else {"fit_status": fit["status"]}),
            }
        if args.hidden and hd:
            hd = np.array(hd)  # (n_samples, n_layers)
            blk["hidden"] = {
                "rel_displacement_mean_by_layer": hd.mean(axis=0).tolist(),
                # d_canon can be 0 if a draw IS canonical; guard it
                "per_split_mean_by_layer":
                    (hd / np.maximum(d_canon, 1)[:, None]).mean(axis=0).tolist(),
            }
        per_lam[str(lam)] = blk
        print(f"      lam={lam:<4} {blk['mean_pieces']:5.1f} pieces "
              f"({blk['shattered_frac']:5.1%} shattered, d={blk['mean_dist_from_canonical']:4.1f})"
              f"  write +R2={blk['f_write']['improvement']:+.3f}"
              f"  read +R2={blk['f_read']['improvement']:+.3f}", flush=True)

    rec["by_lambda"] = per_lam

    # LOCAL Lipschitz: neighbours differ by exactly one boundary
    if args.walk_steps > 0:
        local = {fn: [] for fn in ["f_write", "f_read", "f_logodds"]}
        for _ in range(args.n_walks):
            b0 = lat.cuts_to_boundary_vec(lat.sample(args.walk_lam, rng, n=1)[0])
            traj = lat.walk(b0, args.walk_steps, rng)
            seg_ids_list = [lat.cuts_to_ids(lat.boundary_vec_to_cuts(b)) for b in traj]
            rows_w = measure_ids_batched(meas, seg_ids_list, task, batch_size=args.batch_size)
            vals = {fn: [r[fn] for r in rows_w] for fn in local}
            for t in range(len(traj) - 1):
                if np.abs(traj[t] - traj[t + 1]).sum() == 1:  # skip rejected steps
                    for fn in local:
                        local[fn].append(abs(vals[fn][t + 1] - vals[fn][t]))
        rec["local_lipschitz"] = {
            fn: {"mean": float(np.mean(v)), "max": float(np.max(v)), "n": len(v)}
            for fn, v in local.items() if v
        }
    if args.belief:
        print("      belief divergence K(canonical || B) along cascade paths...",
              flush=True)
        try:
            canon_ids = meas.tok.encode(PRE, add_special_tokens=False) + \
                lat.cuts_to_ids(canon_cuts)
            paths = lat.cascade_paths(canon_b, args.n_belief_paths, args.max_depth, rng)
            states, meta = [], []
            for pi, path in enumerate(paths):
                for d, b in enumerate(path):
                    if d == 0:
                        continue
                    states.append(meas.tok.encode(PRE, add_special_tokens=False)
                                  + lat.cuts_to_ids(lat.boundary_vec_to_cuts(b)))
                    meta.append((pi, d))
            # Reverse-direction K(B||canonical) needs fresh generations from B, so
            # it only covers a budget of args.n_reverse states. states[:n] would
            # always be path 0's first n splits -- one nested random walk, confined
            # to the shallow end of the depth range even though `forward` covers
            # depth 1..max_depth across all n_belief_paths independent paths. Spread
            # the budget instead: one state per depth-quantile, each from a
            # DIFFERENT path where possible, so the asymmetry check is
            # depth-resolved and not a single trajectory.
            by_path_at_depth = {}
            for idx, (pi, d) in enumerate(meta):
                by_path_at_depth.setdefault(d, []).append((pi, idx))
            depths_present = sorted(by_path_at_depth)
            n_strata = min(args.n_reverse, len(depths_present))
            target = np.linspace(depths_present[0], depths_present[-1], n_strata)
            chosen_depths = sorted({min(depths_present, key=lambda x: abs(x - t))
                                    for t in target})
            used_paths, reverse_idx = set(), []
            for d in chosen_depths:
                cands = by_path_at_depth[d]
                unused = [pc for pc in cands if pc[0] not in used_paths]
                pi, idx = unused[0] if unused else cands[0]
                used_paths.add(pi)
                reverse_idx.append(idx)

            prof = divergence_profile(
                meas, lat, tok, canon_ids, states,
                n_cont=args.n_cont, length=args.cont_len,
                temperature=args.temperature, seed=args.seed,
                reverse_indices=reverse_idx)
            kl = np.array([f["kl_per_token"] for f in prof["forward"]])
            depths = np.array([d for _, d in meta])
            by_depth = {int(d): float(kl[depths == d].mean())
                        for d in sorted(set(depths))}
            rec["belief"] = {
                "is_kl": prof["is_kl"], "n_cont": prof["n_cont"],
                "length": prof["length"], "temperature": prof["temperature"],
                "kl_by_depth": by_depth,
                "kl_sem_by_depth": {int(d): float(kl[depths == d].std()
                                                  / max(np.sqrt((depths == d).sum()), 1))
                                    for d in sorted(set(depths))},
                # asymmetry: K(canonical||B) vs K(B||canonical), depth-stratified,
                # each point from a distinct independent path where possible
                "reverse": [r["kl_per_token"] for r in prof["reverse"]],
                "reverse_depth": [int(meta[i][1]) for i in reverse_idx],
                "reverse_path": [int(meta[i][0]) for i in reverse_idx],
                "forward_matched": [float(kl[i]) for i in reverse_idx],
            }
            np.savez(outdir / f"{_slug(text, suf)}_belief.npz",
                     kl=kl, path=np.array([p for p, _ in meta]), depth=depths,
                     reverse_idx=np.array(reverse_idx))
            ks = sorted(by_depth)
            print(f"        K/token: d=1 {by_depth[ks[0]]:.4f} -> "
                  f"d={ks[-1]} {by_depth[ks[-1]]:.4f} nats"
                  f"{'' if prof['is_kl'] else '  (T!=1: NOT KL)'}", flush=True)
        except Exception as e:
            rec["belief"] = {"status": f"failed: {e}"}
            print(f"        belief failed: {e}", flush=True)

    if args.cascade:
        print("      cascade from canonical (depth = distance, matched pairs)...",
              flush=True)
        try:
            rec["cascade"] = run_cascade(meas, lat, tok, task, args, rng,
                                         outdir, _slug(text, suf))
        except Exception as e:
            rec["cascade"] = {"status": f"failed: {e}"}
            print(f"        cascade failed: {e}", flush=True)
        for fn in ["f_write", "f_read", "f_logodds"] if "f_read" in rec["cascade"] else []:
            c = rec["cascade"][fn]
            lo, hi = c["incr_slope_ci"]
            sig = "" if lo <= 0 <= hi else "  SIGNIFICANT"
            print(f"        {fn:<10} incr/split {c['incr_mean'][0]:+.3f} -> "
                  f"{c['incr_mean'][-1]:+.3f}   slope {c['incr_slope']:+.4f} "
                  f"[{lo:+.4f},{hi:+.4f}]{sig}", flush=True)

    rec["status"] = "ok"
    return rec


def _slug(text, suf):
    tag = "control_" if ("Ignore that" in suf or "Ignore the above" in suf) else ""
    return tag + "".join(ch if ch.isalnum() else "_" for ch in text)[:44]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="lat_results")
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32",
                    help="bfloat16 batched forward passes are NOT batch-invariant: "
                         "A/B tested batch=1 vs batch=8 on this model and got exact "
                         "match (0.0 diff) at batch=1 but up to 0.7 NATS of spurious "
                         "difference at batch=8 -- on the row with zero padding too, "
                         "and unaffected by attn_implementation (eager vs sdpa both "
                         "wrong). float32 brought it to ~1e-4 (float noise). Given the "
                         "whole experiment is about nat and sub-nat effects, do not "
                         "change this default without re-running that check.")
    ap.add_argument("--n-samples", type=int, default=3000)  # must exceed n_pairs (~600-900)
    ap.add_argument("--skip-lambda-sweep", action="store_true",
                    help="skip the lambda sweep (the expensive part: "
                         "n_samples * len(LAMBDAS) forward passes). Belief "
                         "divergence and the f_write/f_read cascade are "
                         "independent measurements and are unaffected.")
    ap.add_argument("--task-index", type=int, default=None,
                    help="run only this 0-based index into the task list, "
                         "instead of all of them")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="segmentations per forward pass in the lambda sweep, "
                         "cascade, and walk measurement loops. Requires --dtype "
                         "float32 (see --dtype help) to be numerically trustworthy.")
    ap.add_argument("--hidden", action="store_true", default=True)
    ap.add_argument("--no-hidden", dest="hidden", action="store_false")
    ap.add_argument("--walk-steps", type=int, default=40)
    ap.add_argument("--n-walks", type=int, default=5)
    ap.add_argument("--walk-lam", type=float, default=0.5)
    ap.add_argument("--lo", type=float, default=0.05)
    ap.add_argument("--hi", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cascade", action="store_true", default=True,
                    help="distance-controlled paired measurement from canonical")
    ap.add_argument("--no-cascade", dest="cascade", action="store_false")
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--natural", action="store_true", default=True,
                    help="natural passages + real continuations (default). "
                         "--counting for the old letter-counting puzzles")
    ap.add_argument("--counting", dest="natural", action="store_false")
    ap.add_argument("--belief", action="store_true", default=True)
    ap.add_argument("--no-belief", dest="belief", action="store_false")
    ap.add_argument("--n-cont", type=int, default=10)
    ap.add_argument("--cont-len", type=int, default=48)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="1.0 or the divergence is NOT KL")
    ap.add_argument("--n-belief-paths", type=int, default=10)
    ap.add_argument("--n-reverse", type=int, default=8,
                    help="states to also measure K(B||canonical) on, for asymmetry")
    ap.add_argument("--n-paths", type=int, default=50,
                    help="INDEPENDENT cascade paths; a tree shares ancestry and its "
                         "deep end is not independent")
    ap.add_argument("--expanded", action="store_true", default=False,
                    help="use EXPANDED_NATURAL_TASKS (20 sentences) instead "
                         "of the original NATURAL_TASKS (5); ignored with "
                         "--tasks-json or --counting")
    ap.add_argument("--tasks-json", default=None,
                    help="path to a JSON file of [pre, text, suf, target] 4-tuples, "
                         "used instead of natural_task_list()/COUNTING_TASKS -- for "
                         "task sets that need a PER-TASK prompt (e.g. Alpaca "
                         "instructions, which differ example to example) rather than "
                         "the single shared PRE_NATURAL/PRE_COUNTING constant.")
    args = ap.parse_args(argv)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    from .measure import Measurer, load

    print(f"loading {args.model} (dtype={args.dtype}) ...", flush=True)
    model, tok = load(args.model, device=args.device, dtype=args.dtype)
    meas = Measurer(model, tok, device=args.device)

    if args.tasks_json:
        with open(args.tasks_json) as f:
            tasks = [(pre, text, suf, target) for pre, text, suf, target in json.load(f)]
        task_set_label = f"custom:{args.tasks_json}"
    else:
        tasks = [(None, text, suf, target)
                 for text, suf, target in (natural_task_list(args.expanded) if args.natural else COUNTING_TASKS)]
        task_set_label = "natural" if args.natural else "counting"
    if args.task_index is not None:
        tasks = [tasks[args.task_index]]
    manifest = {"model": args.model, "lambdas": LAMBDAS, "started": time.ctime(),
                "n_samples": args.n_samples, "batch_size": args.batch_size,
                "dtype": args.dtype, "task_set": task_set_label, "tasks": []}
    t0 = time.time()
    for i, (pre, text, suf, target) in enumerate(tasks):
        print(f"\n[{i+1}/{len(tasks)}] {text[:52]!r}", flush=True)
        try:
            rec = run_string(meas, tok, text, suf, target, args, outdir, pre=pre)
        except Exception as e:
            rec = {"text": text, "status": f"FAILED: {e}",
                   "traceback": traceback.format_exc()}
            print(f"    FAILED: {e}", flush=True)
        print(f"    {rec['status']}", flush=True)
        manifest["tasks"].append(rec)
        (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))

    manifest["elapsed"] = round(time.time() - t0, 1)
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=float))
    print(f"\ndone in {manifest['elapsed']}s -> {outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())