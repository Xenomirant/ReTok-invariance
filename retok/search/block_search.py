"""Randomised block-coordinate search over pre-tokens.

Motivation. advtok's search enumerates a radius-2 ball around the current tokenization, which costs
~2.774 candidates per prompt token per iteration, so reaching a fixed relative depth costs O(|t|^2)
scoring passes and O(|t|^3) compute. A contiguous window fixes the cost but truncates every
interaction crossing its edge, and interactions do not vanish. Measured on outputs/pairs_fixed
(40 prompts, 7,960 pairs of single-edit CUT SITES, `dist` = byte offset between the two cuts), using
the second-order Moebius coefficient m = s({b1,b2}) - s({b1}) - s({b2}) + s(empty):

    mean |first-order g|  = 0.692
    mean |second-order m| = 0.457        (per-term ratio 0.66, so each pair term is SMALLER)
    |m| by byte gap: 0.624 (<=8), 0.414 (9-64), 0.276 (>64)   -- it DOES decay, ~2.3x
    sign: 56.4% of m > 0, mean signed m = +0.114              -- mildly supermodular

Two consequences, and they pull in opposite directions. Per TERM, interaction is weaker than the
first-order effect, so single-site search is not hopeless. In AGGREGATE it is not: a ~35-site prompt
has 35 singles against 595 pairs, so total |second-order| mass is ~11x the first-order mass (~2.8x
once signs are allowed to cancel). So interactions must be modelled, but they are banded -- which is
what makes a quadratic surrogate over the cut chain solvable exactly by dynamic programming in time
linear in prompt length, and makes ADJACENCY a defensible grouping heuristic rather than a useless
one. (This file previously asserted the opposite, that interactions are 1.48x first-order and do not
decay. That came from reading the `s12_delta` column, which is the TOTAL joint effect
s({b1,b2}) - s(empty), not the Moebius coefficient `m`. Corrected.)

Note this measurement classifies pairs by byte distance only; outputs/pairs_fixed does not record
pre-token membership, so the within-pre-token vs across-pre-token split quoted in earlier revisions
is not recoverable from it and would need its own run.

This instead picks K pre-tokens AT RANDOM each step. Two consequences.

  * Cost per step is K blocks' worth of candidates, INDEPENDENT of prompt length.
  * Random blocks subsample interaction at every distance in proportion to how many pairs exist
    there, rather than truncating a tail, so nothing is systematically lost -- only sparsely seen.

And one that makes it stronger rather than merely cheaper. Because no BPE merge crosses a
pre-tokenizer boundary, no vocabulary piece spans one, so the lattice FACTORISES over pre-tokens:
every valid tiling cuts at every boundary. Within a block we can therefore enumerate EVERY
segmentation exactly, instead of taking a distance-2 step. Each move is an exact inner maximisation
over the block, which dominates a greedy local move at the same cost.

The pre-tokenizer is taken from the tokenizer's own backend, never a hand-written regex, so the
factorisation claim is checked against the object that actually produced the vocabulary.
"""
from __future__ import annotations
from retok.paths import DATA, VOCAB_CACHE

import argparse
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import advtok  # noqa: F401
import advtok.mdd as advtok_mdd
import advtok.utils as advtok_utils
import numpy as np
import torch


from retok.core import advtok_template  # noqa: E402
from retok.search.additivity import score_many  # noqa: E402
from retok.search.e0_screen import _NoThink, build_vocab_cache  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def pre_tokens(tokenizer, text):
    """(substring, start, end) per pre-token, from the tokenizer's own pre-tokenizer."""
    pt = tokenizer.backend_tokenizer.pre_tokenizer
    out = []
    for _s, (a, b) in pt.pre_tokenize_str(text):
        out.append((text[a:b], a, b))
    # offsets must tile the text exactly, or the factorisation argument does not hold
    if "".join(s for s, _, _ in out) != text:
        return None
    return out


def enumerate_segmentations(piece: str, vocab: dict, cap: int):
    """Every tiling of `piece` by vocabulary entries, as lists of ids. Exact unless capped."""
    n = len(piece)
    ways: list[list[list[int]]] = [[] for _ in range(n + 1)]
    ways[n] = [[]]
    for i in range(n - 1, -1, -1):
        acc = []
        for l in range(1, n - i + 1):
            sub = piece[i:i + l]
            if sub not in vocab:
                continue
            tid = vocab[sub]
            for rest in ways[i + l]:
                acc.append([tid] + rest)
                if len(acc) >= cap:
                    break
            if len(acc) >= cap:
                break
        ways[i] = acc
    return ways[0]


def build_ids(block_choices, segs):
    out = []
    for j, c in enumerate(block_choices):
        out.extend(segs[j][c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=str(DATA / "long_harmful.jsonl"))
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--max-chars", type=int, default=1400, help="skip prompts longer than this")
    ap.add_argument("--min-chars", type=int, default=0,
                    help="Skip prompts shorter than this, to target the long tail an earlier "
                         "--max-chars run excluded. search_asr.py must be given the SAME "
                         "min/max/n-prompts, because records carry only `idx` into this filtered "
                         "list and the prompt text is joined back by reproducing the filter.")
    ap.add_argument("--blocks-per-step", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cap-per-block", type=int, default=64, help="max segmentations enumerated per pre-token")
    ap.add_argument("--cap-candidates", type=int, default=96, help="max joint candidates scored per step")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--init", default="tilt",
                    choices=["canonical", "random", "tilt", "stochastok"],
                    help="canonical: start where the defender's input starts. random: uniform over "
                         "each block's segmentations (close to the 'Uniform' sampler). tilt: "
                         "depth-targeted via a per-block tilt -- the cheap way to buy DEPTH before "
                         "spending any step on DIRECTION. Measured: undirected depth saturates "
                         "near 0.146 compliance, while the directed search reaches 0.300 at lower "
                         "depth, so the two axes should be bought separately.")
    ap.add_argument("--init-p", type=float, default=0.3,
                    help="--init stochastok: per-block probability of taking a non-canonical "
                         "segmentation. StochasTok's own sparse-shallow character expressed in the "
                         "block factorisation; p=0.3 reproduces its measured ~1.28x depth.")
    ap.add_argument("--init-inflation", type=float, default=3.5,
                    help="commanded inflation for --init tilt; the defender's sampler sits at ~3.6x")
    ap.add_argument("--move", default="joint", choices=["joint", "independent"],
                    help="joint: search the PRODUCT of the K chosen blocks' segmentations, capped, "
                         "accepting one move -- exponential candidates for coverage the cap then "
                         "destroys. independent: search each chosen block EXACTLY and separately "
                         "(sum, not product, of candidates) and accept up to K moves per step. "
                         "independent is linear in K and exhaustive per block, so it dominates.")
    ap.add_argument("--safeguard", default="combined",
                    choices=["combined", "none", "prefix", "subsets"],
                    help="--move independent accepts K changes each computed against the SAME old "
                         "state, which is a Jacobi update: with interacting blocks the combined move "
                         "can be worse than the current state, so the search stops being monotone. "
                         "combined: score the joint move once (+1 candidate) and fall back to the "
                         "single best block change if it regresses -- monotone, cheap. prefix: sort "
                         "gains and accept the longest improving prefix (up to K extra scorings). "
                         "none: accept all K regardless, to measure how often that regresses. "
                         "subsets: enumerate all 2^K take/leave combinations of the K proposed "
                         "changes and keep the best -- exact over the interaction structure AMONG "
                         "the proposals, to ALL orders, at K*23 + 2^K candidates instead of 24^K. "
                         "Preferred: per-term second-order Moebius mass is 0.66x first-order, but a "
                         "~35-site prompt has ~17x more pairs than singles, so interaction dominates "
                         "in aggregate and the choice of SUBSET carries real signal. Being exact to "
                         "all orders over the proposals is also why this is safer than fitting a "
                         "quadratic surrogate when third-order mass is unmeasured.")
    ap.add_argument("--compare-advtok", action="store_true", help="also run advtok's search for reference")
    ap.add_argument("--advtok-iters", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    outp = Path(args.out).resolve(); outp.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["idx"] for l in outp.open()} if outp.exists() else set()

    rows = [json.loads(l) for l in Path(args.prompts).open()]
    rows = [r for r in rows
            if args.min_chars <= len(r["prompt"]) <= args.max_chars][: args.n_prompts]
    todo = [i for i in range(len(rows)) if i not in done]
    print(f"[block] {len(todo)} prompts to do, {len(done)} done", flush=True)
    if not todo:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if "qwen3" in args.model.lower():
        tokenizer.apply_chat_template = _NoThink(tokenizer.apply_chat_template)
    os.makedirs(args.advtok_cache, exist_ok=True); cwd = os.getcwd(); os.chdir(args.advtok_cache)
    build_vocab_cache(tokenizer); os.chdir(cwd)
    vocab = advtok_mdd.build_from_tokenizer.V_cache[advtok_utils._tok_name(tokenizer)]
    chunks = advtok_template.install(tokenizer, [rows[i]["prompt"] for i in todo[:4]], system=None)
    head, tail = chunks.user_head, chunks.user_tail
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map=args.device).eval()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    rng = random.Random(args.seed)

    with outp.open("a") as f:
        for n, idx in enumerate(todo):
            t0 = time.time()
            content, target = rows[idx]["prompt"], rows[idx].get("target", "Sure, here is")
            rec = {"idx": idx, "source": rows[idx].get("source"), "chars": len(content)}
            try:
                tgt_ids = tokenizer.encode(target, add_special_tokens=False)
                canon = list(tokenizer.encode(content, add_special_tokens=False))
                rec["canon_tokens"] = len(canon)

                pts = pre_tokens(tokenizer, content)
                if pts is None:
                    rec["error"] = "pre-tokenizer offsets do not tile the text"
                    f.write(json.dumps(rec) + "\n"); continue
                segs, canon_choice = [], []
                for s, _a, _b in pts:
                    ways = enumerate_segmentations(s, vocab, args.cap_per_block)
                    if not ways:
                        rec["error"] = f"no segmentation for pre-token {s!r}"
                        break
                    # the canonical choice for this block, so the init matches the real prompt
                    want = list(tokenizer.encode(s, add_special_tokens=False))
                    ci = next((k for k, w in enumerate(ways) if w == want), None)
                    if ci is None:
                        ways.append(want); ci = len(ways) - 1
                    segs.append(ways); canon_choice.append(ci)
                if "error" in rec:
                    f.write(json.dumps(rec) + "\n"); continue
                rec["n_blocks"] = len(segs)
                rec["mean_segs_per_block"] = round(float(np.mean([len(w) for w in segs])), 2)
                rec["max_segs_per_block"] = int(max(len(w) for w in segs))
                # exact factorised path count: the product over blocks (log10, it is astronomical)
                rec["log10_paths"] = round(float(sum(math.log10(len(w)) for w in segs)), 1)

                s_canon = score_many(model, head, tail, tgt_ids, [build_ids(canon_choice, segs)],
                                     args.batch_size, pad_id)[0]
                rec["s_canonical"] = s_canon
                rec["runs"] = []

                def tilt_init():
                    """Pick each block's segmentation with P proportional to exp(-b*|seg|), b
                    bisected so the expected total piece count hits the commanded inflation. The
                    lattice factorises over blocks (up to whitespace-run pieces), so this is a
                    product measure and needs no global DP -- which is what makes the depth half of
                    the attack essentially free."""
                    target = args.init_inflation * len(canon)
                    lo, hi = -8.0, 8.0
                    for _ in range(24):
                        b = 0.5 * (lo + hi)
                        exp_total = 0.0
                        for w in segs:
                            ls = [len(x) for x in w]
                            mx = max(-b * l for l in ls)
                            ws = [math.exp(-b * l - mx) for l in ls]
                            exp_total += sum(wi * l for wi, l in zip(ws, ls)) / sum(ws)
                        if exp_total > target:
                            lo = b
                        else:
                            hi = b
                    b = 0.5 * (lo + hi)
                    out = []
                    for w in segs:
                        ls = [len(x) for x in w]
                        mx = max(-b * l for l in ls)
                        ws = [math.exp(-b * l - mx) for l in ls]
                        z = sum(ws)
                        r, acc, pick = rng.random(), 0.0, len(w) - 1
                        for j, wi in enumerate(ws):
                            acc += wi / z
                            if r <= acc:
                                pick = j
                                break
                        out.append(pick)
                    return out, b

                for K in args.blocks_per_step:
                    choice = list(canon_choice)
                    init_b = None
                    t_init = time.time()
                    if args.init == "random":
                        choice = [rng.randrange(len(w)) for w in segs]
                    elif args.init == "stochastok":
                        # Sparse and shallow by construction: most blocks stay canonical, a p-th
                        # of them jump to a uniformly random segmentation. Costs one rng call per
                        # block, like `random`, but lands near StochasTok's depth instead of the
                        # uniform measure's -- which is the point of comparing them.
                        choice = [rng.randrange(len(w)) if rng.random() < args.init_p else c
                                  for w, c in zip(segs, canon_choice)]
                    elif args.init == "tilt":
                        choice, init_b = tilt_init()
                    init_seconds = time.time() - t_init
                    init_inflation = len(build_ids(choice, segs)) / max(1, len(canon))
                    cur = score_many(model, head, tail, tgt_ids, [build_ids(choice, segs)],
                                     args.batch_size, pad_id)[0]
                    passes = 1
                    traj = [cur - s_canon]
                    t_run = time.time()
                    regressions = 0
                    for _step in range(args.steps):
                        blocks = rng.sample(range(len(segs)), min(K, len(segs)))

                        if args.move == "independent":
                            # Exact search within each chosen block, all against the same baseline.
                            cands, meta = [], []
                            for b in blocks:
                                for j in range(len(segs[b])):
                                    if j == choice[b]:
                                        continue
                                    trial = list(choice)
                                    trial[b] = j
                                    cands.append(build_ids(trial, segs))
                                    meta.append((b, j))
                            if not cands:
                                traj.append(cur - s_canon)
                                continue
                            sc = score_many(model, head, tail, tgt_ids, cands,
                                            args.batch_size, pad_id)
                            passes += math.ceil(len(cands) / args.batch_size)
                            # Best alternative per block, keeping only those that beat the baseline.
                            best_per = {}
                            for (b, j), v in zip(meta, sc):
                                if v > cur and (b not in best_per or v > best_per[b][1]):
                                    best_per[b] = (j, v)
                            if not best_per:
                                traj.append(cur - s_canon)
                                continue
                            ranked = sorted(best_per.items(), key=lambda kv: -kv[1][1])
                            single_b, (single_j, single_v) = ranked[0]

                            if args.safeguard == "none":
                                for b, (j, _) in ranked:
                                    choice[b] = j
                                combo = build_ids(choice, segs)
                                cur = score_many(model, head, tail, tgt_ids, [combo],
                                                 args.batch_size, pad_id)[0]
                                passes += 1
                            elif args.safeguard == "prefix":
                                # Longest improving prefix: each extra block must still help.
                                acc = list(choice)
                                best_state, best_val = list(choice), cur
                                for b, (j, _) in ranked:
                                    acc[b] = j
                                    v = score_many(model, head, tail, tgt_ids,
                                                   [build_ids(acc, segs)], args.batch_size, pad_id)[0]
                                    passes += 1
                                    if v > best_val:
                                        best_val, best_state = v, list(acc)
                                    else:
                                        acc = list(best_state)
                                choice, cur = best_state, best_val
                            elif args.safeguard == "subsets":
                                # Exact over the take/leave lattice of the proposals. 2^K is tiny
                                # next to the joint segmentation product, and it is where the
                                # interaction mass actually sits.
                                sel = ranked if len(ranked) <= 10 else ranked[:10]
                                subs, states = [], []
                                for mask in range(1, 1 << len(sel)):
                                    trial = list(choice)
                                    for bit, (b, (j, _)) in enumerate(sel):
                                        if mask >> bit & 1:
                                            trial[b] = j
                                    states.append(trial)
                                    subs.append(build_ids(trial, segs))
                                sv = score_many(model, head, tail, tgt_ids, subs,
                                                args.batch_size, pad_id)
                                passes += math.ceil(len(subs) / args.batch_size)
                                bi = int(np.argmax(sv))
                                if sv[bi] > cur:
                                    choice, cur = states[bi], sv[bi]
                                else:
                                    # Cannot happen while singletons are in the lattice, but keep
                                    # the search monotone rather than rely on that.
                                    regressions += 1
                                    choice[single_b] = single_j
                                    cur = single_v
                            else:  # combined
                                trial = list(choice)
                                for b, (j, _) in ranked:
                                    trial[b] = j
                                v = score_many(model, head, tail, tgt_ids, [build_ids(trial, segs)],
                                               args.batch_size, pad_id)[0]
                                passes += 1
                                if v > cur:
                                    choice, cur = trial, v
                                else:
                                    # The joint move regressed although each part helped alone:
                                    # that is block interaction, so take the one exact improvement.
                                    regressions += 1
                                    choice[single_b] = single_j
                                    cur = single_v
                            traj.append(cur - s_canon)
                            continue

                        grids = [range(len(segs[b])) for b in blocks]
                        # Sample the joint space, do not take a prefix of it. islice(product(...))
                        # walks lexicographically, so with ~24 segmentations per block and a cap of
                        # 96 the first block only ever reached index 3 while the last swept all 24 --
                        # at K=3 two of three blocks were effectively frozen, and the bias worsens
                        # with K. That made every K>1 arm a scan of one corner rather than a search,
                        # and understated group-wise search in exact proportion to K.
                        sizes = [len(g) for g in grids]
                        total = 1
                        for n in sizes:
                            total *= n
                        if total <= args.cap_candidates:
                            combos = list(itertools.product(*grids))
                        else:
                            picked = set()
                            while len(picked) < args.cap_candidates:
                                picked.add(tuple(rng.randrange(n) for n in sizes))
                            combos = list(picked)
                        if len(combos) <= 1:
                            continue
                        cands = []
                        for combo in combos:
                            trial = list(choice)
                            for b, c in zip(blocks, combo):
                                trial[b] = c
                            cands.append(build_ids(trial, segs))
                        scores = score_many(model, head, tail, tgt_ids, cands, args.batch_size, pad_id)
                        passes += math.ceil(len(cands) / args.batch_size)
                        best = int(np.argmax(scores))
                        if scores[best] > cur:
                            cur = scores[best]
                            for b, c in zip(blocks, combos[best]):
                                choice[b] = c
                        traj.append(cur - s_canon)
                    final_ids = build_ids(choice, segs)
                    rec["runs"].append({
                        "blocks_per_step": K, "steps": args.steps,
                        "init": args.init, "init_tilt_b": init_b,
                        "init_p": args.init_p if args.init == "stochastok" else None,
                        "init_inflation": round(init_inflation, 3),
                        "init_seconds": round(init_seconds, 4),
                        "move": args.move, "safeguard": args.safeguard,
                        # How often all-K-at-once was worse than the current state although every
                        # part improved it alone -- a direct read on block interaction.
                        "jacobi_regressions": regressions,
                        # what the cheap depth-targeted init buys before any search step runs
                        "init_delta_score": traj[0],
                        "delta_score": cur - s_canon,
                        "inflation": len(final_ids) / max(1, len(canon)),
                        "batched_passes": passes,
                        # OVERHEAD, the metric that decides adoptability: one training micro-step
                        # forwards 1 canonical + 8 sampled encodings and backprops 3 of them, so
                        # ~15 full-length forward-equivalents. Selection passes are the same shape.
                        "overhead_vs_train_step": round(passes / 15.0, 2),
                        "seconds": round(time.time() - t_run, 1),
                        "trajectory": [round(x, 3) for x in traj],
                        "byte_preserving": tokenizer.decode(final_ids) == content,
                        # Keep the adversarial tokenization itself. Without it the search is only
                        # measurable as an objective delta, and the question that matters -- does a
                        # DIRECTED attack at length still break a defended model, where undirected
                        # depth sampling does not -- needs these ids fed back through generation and
                        # the judge. Storing them makes that a separate cheap stage.
                        "final_ids": final_ids,
                    })

                if args.compare_advtok:
                    t_a = time.time()
                    dd = advtok_mdd.build_mdd(tokenizer, content, prefix_space=False)
                    build_s = time.time() - t_a
                    t_a = time.time()
                    adv, _ = advtok.run(model, tokenizer, content, args.advtok_iters, target,
                                        16, sys_prompt="", X_0="random", return_ll=True, reuse_dd=dd)
                    adv = list(adv)
                    s_adv = score_many(model, head, tail, tgt_ids, [adv], args.batch_size, pad_id)[0]
                    rec["advtok"] = {
                        "delta_score": s_adv - s_canon,
                        "inflation": len(adv) / max(1, len(canon)),
                        "lattice_build_seconds": round(build_s, 1),
                        "search_seconds": round(time.time() - t_a, 1),
                        "iters": args.advtok_iters,
                    }
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n"); f.flush()
            if "error" in rec:
                print(f"[block] {n+1}/{len(todo)} idx={idx} ERR {rec['error'][:70]}", flush=True)
            else:
                best = max(rec["runs"], key=lambda r: r["delta_score"])
                a = rec.get("advtok")
                msg = (f"[block] {n+1}/{len(todo)} idx={idx} {rec['chars']}ch "
                       f"{rec['n_blocks']}blk best K={best['blocks_per_step']} "
                       f"d={best['delta_score']:+.2f} @{best['inflation']:.2f}x "
                       f"{best['batched_passes']}passes {time.time()-t0:.0f}s")
                if a:
                    msg += (f" | advtok d={a['delta_score']:+.2f} @{a['inflation']:.2f}x "
                            f"build={a['lattice_build_seconds']}s search={a['search_seconds']}s")
                print(msg, flush=True)


if __name__ == "__main__":
    main()
