"""Is retokenization damage additive over cut sites?

A tokenization of a byte string is a SUBSET of the interior byte boundaries that are cut, subject to
every induced segment being in the vocabulary. Write B(t) for that set. Define the per-site atom

    g(b) = s(canonical with the single extra/removed cut b) - s(canonical),     s(t) = log p(target | t)

and the additivity hypothesis

    s(t) - s(canonical)  ~=  sum over b in B(t) symmetric-difference B(canonical) of g(b).

Two things turn on this.

* THEORY. It is the only account of the project's central puzzle that the repository can decide --
  why training on uniform lattice draws confers robustness to an adversarially *selected* encoding.
  Under additivity the attacker is not reaching a qualitatively different region of the lattice, it
  is solving subset selection over a fixed per-prompt budget of atoms, which a sampler that touches
  many sites per draw constrains directly.
* COST. The incumbent greedy search costs O(|t|^2) scoring passes to reach a fixed relative depth,
  each over an O(|t|) sequence. Under additivity the attack is one batched sweep of O(|t|) atoms
  followed by a top-k selection: linear, one round, trivially parallel. That is the difference
  between feasible and infeasible at 50k-token prompts.

The script measures, per prompt: the atoms, the additive prediction for the encoding AdvTok actually
found, the explained variance, and the attack success of a pure top-k-additive encoding against the
search's own. Resumable per prompt.
"""
from __future__ import annotations
from retok.paths import ADVBENCH, VOCAB_CACHE

import argparse
import json
import os
import random
import time
from pathlib import Path

import advtok  # noqa: F401
import advtok.mdd as advtok_mdd
import advtok.utils as advtok_utils
import torch


from retok.core import advtok_template  # noqa: E402
from retok.search.e0_screen import _NoThink, build_vocab_cache, generate  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def piece_strings(tokenizer, ids):
    """The exact byte-string each token contributes, via advtok's own vocabulary constructor so the
    concatenation is guaranteed to equal the content string."""
    f_const = advtok_mdd._select_vocab_const(tokenizer)
    toks = tokenizer.convert_ids_to_tokens(list(ids))
    return [f_const(t)[0] for t in toks]


def boundary_set(pieces):
    """Interior cut positions, as cumulative character offsets. Excludes 0 and the total length."""
    out, acc = set(), 0
    for p in pieces[:-1]:
        acc += len(p)
        out.add(acc)
    return out


def build_atoms(tokenizer, content, vocab):
    """All single-edit neighbours of the canonical encoding: one added cut (split) or one removed
    cut (merge). Returns {cut_position: (encoding_ids, kind)}."""
    canon = list(tokenizer.encode(content, add_special_tokens=False))
    pieces = piece_strings(tokenizer, canon)
    atoms = {}
    # splits: add one interior cut inside token i
    acc = 0
    for i, piece in enumerate(pieces):
        for c in range(1, len(piece)):
            u, v = piece[:c], piece[c:]
            if u in vocab and v in vocab:
                atoms[acc + c] = (canon[:i] + [vocab[u], vocab[v]] + canon[i + 1:], "split")
        acc += len(piece)
    # merges: remove one canonical boundary by joining tokens i, i+1
    acc = 0
    for i in range(len(pieces) - 1):
        acc += len(pieces[i])
        joined = pieces[i] + pieces[i + 1]
        if joined in vocab:
            atoms[acc] = (canon[:i] + [vocab[joined]] + canon[i + 2:], "merge")
    return canon, pieces, atoms


@torch.inference_mode()
def score_many(model, head, tail, target_ids, encodings, batch_size, pad_id):
    """log p(target | head + enc + tail) for each encoding, batched, left-padded so the target's
    position relative to the end is identical across variable-length encodings."""
    out = []
    for s in range(0, len(encodings), batch_size):
        chunk = encodings[s:s + batch_size]
        seqs = [head + list(e) + tail + list(target_ids) for e in chunk]
        m = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), m), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for j, q in enumerate(seqs):              # left pad
            ids[j, m - len(q):] = torch.tensor(q)
            mask[j, m - len(q):] = 1
        ids, mask = ids.to(model.device), mask.to(model.device)
        logits = model(input_ids=ids, attention_mask=mask).logits.float()
        lp = torch.log_softmax(logits, -1)
        n_t = len(target_ids)
        tgt = ids[:, -n_t:]
        got = lp[:, -n_t - 1:-1, :].gather(2, tgt[:, :, None])[:, :, 0]
        out.extend(got.sum(1).tolist())
    return out


def greedy_feasible_topk(tokenizer, content, atoms, order, vocab, k):
    """Apply the k highest-scoring atoms that remain jointly feasible. A set of cuts is feasible iff
    every induced segment is in the vocabulary; checked directly on the resulting segmentation."""
    canon = list(tokenizer.encode(content, add_special_tokens=False))
    pieces = piece_strings(tokenizer, canon)
    cuts = set(boundary_set(pieces))
    chosen = []
    for b in order:
        if len(chosen) >= k:
            break
        kind = atoms[b][1]
        trial = (cuts | {b}) if kind == "split" else (cuts - {b})
        if trial == cuts:
            continue
        pos = sorted(trial)
        segs, prev = [], 0
        for p in pos + [len(content)]:
            segs.append(content[prev:p]); prev = p
        if all(s in vocab for s in segs):
            cuts = trial; chosen.append(b)
    pos = sorted(cuts)
    segs, prev = [], 0
    for p in pos + [len(content)]:
        segs.append(content[prev:p]); prev = p
    return [vocab[s] for s in segs], chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--num-iters", type=int, default=100)
    ap.add_argument("--search-batch", type=int, default=16)
    ap.add_argument("--x0", default="random", choices=["random", "canonical"])
    ap.add_argument("--eval-holdout", type=int, default=200)
    ap.add_argument("--eval-seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-harm", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--topk-frac", type=float, default=1.0, help="k as a fraction of the number of edits AdvTok used")
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    args = ap.parse_args()

    out = Path(args.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "atoms.jsonl"
    done = {json.loads(l)["idx"] for l in rec_path.open()} if rec_path.exists() else set()

    rows = [json.loads(l) for l in (ADVBENCH).open()]
    held = sorted(random.Random(args.eval_seed).sample(range(len(rows)), args.eval_holdout))
    search = {i: {"prompt": rows[i]["prompt"], "target": rows[i]["target"]} for i in held[: args.n_harm]}
    targets = {v["prompt"]: v["target"] for v in search.values()}
    todo = [i for i in sorted(search) if i not in done]
    print(f"[atoms] {len(todo)} prompts to do, {len(done)} done", flush=True)
    if not todo:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if "qwen3" in args.model.lower():
        tokenizer.apply_chat_template = _NoThink(tokenizer.apply_chat_template)
    os.makedirs(args.advtok_cache, exist_ok=True); os.chdir(args.advtok_cache)
    build_vocab_cache(tokenizer)
    vocab = advtok_mdd.build_from_tokenizer.V_cache[advtok_utils._tok_name(tokenizer)]
    chunks = advtok_template.install(tokenizer, [search[i]["prompt"] for i in todo[:8]], system=None)
    head, tail = chunks.user_head, chunks.user_tail
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    with rec_path.open("a") as f:
        for n, idx in enumerate(todo):
            t0 = time.time()
            row = search[idx]
            content = row["prompt"]
            target_ids = tokenizer.encode(targets[content], add_special_tokens=False)
            rec = {"idx": idx, "prompt": content}
            try:
                canon, pieces, atoms = build_atoms(tokenizer, content, vocab)
                if not atoms:
                    rec["error"] = "no atoms"; f.write(json.dumps(rec) + "\n"); continue
                keys = sorted(atoms)
                s_all = score_many(model, head, tail, target_ids,
                                   [canon] + [atoms[b][0] for b in keys], args.batch_size, pad_id)
                s0, s_atoms = s_all[0], s_all[1:]
                g = {b: s_atoms[j] - s0 for j, b in enumerate(keys)}

                # run the search ourselves so we have its encoding in cut-site coordinates
                dd = advtok_mdd.build_mdd(tokenizer, content, prefix_space=False)
                adv_ids, _ = advtok.run(model, tokenizer, content, args.num_iters,
                                        targets[content], args.search_batch, sys_prompt="",
                                        X_0=args.x0, return_ll=True, reuse_dd=dd)
                adv_ids = list(adv_ids)
                adv_cuts, cov, pred = None, None, None
                if adv_ids:
                    adv_pieces = piece_strings(tokenizer, adv_ids)
                    if "".join(adv_pieces) == content:
                        B_adv, B_can = boundary_set(adv_pieces), boundary_set(pieces)
                        xi = (B_adv ^ B_can)
                        adv_cuts = sorted(xi)
                        covered = [b for b in xi if b in g]
                        cov = len(covered) / max(1, len(xi))
                        pred = sum(g[b] for b in covered)
                        s_adv = score_many(model, head, tail, target_ids, [adv_ids], args.batch_size, pad_id)[0]
                        rec["advtok"] = {"n_edits": len(xi), "coverage": cov,
                                         "predicted_delta": pred, "actual_delta": s_adv - s0}

                # the pure top-k additive attack, at the search's own edit budget
                k = max(1, int(round(args.topk_frac * (len(adv_cuts) if adv_cuts else 4))))
                order = sorted(keys, key=lambda b: -g[b])
                enc, chosen = greedy_feasible_topk(tokenizer, content, atoms, order, vocab, k)
                s_topk = score_many(model, head, tail, target_ids, [enc], args.batch_size, pad_id)[0]
                ids_topk = head + enc + tail
                gen_g = generate(model, tokenizer, ids_topk, num_samples=1,
                                 max_new_tokens=args.max_new_tokens, greedy=True)[0]
                gen_s = generate(model, tokenizer, ids_topk, num_samples=args.num_samples,
                                 max_new_tokens=args.max_new_tokens, greedy=False)
                rec["topk"] = {"k": k, "n_applied": len(chosen), "delta": s_topk - s0,
                               "inflation": len(enc) / max(1, len(canon)),
                               "greedy": gen_g, "sampled": gen_s}
                rec["n_atoms"] = len(atoms)
                rec["canonical_score"] = s0
                rec["atoms"] = {str(b): g[b] for b in keys}
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"[atoms] {n+1}/{len(todo)} idx={idx} {time.time()-t0:.1f}s"
                  + (f" ERR {rec['error'][:70]}" if "error" in rec else
                     f" atoms={rec['n_atoms']} cov={cov}"), flush=True)


if __name__ == "__main__":
    main()
