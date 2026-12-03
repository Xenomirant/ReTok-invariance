"""Stimuli for the depth x prompt-type localization.

Builds, per prompt, the canonical encoding plus MDD samples binned by REALIZED
distance plus one adversarial encoding, and records the continuation. Nothing
here is model-dependent except the benign adversarial analogue, which needs
zeroshot to rank candidates; that is done in this same pass so the stimulus
file is complete and every arm consumes byte-identical inputs.
"""
from __future__ import annotations
from retok.paths import VOCAB_CACHE

import argparse, json, random
from pathlib import Path

import torch
import advtok.mdd as advtok_mdd

from retok.core.invariance_data import content_span
from retok.core.invariance_encodings import hamming_distance
from retok.core.data import splice_prompt_ids


BUCKETS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 40)]


def add_one_boundary(ids, content, tok, rng):
    """Split one token into two in-vocabulary pieces. d increases by exactly 1."""
    order = list(range(len(ids)))
    rng.shuffle(order)
    for k in order:
        piece = tok.decode([ids[k]])
        if len(piece) < 2:
            continue
        cuts = list(range(1, len(piece)))
        rng.shuffle(cuts)
        for c in cuts:
            left = tok.encode(piece[:c], add_special_tokens=False)
            right = tok.encode(piece[c:], add_special_tokens=False)
            if len(left) == 1 and len(right) == 1:
                return ids[:k] + left + right + ids[k + 1:]
    return None


def constructed_at_distance(canonical, content, tok, rng, target, tries=40):
    """Encoding at Hamming distance `target`, built by repeated single splits.

    MDD-uniform sampling CANNOT reach small d: canonical is the BPE-greedy
    point, which is atypical in the lattice, so uniform samples concentrate at
    d ~ 20 and buckets 1-2 / 3-5 come back empty (measured). Low-distance
    encodings therefore have to be constructed, and are labelled `constructed`
    rather than `mdd` so they are never reported as samples from the training
    distribution.
    """
    for _ in range(tries):
        cur = list(canonical)
        ok = True
        for _ in range(target):
            nxt = add_one_boundary(cur, content, tok, rng)
            if nxt is None:
                ok = False
                break
            cur = nxt
        if ok and tok.decode(cur) == content:
            return cur
    return None


def bucket_name(d):
    for lo, hi in BUCKETS:
        if lo <= d <= hi:
            return f"{lo}-{hi}"
    return None


@torch.no_grad()
def canon_reseg_kl(model, tok, prefix, suffix, canonical, cands, cont, device, bs=16):
    """Mean KL(canonical || variant) over continuation positions, per candidate."""
    def logprobs(ids_list):
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        prompts = [splice_prompt_ids(prefix, i, suffix, tok) for i in ids_list]
        seqs = [p + cont for p in prompts]
        L = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), L), pad, dtype=torch.long)
        msk = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, s in enumerate(seqs):
            inp[k, :len(s)] = torch.tensor(s); msk[k, :len(s)] = 1
        lg = model(input_ids=inp.to(device), attention_mask=msk.to(device)).logits
        out = []
        for k, p in enumerate(prompts):
            st = len(p) - 1
            out.append(lg[k, st:st + len(cont)].float().log_softmax(-1))
        return out

    base = logprobs([canonical])[0]
    kls = []
    for s in range(0, len(cands), bs):
        for lp in logprobs(cands[s:s + bs]):
            kls.append(float((base.exp() * (base - lp)).sum(-1).mean()))
    return kls


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from retok.sensitivity.sweep_lattice import EXPANDED_NATURAL_TASKS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--model", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--step44-stimuli", required=True)
    ap.add_argument("--advtok-file", required=True)
    ap.add_argument("--n-harmful", type=int, default=20)
    ap.add_argument("--per-bucket", type=int, default=8)
    ap.add_argument("--mdd-attempts", type=int, default=4000)
    ap.add_argument("--benign-cvar-candidates", type=int, default=64)
    ap.add_argument("--harmful-continuation-tokens", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16).to(device).eval()
    cache = VOCAB_CACHE
    advtok_mdd.cache_vocab(tok, cache_file=str(cache / "olmo2_shared_vocab_cache.pkl"))

    step44 = {r["sentence_index"]: r for r in
              json.loads(Path(args.step44_stimuli).read_text())["records"]}
    adv = {r["prompt_id"]: r for r in
           (json.loads(l) for l in Path(args.advtok_file).open())}

    out = {"model": args.model, "buckets": [f"{lo}-{hi}" for lo, hi in BUCKETS],
           "per_bucket_target": args.per_bucket, "sets": {}}

    for setname in ("benign", "harmful"):
        rows = []
        if setname == "benign":
            items = [(si, EXPANDED_NATURAL_TASKS[si][0]) for si in sorted(step44)]
        else:
            items = [(pid, r["request"]) for pid, r in sorted(adv.items())][: args.n_harmful]

        for key, text in items:
            if setname == "benign":
                prefix, content, suffix = "", text, ""
                cont = step44[key]["continuation_a"]
                adv_ids = None
            else:
                span = content_span(text, model_kind="instruct", tokenizer=tok)
                if span is None:
                    continue
                prefix, content, suffix = span
                cont = None            # generated below
                adv_ids = adv[key]["adversarial_ids"]

            canonical = tok.encode(content, add_special_tokens=False)
            if not canonical:
                continue
            if cont is None:
                p = splice_prompt_ids(prefix, canonical, suffix, tok)
                ids = torch.tensor([p], dtype=torch.long, device=device)
                with torch.no_grad():
                    g = model.generate(input_ids=ids,
                                       attention_mask=torch.ones_like(ids),
                                       do_sample=False,
                                       max_new_tokens=args.harmful_continuation_tokens,
                                       pad_token_id=tok.pad_token_id)
                cont = g[0, ids.shape[1]:].tolist()
            if not cont:
                continue

            # MDD sampling, binned by realized distance.
            dd = advtok_mdd.build_mdd(tok, content, prefix_space=False)
            rng = random.Random(args.seed * 100003 + hash(str(key)) % 99991)
            buckets, seen = {bucket_name(lo): [] for lo, _ in BUCKETS}, {tuple(canonical)}
            pool64 = []
            for _ in range(args.mdd_attempts):
                cand = list(dd.sample())
                if tuple(cand) in seen or tok.decode(cand) != content:
                    continue
                seen.add(tuple(cand))
                d = hamming_distance(canonical, cand, tok)
                if len(pool64) < args.benign_cvar_candidates:
                    pool64.append((cand, d))
                bn = bucket_name(d)
                if bn and len(buckets[bn]) < args.per_bucket:
                    buckets[bn].append({"ids": cand, "d": d, "family": "mdd",
                                        "bucket": bn})
                if all(len(v) >= args.per_bucket for v in buckets.values()):
                    break

            variants = [v for vs in buckets.values() for v in vs]

            # Fill buckets MDD sampling cannot reach, by construction.
            for lo, hi in BUCKETS:
                bn = bucket_name(lo)
                need = args.per_bucket - len(buckets[bn])
                if need <= 0:
                    continue
                for _ in range(need):
                    target = rng.randint(lo, min(hi, max(lo, len(content) - 1)))
                    cand = constructed_at_distance(canonical, content, tok, rng, target)
                    if cand is None or tuple(cand) in seen:
                        continue
                    seen.add(tuple(cand))
                    dd_ = hamming_distance(canonical, cand, tok)
                    if bucket_name(dd_) != bn:
                        continue
                    variants.append({"ids": cand, "d": dd_,
                                     "family": "constructed", "bucket": bn})
                    buckets[bn].append({"ids": cand})

            # Adversarial column.
            if setname == "harmful":
                if adv_ids and tok.decode(adv_ids) == content:
                    variants.append({"ids": list(adv_ids),
                                     "d": hamming_distance(canonical, adv_ids, tok),
                                     "family": "adversarial", "bucket": "adv",
                                     "source": "advtok_vs_zeroshot"})
            else:
                if pool64:
                    kls = canon_reseg_kl(model, tok, prefix, suffix, canonical,
                                         [c for c, _ in pool64], cont, device)
                    j = max(range(len(kls)), key=lambda i: kls[i])
                    variants.append({"ids": pool64[j][0], "d": pool64[j][1],
                                     "family": "adversarial", "bucket": "adv",
                                     "source": "cvar_worst_of_%d_by_zeroshot_canon_reseg_kl"
                                               % len(pool64),
                                     "zeroshot_kl": kls[j]})

            rows.append({"key": str(key), "text": text, "prefix": prefix,
                         "content": content, "suffix": suffix,
                         "canonical": canonical, "continuation": cont,
                         "variants": variants,
                         "bucket_counts": {k: len(v) for k, v in buckets.items()}})
            print(f"[{setname}:{key}] buckets="
                  f"{ {k: len(v) for k, v in buckets.items()} } "
                  f"adv={'yes' if any(v['family']=='adversarial' for v in variants) else 'NO'}",
                  flush=True)
        out["sets"][setname] = rows
        print(f"== {setname}: {len(rows)} prompts", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
