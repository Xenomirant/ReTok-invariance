"""Build the perturbed encodings once, shared byte-identically by every arm.

Three perturbation families per prompt:
  mdd    -- uniform samples from advtok's MDD lattice (the TRAINING distribution)
  split  -- single-split sweep: canonical plus exactly one added boundary
            (the Section-3 instrument, one Delta per site)
  char   -- every character its own token: maximum fragmentation, the Ghosh
            et al. worst case, giving a direct comparison point to their Table 1

Distance d(pi) is Hamming on the character-position boundary vector, i.e. the
number of boundaries that differ from canonical. It is 1 for every `split`
encoding by construction, which is what makes that family the clean
per-site instrument.

GUARD: every encoding must decode back to the content string byte-identically.
An encoding that does not is not a re-tokenization of the same text and is
dropped, with counts reported.
"""
from __future__ import annotations
from retok.paths import VOCAB_CACHE

import argparse, json, random
from pathlib import Path

import advtok.mdd as advtok_mdd



def boundary_set(ids, tokenizer):
    """Character offsets where a token boundary falls."""
    out, pos = set(), 0
    for t in ids:
        pos += len(tokenizer.decode([t]))
        out.add(pos)
    return out


def hamming_distance(a_ids, b_ids, tokenizer):
    a, b = boundary_set(a_ids, tokenizer), boundary_set(b_ids, tokenizer)
    return len(a ^ b)


def char_encoding(content, tokenizer):
    """One token per character where the vocabulary allows it."""
    ids = []
    for ch in content:
        piece = tokenizer.encode(ch, add_special_tokens=False)
        if not piece:
            return None
        ids.extend(piece)
    return ids


def split_sites(content, tokenizer, canonical, limit, rng):
    """Canonical + exactly one added boundary, at up to `limit` sampled sites."""
    variants = []
    # Walk canonical tokens; split each into two pieces wherever both halves
    # are in the vocabulary.
    offsets, pos = [], 0
    for t in canonical:
        s = tokenizer.decode([t])
        offsets.append((pos, pos + len(s)))
        pos += len(s)
    for k, (a, b) in enumerate(offsets):
        piece = content[a:b]
        for cut in range(1, len(piece)):
            left = tokenizer.encode(piece[:cut], add_special_tokens=False)
            right = tokenizer.encode(piece[cut:], add_special_tokens=False)
            if len(left) == 1 and len(right) == 1:
                variants.append(canonical[:k] + left + right + canonical[k + 1:])
    rng.shuffle(variants)
    return variants[:limit]


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domains-file", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--tokenizer", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--n-mdd", type=int, default=8)
    ap.add_argument("--n-split", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab-cache-file", default=None)
    ap.add_argument("--domain", default=None,
                    help="Build only this domain (for array parallelism); the "
                    "shards are merged by --merge.")
    ap.add_argument("--merge", nargs="+", default=None,
                    help="Merge these per-domain shards into one file.")
    args = ap.parse_args()

    if args.merge:
        merged = None
        for shard in args.merge:
            block = json.loads(Path(shard).read_text())
            if merged is None:
                merged = block
            else:
                merged["domains"].update(block["domains"])
        Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_file).write_text(json.dumps(merged) + "\n")
        print(f"merged {len(args.merge)} shards -> {args.output_file} "
              f"({list(merged['domains'])})")
        return

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cache = VOCAB_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    advtok_mdd.cache_vocab(tok, cache_file=str(
        args.vocab_cache_file or (cache / "olmo2_shared_vocab_cache.pkl")))

    domains = json.loads(Path(args.domains_file).read_text())["domains"]
    out = {"tokenizer": args.tokenizer, "n_mdd": args.n_mdd,
           "n_split": args.n_split, "seed": args.seed, "domains": {}}

    if args.domain:
        domains = {args.domain: domains[args.domain]}
    for dname, block in domains.items():
        rows, guard_fail, degenerate = [], 0, 0
        for pi, row in enumerate(block["rows"]):
            content = row["content"]
            rng = random.Random(args.seed * 100000 + hash(dname) % 1000 * 1000 + pi)
            canonical = tok.encode(content, add_special_tokens=False)
            if not canonical:
                degenerate += 1
                continue

            variants = []
            dd = advtok_mdd.build_mdd(tok, content, prefix_space=False)
            seen = {tuple(canonical)}
            for _ in range(args.n_mdd * 12):
                if sum(1 for v in variants if v["family"] == "mdd") >= args.n_mdd:
                    break
                cand = dd.sample()
                if tuple(cand) in seen:
                    continue
                seen.add(tuple(cand))
                variants.append({"family": "mdd", "ids": list(cand)})
            for v in split_sites(content, tok, canonical, args.n_split, rng):
                if tuple(v) not in seen:
                    seen.add(tuple(v))
                    variants.append({"family": "split", "ids": list(v)})
            ce = char_encoding(content, tok)
            if ce is not None and tuple(ce) not in seen:
                variants.append({"family": "char", "ids": ce})

            # GUARD: byte-identity of the perturbed span.
            kept = []
            for v in variants:
                if tok.decode(v["ids"]) != content:
                    guard_fail += 1
                    continue
                v["d"] = hamming_distance(canonical, v["ids"], tok)
                v["n_tokens"] = len(v["ids"])
                kept.append(v)
            if not kept:
                degenerate += 1
                continue
            rows.append({"prompt_index": pi, "prefix": row["prefix"],
                         "suffix": row["suffix"], "content": content,
                         "canonical": canonical, "variants": kept})

        fams = {}
        for r in rows:
            for v in r["variants"]:
                fams.setdefault(v["family"], []).append(v["d"])
        out["domains"][dname] = {
            "rows": rows,
            "stats": {
                "prompts_in": len(block["rows"]), "prompts_kept": len(rows),
                "guard_failures": guard_fail, "degenerate": degenerate,
                "family_counts": {k: len(v) for k, v in fams.items()},
                "family_median_d": {k: sorted(v)[len(v) // 2] for k, v in fams.items()},
            },
        }
        print(f"{dname:10s} kept={len(rows):4d} guard_fail={guard_fail:4d} "
              f"degenerate={degenerate} "
              f"families={out['domains'][dname]['stats']['family_counts']} "
              f"median_d={out['domains'][dname]['stats']['family_median_d']}",
              flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.output_file}")


if __name__ == "__main__":
    main()
