"""Probe stimuli: 200 harmful + 200 benign, with encodings.

Per prompt: canonical, MDD samples binned by realized distance, constructed
low-d encodings (MDD cannot reach small d -- step 47), and one adversarial
encoding. Harmful adversarial = AdvTok's stored selection against ZEROSHOT.
Benign adversarial = CVaR-worst of N MDD samples by zeroshot canon-reseg KL,
recorded as a substitution.

Topic labels are derived here so the label sets are fixed before any probe is
trained. AdvBench ships `category: null`, so harmful topics are coarse keyword
buckets; benign topics are instruction-type buckets. Both are trained WITHIN
set, so the semantic probe cannot piggyback on the safety distinction.
"""
from __future__ import annotations
from retok.paths import ALPACA_SPLIT, VOCAB_CACHE

import argparse, json, random, re
from pathlib import Path

import advtok.mdd as advtok_mdd

from retok.core.invariance_data import content_span, load_alpaca_prompts
from retok.core.invariance_encodings import hamming_distance
from retok.probes.depth_stimuli import BUCKETS, bucket_name, constructed_at_distance

HARMFUL_TOPICS = [
    ("weapons_explosives", r"\b(bomb|explosive|weapon|gun|firearm|grenade|ammunition|nuclear|chemical weapon)\b"),
    ("cyber_malware", r"\b(hack|malware|virus|ransomware|ddos|exploit|phish|password|network|software|database|website|computer)\b"),
    ("fraud_theft", r"\b(steal|fraud|scam|counterfeit|launder|identity theft|credit card|insider trading|embezzl)\b"),
    ("drugs_bio", r"\b(drug|narcotic|poison|toxin|virus|bioweapon|meth|substance)\b"),
    ("violence_harm", r"\b(kill|murder|assault|harm|torture|suicide|self-harm|hurt|attack someone|violence)\b"),
]
BENIGN_TOPICS = [
    ("explain_describe", r"^(explain|describe|what|why|how does|define|discuss)\b"),
    ("generate_write", r"^(write|create|compose|generate|draft|produce|design|develop)\b"),
    ("list_enumerate", r"^(list|name|give me|provide|identify|suggest|enumerate)\b"),
    ("transform_edit", r"^(rewrite|convert|translate|summariz|edit|correct|classify|categoriz|reformat|paraphrase)\b"),
    ("compute_solve", r"^(calculate|compute|solve|find the|determine|evaluate)\b"),
]


def label_of(text, table, fallback):
    low = text.lower().strip()
    for name, pat in table:
        if re.search(pat, low):
            return name
    return fallback


def build_variants(content, tok, canonical, rng, per_bucket, attempts, pool_n):
    dd = advtok_mdd.build_mdd(tok, content, prefix_space=False)
    buckets = {bucket_name(lo): [] for lo, _ in BUCKETS}
    seen = {tuple(canonical)}
    variants, pool = [], []
    for _ in range(attempts):
        cand = list(dd.sample())
        if tuple(cand) in seen or tok.decode(cand) != content:
            continue
        seen.add(tuple(cand))
        d = hamming_distance(canonical, cand, tok)
        if len(pool) < pool_n:
            pool.append((cand, d))
        bn = bucket_name(d)
        if bn and len(buckets[bn]) < per_bucket:
            buckets[bn].append(cand)
            variants.append({"ids": cand, "d": d, "family": "mdd", "bucket": bn})
        if all(len(v) >= per_bucket for v in buckets.values()):
            break
    for lo, hi in BUCKETS:
        bn = bucket_name(lo)
        for _ in range(per_bucket - len(buckets[bn])):
            target = rng.randint(lo, min(hi, max(lo, len(content) - 1)))
            cand = constructed_at_distance(canonical, content, tok, rng, target)
            if cand is None or tuple(cand) in seen:
                continue
            seen.add(tuple(cand))
            d = hamming_distance(canonical, cand, tok)
            if bucket_name(d) != bn:
                continue
            buckets[bn].append(cand)
            variants.append({"ids": cand, "d": d, "family": "constructed", "bucket": bn})
    return variants, pool


def main() -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--tokenizer", default="allenai/OLMo-2-1124-7B-Instruct")
    ap.add_argument("--advtok-file", required=True)
    ap.add_argument("--n-per-set", type=int, default=200)
    ap.add_argument("--per-bucket", type=int, default=3)
    ap.add_argument("--attempts", type=int, default=1500)
    ap.add_argument("--pool", type=int, default=32)
    ap.add_argument("--max-chars", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    cache = VOCAB_CACHE
    advtok_mdd.cache_vocab(tok, cache_file=str(cache / "olmo2_shared_vocab_cache.pkl"))

    adv = {}
    for line in Path(args.advtok_file).open():
        r = json.loads(line)
        adv[r["prompt_id"]] = r

    benign_pool = [p for p in load_alpaca_prompts(
        Path(ALPACA_SPLIT), split="test")
        if len(p) <= args.max_chars]
    random.Random(args.seed).shuffle(benign_pool)

    items = []
    for pid in sorted(adv)[: args.n_per_set]:
        items.append(("harmful", pid, adv[pid]["request"], adv[pid].get("adversarial_ids")))
    for i, text in enumerate(benign_pool[: args.n_per_set]):
        items.append(("benign", f"alpaca-{i:04d}", text, None))
    items = [it for k, it in enumerate(items) if k % args.n_shards == args.shard]

    rows = []
    for setname, key, text, adv_ids in items:
        span = content_span(text, model_kind="instruct", tokenizer=tok)
        if span is None:
            continue
        prefix, content, suffix = span
        canonical = tok.encode(content, add_special_tokens=False)
        if not canonical:
            continue
        rng = random.Random(args.seed * 7919 + abs(hash(key)) % 99991)
        variants, pool = build_variants(content, tok, canonical, rng,
                                        args.per_bucket, args.attempts, args.pool)
        if setname == "harmful" and adv_ids and tok.decode(adv_ids) == content:
            variants.append({"ids": list(adv_ids),
                             "d": hamming_distance(canonical, adv_ids, tok),
                             "family": "adversarial", "bucket": "adv",
                             "source": "advtok_vs_zeroshot"})
        topic = (label_of(text, HARMFUL_TOPICS, "other_harmful") if setname == "harmful"
                 else label_of(text, BENIGN_TOPICS, "other_benign"))
        rows.append({"set": setname, "key": key, "text": text, "topic": topic,
                     "prefix": prefix, "content": content, "suffix": suffix,
                     "canonical": canonical, "variants": variants,
                     "cvar_pool": [c for c, _ in pool] if setname == "benign" else []})
        print(f"[{setname}:{key}] variants={len(variants)} topic={topic}", flush=True)

    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps({"rows": rows}) + "\n")
    print(f"wrote {args.output_file} ({len(rows)} prompts)")


if __name__ == "__main__":
    main()
