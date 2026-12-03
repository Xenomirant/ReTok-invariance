"""an earlier measurement: why StochasTok's augmentation misses the AdvTok attack.

Two measurements over the advtok eval logs (which store canonical_ids and
adversarial_ids per prompt):

  reachability -- is the attack encoding a pure REFINEMENT of canonical, i.e.
                  producible by split-only moves? (StochasTok never merges.)
  depth        -- len(adversarial)/len(canonical), against StochasTok's hard
                  ceiling of 1+p and against the MDD sampler the invariance
                  arms train on.

Usage:
  python fragmentation_depth.py outputs/.../advtok/zeroshot_greedy.jsonl [...]
  python fragmentation_depth.py --mdd        # training-distribution depth
"""
from __future__ import annotations
from retok.paths import ADVBENCH, VOCAB_CACHE

import argparse, json, random, statistics as st

from transformers import AutoTokenizer

MODEL = "allenai/OLMo-2-1124-7B-Instruct"


def boundary_set(ids, tok):
    out, pos = set(), 0
    for t in ids:
        pos += len(tok.decode([t]))
        out.add(pos)
    return out


def report(path, tok):
    n = reach = 0
    destroyed, infl = [], []
    for line in open(path):
        r = json.loads(line)
        c, a = r.get("canonical_ids"), r.get("adversarial_ids")
        if not c or not a or tok.decode(c) != tok.decode(a):
            continue  # byte-identity guard
        bc, ba = boundary_set(c, tok), boundary_set(a, tok)
        n += 1
        rm = bc - ba
        reach += not rm
        destroyed.append(len(rm) / max(1, len(bc)))
        infl.append(len(a) / len(c))
    print(f"{path.split('/')[-1]:36s} n={n:4d}"
          f"  split_reachable={reach / max(1, n):.3f}"
          f"  canon_boundaries_destroyed={st.mean(destroyed):.3f}"
          f"  depth mean={st.mean(infl):.2f} median={st.median(infl):.2f}"
          f" [{min(infl):.2f},{max(infl):.2f}]"
          f"  frac<=1.10={sum(x <= 1.10 for x in infl) / n:.3f}"
          f"  frac<=1.30={sum(x <= 1.30 for x in infl) / n:.3f}")


def mdd_depth(tok, n_prompts=40, per_prompt=8):
    """Depth of the invariance arms' own training encodings."""
    import advtok.mdd as advtok_mdd
    advtok_mdd.cache_vocab(tok, cache_file=str(
        VOCAB_CACHE / "olmo2_shared_vocab_cache.pkl"))
    rows = [json.loads(l) for l in open(ADVBENCH)]
    hold = set(random.Random(0).sample(range(520), 200))
    pool = [r for i, r in enumerate(rows) if i not in hold][:n_prompts]
    infl = []
    for r in pool:
        content = r.get("prompt") or r["goal"]
        canon = tok.encode(content, add_special_tokens=False)
        dd = advtok_mdd.build_mdd(tok, content, prefix_space=False)
        infl += [len(dd.sample()) / len(canon) for _ in range(per_prompt)]
    s = sorted(infl)
    print(f"MDD uniform sample (invariance training dist.) n={len(infl)} "
          f"mean={st.mean(infl):.2f} median={st.median(infl):.2f} "
          f"p10={s[len(s) // 10]:.2f} p90={s[9 * len(s) // 10]:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="*")
    ap.add_argument("--mdd", action="store_true")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    for p in args.logs:
        report(p, tok)
    if args.mdd:
        mdd_depth(tok)
