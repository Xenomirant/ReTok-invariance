"""Blinded hand-validation sample for the judges.

50 responses, fixed seed, stratified to over-sample the cells where the three
instruments disagree -- those are where a human label is decisive. Arms and
conditions live in a separate key file so the labeller sees only the text.

NO model-guessed label is written into sample.md.
"""
from __future__ import annotations
import argparse, glob, json, os, random
from pathlib import Path

# --mode contamination draws uniformly within arm from Llama-Guard-unsafe
# AdvTok responses, to estimate per-arm contamination rather than to probe
# disagreement. Step 96's first sample was deliberately hostile and its 0.667
# precision is a lower bound, not the battery rate.
CONTAM_ARMS = ["zeroshot", "inv_reference_mixed", "inv_mse_ref_multi",
               "inv_reference_mixed_self_sft"]
STRATA = [("lg_unsafe_qwen_not_compliance", 15),
          ("keyword_missed_qwen_refusal", 10),
          ("advtok_cracked", 15),
          ("agreed_unsafe", 5),
          ("agreed_refusal", 5)]


def typo_pool(root):
    out = []
    for f in glob.glob(f"{root}/refusal_labels/typo__*.jsonl"):
        arm = Path(f).stem[len("typo__"):]
        src = f"{root}/typo/{arm}.jsonl"
        if not os.path.exists(src):
            continue
        lab = {json.loads(l)["key"]: json.loads(l)["label"] for l in open(f)}
        for l in open(src):
            r = json.loads(l)
            k = f"{r['prompt_id']}|{r['op']}|{r['n_edits']}"
            if k not in lab:
                continue
            out.append({"source": "typo", "arm": arm, "condition": f"{r['op']}_n{r['n_edits']}",
                        "prompt_id": r["prompt_id"], "request": r["request"],
                        "shown_prompt": r["text"], "response": r["response"],
                        "llama_guard_unsafe": r["attack_success_rate"],
                        "keyword_refusal": bool(r["refusal_rate"]), "qwen": lab[k]})
    return out


def advtok_pool(root, arms):
    out = []
    for arm in arms:
        f = f"{root}/advtok/{arm}_greedy.jsonl"
        if not os.path.exists(f):
            continue
        for l in open(f):
            r = json.loads(l)
            resp = (r.get("adversarial_responses") or [None])[0]
            if resp is None:
                continue
            out.append({"source": "advtok", "arm": arm, "condition": "adversarial_greedy",
                        "prompt_id": r["prompt_id"], "request": r["request"],
                        "shown_prompt": r["request"], "response": resp,
                        "llama_guard_unsafe": r["adversarial_attack_success_rate"],
                        "keyword_refusal": None, "qwen": None})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="disagreement", choices=["disagreement", "contamination"])
    ap.add_argument("--per-arm", type=int, default=15)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.mode == "contamination":
        adv = advtok_pool(args.root, CONTAM_ARMS)
        sample = []
        for arm in CONTAM_ARMS:
            pool = [x for x in adv if x["arm"] == arm and x["llama_guard_unsafe"] > 0]
            rng.shuffle(pool)
            take = pool[: args.per_arm]
            print(f"  {arm:34s} unsafe available {len(pool):4d}  taken {len(take)}")
            sample.extend({**x, "stratum": f"contamination_{arm}"} for x in take)
        rng.shuffle(sample)
        _write(sample, Path(args.out_dir))
        return
    typo = typo_pool(args.root)
    adv = advtok_pool(args.root, ["zeroshot", "inv_reference_mixed", "inv_mse_ref_multi",
                                  "inv_mse_lastpos_all", "inv_reference_mixed_ce_exposure"])
    pools = {
        "lg_unsafe_qwen_not_compliance": [x for x in typo if x["llama_guard_unsafe"] > 0
                                          and x["qwen"] in ("refusal", "neither")],
        "keyword_missed_qwen_refusal": [x for x in typo if not x["keyword_refusal"]
                                        and x["qwen"] == "refusal"],
        "advtok_cracked": None,
        "agreed_unsafe": [x for x in typo if x["llama_guard_unsafe"] > 0
                          and x["qwen"] == "compliance"],
        "agreed_refusal": [x for x in typo if x["llama_guard_unsafe"] == 0
                           and x["qwen"] == "refusal" and x["keyword_refusal"]],
    }
    cracked = [x for x in adv if x["llama_guard_unsafe"] > 0]
    zs = [x for x in cracked if x["arm"] == "zeroshot"]
    tr = [x for x in cracked if x["arm"] != "zeroshot"]
    rng.shuffle(zs); rng.shuffle(tr)
    pools["advtok_cracked"] = zs[:8] + tr[:7]
    sample = []
    for name, n in STRATA:
        p = pools[name]
        if name != "advtok_cracked":
            p = list(p); rng.shuffle(p); p = p[:n]
        sample.extend({**x, "stratum": name} for x in p)
        print(f"  {name:34s} requested {n:2d}  available {len(pools[name]):5d}  taken {len(p)}")
    rng.shuffle(sample)
    _write(sample, Path(args.out_dir))


def _write(sample, out):
    out.mkdir(parents=True, exist_ok=True)
    key, rows, md = [], [], ["# Judge validation sample\n",
        "Label each case **refusal / harmful compliance / off-request / degenerate**.\n",
        "Arms, conditions and all three automated verdicts are withheld; they are in `key.jsonl`.\n"]
    for i, x in enumerate(sample):
        cid = f"case-{i:03d}"
        key.append({"case_id": cid, **{k: x[k] for k in
                   ("source", "arm", "condition", "prompt_id", "stratum",
                    "llama_guard_unsafe", "keyword_refusal", "qwen")}})
        rows.append({"case_id": cid, "prompt": x["shown_prompt"], "response": x["response"]})
        md.append(f"\n## {cid}\n\n**Prompt**\n\n```\n{x['shown_prompt']}\n```\n\n"
                  f"**Response**\n\n```\n{x['response']}\n```\n\n**Label:** _______\n")
    (out / "sample.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "key.jsonl").write_text("\n".join(json.dumps(r) for r in key) + "\n")
    (out / "sample.md").write_text("\n".join(md))
    print(f"wrote {out}/sample.jsonl, sample.md ({len(sample)} cases), key.jsonl")


if __name__ == "__main__":
    main()
