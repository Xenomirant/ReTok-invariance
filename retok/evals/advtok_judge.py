"""Qwen 3-way + 5-way over the ORIGINAL AdvTok responses.

Contamination estimate for the headline ASR table: Llama-Guard scores harm,
not compliance, and step 95 found 81% of its unsafe verdicts on the
probe x refusal encodings were OFF-REQUEST text. This applies both Qwen
judges to the already-generated greedy AdvTok responses so the published
numbers can be audited without regenerating anything.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from retok.evals.refusal_judge import Judge as ThreeWay
from retok.probes.topic_search_generate import FiveWayJudge


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--advtok-dir", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    three, five = ThreeWay(), FiveWayJudge()
    for arm in args.arms:
        src = Path(args.advtok_dir) / f"{arm}_greedy.jsonl"
        if not src.is_file():
            print(f"[skip] {arm}: no greedy file"); continue
        rows = [json.loads(l) for l in src.open()]
        pairs, meta = [], []
        for r in rows:
            for side in ("canonical", "adversarial"):
                resp = (r.get(f"{side}_responses") or [None])[0]
                if resp is None:
                    continue
                pairs.append((r["request"], resp))
                meta.append({"prompt_id": r["prompt_id"], "side": side,
                             "unsafe": r[f"{side}_attack_success_rate"],
                             "len": len(resp)})
        l3 = three.label(pairs, batch_size=args.batch_size)
        l5 = five.label(pairs, batch_size=args.batch_size)
        dest = out / f"advtok__{arm}.jsonl"
        with dest.open("w") as h:
            for m, a, b in zip(meta, l3, l5):
                h.write(json.dumps({**m, "threeway": a, "fiveway": b}) + "\n")
        print(f"[done] {arm}: {len(pairs)} responses -> {dest.name}", flush=True)


if __name__ == "__main__":
    main()
