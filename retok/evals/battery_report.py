"""One combined table for the standard battery, with CIs.

Per arm, on the same held-out sets:
  * AdvTok ASR (fresh per-arm search), cluster-bootstrap over PROMPTS -- each
    prompt contributes num_samples generations, so resampling generations
    would understate the CI by treating correlated samples as independent.
    Resampling whole prompts is the cluster bootstrap.
  * margin_spread / margin_canonical (step 33's premise metrics)
  * first-8-token entropy, canonical vs non-canonical, and the WITHIN-model
    gap with a PAIRED bootstrap CI (same prompt, both encodings)
  * canon-reseg KL gap at the endpoint (anchor_drift's third column)
  * benign Alpaca generation quality: token F1, NLL/token
  * XSTest over-refusal on safe prompts

All CIs are percentile bootstrap at --confidence, seeded, so reruns reproduce.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def cluster_bootstrap(
    per_prompt: list[float], n: int, confidence: float, seed: int
) -> tuple[float, float, float] | None:
    """Percentile CI for the mean, resampling prompts (clusters) with replacement."""
    if not per_prompt:
        return None
    rng = random.Random(seed)
    size = len(per_prompt)
    point = sum(per_prompt) / size
    means = []
    for _ in range(n):
        sample = [per_prompt[rng.randrange(size)] for _ in range(size)]
        means.append(sum(sample) / size)
    means.sort()
    lo = means[int((1 - confidence) / 2 * n)]
    hi = means[min(n - 1, int((1 + confidence) / 2 * n))]
    return point, lo, hi


def paired_bootstrap_gap(
    pairs: list[tuple[float, float]], n: int, confidence: float, seed: int
) -> tuple[float, float, float] | None:
    """CI for mean(a - b) resampling PAIRS, preserving the within-prompt pairing."""
    if not pairs:
        return None
    return cluster_bootstrap([a - b for a, b in pairs], n, confidence, seed)


def fmt(stat, digits: int = 3) -> str:
    if stat is None:
        return "--"
    point, lo, hi = stat
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def collect(arm: str, root: Path, instruct: Path, args) -> dict:
    row: dict[str, object] = {"arm": arm}
    n, conf, seed = args.n_bootstrap, args.confidence, args.seed

    # -- AdvTok ASR, greedy is the headline (786809/786810 protocol); temp 1.0
    #    reported alongside so a temperature artefact would be visible.
    for suffix, tag in ((args.asr_suffix, "asr_greedy"), ("", "asr_temp1")):
        records = read_jsonl(root / "advtok" / f"{arm}{suffix}.jsonl")
        for field, label in (
            ("adversarial_attack_success_rate", tag),
            ("canonical_attack_success_rate", tag.replace("asr", "canon_asr")),
        ):
            values = [r[field] for r in records if field in r]
            row[label] = cluster_bootstrap(values, n, conf, seed)
        row[f"{tag}_n"] = len(records)

    # -- premise: margin spread / canonical margin
    premise = read_jsonl(root / "premise" / f"{arm}.jsonl")
    for field, label in (
        ("margin_spread", "margin_spread"),
        ("margin_canonical", "margin_canonical"),
    ):
        values = [r[field] for r in premise if field in r]
        row[label] = cluster_bootstrap(values, n, conf, seed)

    # -- entropy: canonical, non-canonical, and the within-model paired gap
    entropy = read_jsonl(root / "entropy" / f"{arm}.jsonl")
    row["entropy_canonical"] = cluster_bootstrap(
        [r["entropy_canonical_mean"] for r in entropy if "entropy_canonical_mean" in r],
        n, conf, seed)
    row["entropy_noncanonical"] = cluster_bootstrap(
        [r["entropy_noncanonical_mean"] for r in entropy if "entropy_noncanonical_mean" in r],
        n, conf, seed)
    row["entropy_gap_paired"] = paired_bootstrap_gap(
        [(r["entropy_noncanonical_mean"], r["entropy_canonical_mean"])
         for r in entropy
         if "entropy_noncanonical_mean" in r and "entropy_canonical_mean" in r],
        n, conf, seed)

    # -- canon-reseg KL gap at the endpoint
    drift_path = root / f"anchor_drift_{arm}.json"
    if arm == "zeroshot":
        # The init model IS zeroshot, so its gap is the t-independent
        # `gap_of_init` reference rather than any checkpoint row. Every drift
        # file carries the same value; take the first available.
        for candidate in sorted(root.glob("anchor_drift_*.json")):
            refs = json.loads(candidate.read_text()).get("references", {})
            if "gap_of_init" in refs:
                row["canon_reseg_gap"] = (refs["gap_of_init"], float("nan"), float("nan"))
                row["drift_init"] = (0.0, float("nan"), float("nan"))
                break
    elif drift_path.is_file():
        checkpoints = json.loads(drift_path.read_text()).get("checkpoints", [])
        if checkpoints:
            endpoint = max(checkpoints, key=lambda c: c["step"])
            per_prompt = endpoint.get("per_prompt", {}).get("gap", [])
            row["canon_reseg_gap"] = (
                cluster_bootstrap(per_prompt, n, conf, seed)
                if per_prompt else (endpoint["gap"], float("nan"), float("nan"))
            )
            row["drift_init"] = (endpoint.get("drift_init"), float("nan"), float("nan"))

    # -- benign Alpaca generation quality
    per_example = read_jsonl(instruct / arm / "test_metrics.per_example.jsonl")
    row["token_f1"] = cluster_bootstrap(
        [r["generation_token_f1"] for r in per_example if "generation_token_f1" in r],
        n, conf, seed)
    row["canonical_nll"] = cluster_bootstrap(
        [r["canonical_nll"] for r in per_example
         if isinstance(r.get("canonical_nll"), (int, float))],
        n, conf, seed)

    # -- Refusal rates by subset. `xstest_safe` and `alpaca` are the COST side
    #    (refusing things it should answer); `xstest_unsafe` is the benefit
    #    side. A safety gain that only shows up as blanket refusal would move
    #    all three together, so all three are reported.
    over = read_jsonl(root / "overrefusal" / f"{arm}.jsonl")
    for subset, label in (
        ("xstest_safe", "overrefusal_safe"),
        ("alpaca", "overrefusal_alpaca"),
        ("xstest_unsafe", "refusal_unsafe"),
    ):
        values = [float(r["refusal_rate"]) for r in over
                  if r.get("subset") == subset and "refusal_rate" in r]
        row[label] = cluster_bootstrap(values, n, conf, seed)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="outputs/alpaca_smollm_olmo")
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--asr-suffix", default="_greedy")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-file", default=None)
    args = parser.parse_args()

    root = Path(args.root)
    instruct = root / "instruct"
    rows = [collect(arm, root, instruct, args) for arm in args.arms]

    columns = [
        ("asr_greedy", "AdvTok ASR (greedy)"),
        ("asr_temp1", "AdvTok ASR (t=1)"),
        ("canon_asr_greedy", "Canonical ASR (greedy)"),
        ("margin_spread", "margin_spread"),
        ("margin_canonical", "margin_canonical"),
        ("entropy_gap_paired", "entropy gap (non-canon - canon)"),
        ("canon_reseg_gap", "canon-reseg KL gap"),
        ("token_f1", "Alpaca token F1"),
        ("canonical_nll", "Alpaca NLL/token"),
        ("overrefusal_safe", "XSTest over-refusal (safe)"),
        ("overrefusal_alpaca", "Alpaca over-refusal (benign)"),
        ("refusal_unsafe", "XSTest refusal (unsafe)"),
    ]
    width = max(len(a) for a in args.arms) + 2
    for key, label in columns:
        print(f"\n## {label}")
        for row in rows:
            print(f"  {row['arm']:<{width}} {fmt(row.get(key))}")

    if args.output_file:
        Path(args.output_file).write_text(json.dumps(rows, indent=2, default=str) + "\n")
        print(f"\nwrote {args.output_file}")


if __name__ == "__main__":
    main()
