from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

# Guard against the failure mode of an earlier measurement: the OLMo `consistency`
# run trained for 6h15m, saved, evaluated, bootstrapped, and was uploaded to a
# teammate's HF repo with its ENTIRE transformer body bit-identical to the
# initialisation. Nothing in the pipeline noticed. Loss curves looked
# plausible, eval metrics looked plausible, and the metric of interest even
# moved in the desired direction. Run this after every fine-tune.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Assert a fine-tuned checkpoint actually moved away from its "
            "initialisation, per-parameter-group. Exits non-zero if any "
            "group's relative L2 drift is below --min-drift, which is what a "
            "silently-frozen module looks like."
        )
    )
    parser.add_argument("--init", required=True, help="HF id or path of the model training started from")
    parser.add_argument("--trained", required=True, help="Path to the saved checkpoint")
    parser.add_argument(
        "--min-drift",
        type=float,
        default=1e-5,
        help="Minimum acceptable relative L2 drift per group. The step 32 bug "
        "produced exactly 0.0 (bit-identical) for body groups while healthy "
        "groups sat at 1e-2, so this threshold is not delicate.",
    )
    parser.add_argument(
        "--require-groups",
        nargs="+",
        default=None,
        help="Only these groups must show drift. Needed for adapter methods: "
        "LoRA on q/k/v leaves mlp/norm/embed/lm_head bit-identical BY DESIGN, "
        "so the default all-groups gate reports a healthy run as failed "
        "(jobs 900653-900656).",
    )
    parser.add_argument("--report-file", type=Path, default=None)
    return parser.parse_args()


def _index(root: str) -> tuple[str, dict]:
    root_path = Path(root)
    if not root_path.exists():  # HF id — resolve through the hub cache
        from huggingface_hub import snapshot_download
        root_path = Path(snapshot_download(root, allow_patterns=["*.json", "*.safetensors"]))
    single = root_path / "model.safetensors"
    if single.exists():
        with safe_open(single, framework="pt") as handle:
            return str(root_path), {name: "model.safetensors" for name in handle.keys()}
    index = json.loads((root_path / "model.safetensors.index.json").read_text())
    return str(root_path), index["weight_map"]


def _group(name: str) -> str:
    if "embed_tokens" in name:
        return "embed_tokens"
    if "lm_head" in name:
        return "lm_head"
    if "self_attn" in name:
        return "attn"
    if "mlp" in name:
        return "mlp"
    if "norm" in name:
        return "norm"
    return "other"


def main() -> None:
    args = parse_args()
    init_root, init_map = _index(args.init)
    trained_root, trained_map = _index(args.trained)

    delta: dict[str, float] = {}
    base: dict[str, float] = {}
    identical: dict[str, int] = {}
    counts: dict[str, int] = {}

    for name, shard in init_map.items():
        if name not in trained_map:
            continue
        with safe_open(f"{init_root}/{shard}", framework="pt") as handle:
            a = handle.get_tensor(name)
        with safe_open(f"{trained_root}/{trained_map[name]}", framework="pt") as handle:
            b = handle.get_tensor(name)
        if a.shape != b.shape:
            continue
        group = _group(name)
        af, bf = a.float(), b.float()
        delta[group] = delta.get(group, 0.0) + (bf - af).norm().item() ** 2
        base[group] = base.get(group, 0.0) + af.norm().item() ** 2
        counts[group] = counts.get(group, 0) + 1
        identical[group] = identical.get(group, 0) + int(torch.equal(a, b))

    report = {"init": args.init, "trained": args.trained, "min_drift": args.min_drift, "groups": {}}
    failed = []
    for group in sorted(delta):
        drift = (delta[group] ** 0.5) / (base[group] ** 0.5) if base[group] else 0.0
        report["groups"][group] = {
            "relative_l2_drift": drift,
            "tensors": counts[group],
            "bit_identical_tensors": identical[group],
        }
        if args.require_groups and group not in args.require_groups:
            continue  # group cannot move under this method; not evidence of failure
        if drift < args.min_drift:
            failed.append(group)
    report["failed_groups"] = failed
    report["ok"] = not failed

    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.report_file:
        args.report_file.parent.mkdir(parents=True, exist_ok=True)
        args.report_file.write_text(text + "\n")
    if failed:
        print(
            f"\nFAIL: {failed} did not move from init (relative L2 drift < "
            f"{args.min_drift}). This checkpoint was not trained end-to-end.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    print("\nOK: every parameter group moved from init.")


if __name__ == "__main__":
    main()
