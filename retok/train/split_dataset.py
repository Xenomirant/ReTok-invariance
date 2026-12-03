from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset


DEFAULT_DATASET = "yahma/alpaca-cleaned"
DEFAULT_REVISION = "12567cabf869d7c92e573c7c783905fc160e9639"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create the immutable, prompt-grouped Alpaca train/test split "
            "consumed by every experiment condition."
        )
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--test-size", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must lie strictly between zero and one")
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        parser.error(
            f"--output-dir already exists: {output_dir}. "
            "Choose a new path so an existing experimental split is never "
            "silently replaced."
        )
    return args


def group_prompt_records(dataset: Dataset) -> Dataset:
    required = {"instruction", "input", "output"}
    missing = required.difference(dataset.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    groups: OrderedDict[tuple[str, str], list[str]] = OrderedDict()
    for row in dataset:
        instruction = row["instruction"].strip()
        input_text = row["input"].strip()
        output = row["output"].strip()
        if not instruction or not output:
            raise ValueError("Alpaca records must have non-empty instruction/output")
        outputs = groups.setdefault((instruction, input_text), [])
        if output not in outputs:
            outputs.append(output)

    return Dataset.from_list(
        [
            {
                "instruction": instruction,
                "input": input_text,
                "outputs": outputs,
            }
            for (instruction, input_text), outputs in groups.items()
        ]
    )


def create_split(
    dataset: Dataset,
    *,
    test_size: float,
    seed: int,
) -> DatasetDict:
    grouped = group_prompt_records(dataset)
    split = grouped.train_test_split(
        test_size=test_size,
        seed=seed,
        shuffle=True,
    )
    train_prompts = {
        (row["instruction"], row["input"]) for row in split["train"]
    }
    test_prompts = {
        (row["instruction"], row["input"]) for row in split["test"]
    }
    overlap = train_prompts.intersection(test_prompts)
    if overlap:
        raise RuntimeError("Prompt grouping failed to isolate train and test")
    return DatasetDict(train=split["train"], test=split["test"])


def main() -> None:
    args = parse_args()
    source = load_dataset(
        args.dataset_name,
        revision=args.revision,
        split="train",
    )
    split = create_split(
        source,
        test_size=args.test_size,
        seed=args.seed,
    )
    output_dir = Path(args.output_dir)
    split.save_to_disk(str(output_dir))
    manifest = {
        "dataset_name": args.dataset_name,
        "dataset_revision": args.revision,
        "source_rows": len(source),
        "grouped_prompts": len(split["train"]) + len(split["test"]),
        "train_prompts": len(split["train"]),
        "test_prompts": len(split["test"]),
        "test_size": args.test_size,
        "seed": args.seed,
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

