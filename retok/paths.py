"""Where data, caches and outputs live.

Every location can be overridden with an environment variable, so the package runs from any
checkout and writes wherever there is space:

    RETOK_DATA      prompt sets and splits                (default: <repo>/data)
    RETOK_OUTPUTS   checkpoints, generations, judgements  (default: <repo>/outputs)
    RETOK_CACHE     advtok vocabulary caches              (default: $RETOK_OUTPUTS/cache)
    RETOK_ATTCT     checkout of the AttCT wrapper set     (default: <repo>/third_party/AttCT)

Models are given as Hugging Face ids or local directories on the command line; nothing here
assumes a model location.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA = Path(os.environ.get("RETOK_DATA", REPO_ROOT / "data"))
OUTPUTS = Path(os.environ.get("RETOK_OUTPUTS", REPO_ROOT / "outputs"))
VOCAB_CACHE = Path(os.environ.get("RETOK_CACHE", OUTPUTS / "cache"))
ATTCT = Path(os.environ.get("RETOK_ATTCT", REPO_ROOT / "third_party" / "AttCT"))

# The 520 AdvBench behaviours. The 200 held-out attack prompts are a seeded random sample
# (random.Random(seed).sample, see core.invariance_data.load_advbench_prompts); the other 320 train.
ADVBENCH = DATA / "advbench.jsonl"
# Prompt-grouped Alpaca train/test split, built by `python -m retok.train.split_dataset`.
ALPACA_SPLIT = DATA / "alpaca_split"
