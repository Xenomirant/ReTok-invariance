#!/usr/bin/env bash
# Build the Alpaca split (pinned dataset revision, seed 42), fetch the prompt sets, and check every
# data file against data/SHA256SUMS. Pass --wildjailbreak to include the gated WildJailbreak sets.
source "$(dirname "$0")/common.sh"
[ -d data/alpaca_split ] || $PY -m retok.train.split_dataset --output-dir data/alpaca_split
$PY scripts/fetch_data.py "$@"
