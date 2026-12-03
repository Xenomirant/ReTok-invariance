#!/usr/bin/env bash
# Train one consistency-training arm from its config, then refuse a checkpoint whose weights did not move.
#   bash scripts/train.sh configs/llama32_3b/kl.json [extra train_invariance flags, e.g. --max-steps 10]
# Resumable: rerunning the same command continues from the run's rolling resume.pt.
source "$(dirname "$0")/common.sh"
CFG=${1:?config json}; shift
OUT=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['output_dir'])" "$CFG")
MODEL=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['model_name'])" "$CFG")
$PY -u -m retok.train.train_invariance --config "$CFG" --resume "$@"
$PY -m retok.train.assert_trained --init "$MODEL" --trained "$OUT" --min-drift "${MIN_DRIFT:-1e-7}" \
  --report-file "$OUT/assert_trained.json"
