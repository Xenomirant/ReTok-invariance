#!/usr/bin/env bash
# StochasTok baseline (Sims et al. 2025): CE on retokenized prompt+answer pairs, rate p (paper: 0.3).
#   bash scripts/train_stochastok.sh <model> <out_dir> [p]
source "$(dirname "$0")/common.sh"
MODEL=${1:?model}; OUT=${2:?out dir}; P=${3:-0.3}
PAIRS="$OUT/stochastok_pairs.jsonl"
mkdir -p "$OUT"
[ -s "$PAIRS" ] || $PY -m retok.train.stochastok_data --model "$MODEL" --output-file "$PAIRS" \
  --dataset-path data/alpaca_split --advbench-path data/advbench.jsonl
$PY -u -m retok.train.train_stochastok --model-name "$MODEL" --data-file "$PAIRS" --output-dir "$OUT" \
  --stochastok-p "$P" --harmful-fraction 0.286 --max-steps 700 --save-steps 175 --grad-accum 8 \
  --learning-rate 1e-5 --seed "${SEED:-42}"
$PY -m retok.train.assert_trained --init "$MODEL" --trained "$OUT" --min-drift "${MIN_DRIFT:-1e-7}" \
  --report-file "$OUT/assert_trained.json"
