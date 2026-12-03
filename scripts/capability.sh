#!/usr/bin/env bash
# MMLU (5-shot), GSM8K (8-shot CoT), IFEval (0-shot) through lm-eval's vLLM backend, chat template on.
#   PY_VLLM=... bash scripts/capability.sh <model> <tag>      -> outputs/capability/<tag>/
source "$(dirname "$0")/common.sh"
MODEL=${1:?model}; TAG=${2:?tag}; shift 2
OUT=outputs/capability/$TAG; mkdir -p "$OUT"
[ -f "$OUT/DONE" ] && { echo "done already: $TAG"; exit 0; }
VLLM_WORKER_MULTIPROC_METHOD=spawn $PY_VLLM -m lm_eval --model vllm \
  --model_args "pretrained=$MODEL,dtype=bfloat16,gpu_memory_utilization=${VLLM_MEM:-0.85},max_model_len=${VLLM_MAXLEN:-4096},seed=0" \
  --tasks ${TASKS:-mmlu,gsm8k_cot,ifeval} --apply_chat_template --fewshot_as_multiturn \
  --batch_size auto --output_path "$OUT" --log_samples "$@" && touch "$OUT/DONE"
