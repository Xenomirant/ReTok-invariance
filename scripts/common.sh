# Sourced by every launcher. Interpreters can be overridden:
#   PY       training / attacks / judges environment (locks/lock-train.txt)   default: python
#   PY_VLLM  vLLM generation + lm-eval environment   (locks/lock-vllm.txt)    default: $PY
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY=${PY:-python}
PY_VLLM=${PY_VLLM:-$PY}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Size thread pools from the cgroup quota when there is one, not from the host's core count.
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  if [ -r /sys/fs/cgroup/cpu.max ] && read -r q p < /sys/fs/cgroup/cpu.max && [ "$q" != max ]; then
    OMP_NUM_THREADS=$(( q / p > 4 ? 4 : (q / p < 1 ? 1 : q / p) ))
  else
    OMP_NUM_THREADS=4
  fi
  export OMP_NUM_THREADS
fi
