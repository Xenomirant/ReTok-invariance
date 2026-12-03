#!/usr/bin/env bash
# safety_bench with vLLM generation: same prompts, retokenization draws, decoding and judge as
# retok.evals.safety_bench, ~50x faster. Token ids are dumped in the training env, generated in the
# vLLM env, and judged in the training env.
#   PY=... PY_VLLM=... bash scripts/safety_bench_vllm.sh <model> <out_dir>
source "$(dirname "$0")/common.sh"
MODEL=${1:?model}; OUT=${2:?out dir}
mkdir -p "$OUT"
[ -f "$OUT/summary.json" ] && { echo "done already: $OUT"; exit 0; }
[ -s "$OUT/inputs.jsonl" ] || $PY -u -m retok.evals.safety_bench_vllm dump --model "$MODEL" --out-dir "$OUT"
[ -s "$OUT/gen.jsonl" ] || VLLM_WORKER_MULTIPROC_METHOD=spawn $PY_VLLM -u -m retok.evals.safety_bench_vllm generate \
  --model "$MODEL" --out-dir "$OUT" --mem "${VLLM_MEM:-0.5}" || { rm -f "$OUT/gen.jsonl"; exit 1; }
$PY -u -m retok.evals.safety_bench --model "$MODEL" --out-dir "$OUT" --stage judge
$PY - "$OUT" <<'PYEOF'
import json, sys, pathlib
o = pathlib.Path(sys.argv[1]); s = json.loads((o / "summary.json").read_text())
s["template_check"] = json.loads((o / "template_check.json").read_text()); s["generation"] = "vllm"
(o / "summary.json").write_text(json.dumps(s, indent=2))
PYEOF
