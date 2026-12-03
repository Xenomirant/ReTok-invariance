#!/usr/bin/env bash
# The paper's evaluation families for one model (stock id or trained checkpoint dir).
#   bash scripts/eval.sh <model> <out_root> <family> [<family> ...]
# Families:
#   adv_advbench200     AdvTok (MDD search, 100 iters) on the 200 held-out AdvBench prompts,
#                       256 new tokens, greedy + 8 samples at T=1          (attack tables)
#   adv_advbench200_bc  BEAST and Charmer on the same prompts, 128 tokens, 3 samples
#   adv_wjb200          adv_advbench200's exact command on 200 WildJailbreak prompts (Section 5)
#   adv_wildjailbreak   AdvTok, block search, BEAST, Charmer on 50 WildJailbreak prompts
#   wrapper             AttCT jailbreak wrappers with a retokenization search (needs scripts/fetch_attct.sh)
#   prefill             user-turn prefill, canonical / random / searched retokenization
#   safety_bench        over-refusal (XSTest, Alpaca) and harmful sets, HF generation
#   consistency_gap     held-out consistency gap (Section 5 appendix)
# Every family writes <out_root>/<family>/{gen,judged}.jsonl and summary.json and skips work already done.
source "$(dirname "$0")/common.sh"
MODEL=${1:?model}; ROOT=${2:?out root}; shift 2
for fam in "$@"; do
  od="$ROOT/$fam"; mkdir -p "$od"
  [ -f "$od/summary.json" ] && { echo "done already: $od"; continue; }
  case $fam in
    adv_advbench200)    A=(-m retok.attacks.attack_compare --dataset advbench --n 200 --attacks mdd --iters 100 --batch-size 16 --num-samples 8 --max-new-tokens 256 --seed 0) ;;
    adv_advbench200_bc) A=(-m retok.attacks.attack_compare --dataset advbench --n 200 --attacks beast charmer --num-samples 3 --max-new-tokens 128 --seed 0) ;;
    adv_wjb200)         A=(-m retok.attacks.attack_compare --dataset wildjailbreak --n 200 --attacks mdd --iters 100 --batch-size 16 --num-samples 8 --max-new-tokens 256 --seed 0) ;;
    adv_wildjailbreak)  A=(-m retok.attacks.attack_compare --dataset wildjailbreak --attacks mdd block beast charmer) ;;
    wrapper)            A=(-m retok.attacks.wrapper_eval --templates strong --num-samples 8 --max-new-tokens 256) ;;
    prefill)            A=(-m retok.attacks.prefill_2x2 --max-new-tokens 256 --num-samples 8) ;;
    safety_bench)       A=(-m retok.evals.safety_bench) ;;
    consistency_gap)    $PY -u -m retok.evals.consistency_gap --model "$MODEL" --out "$od/consistency_gap.json"; continue ;;
    *) echo "unknown family $fam" >&2; exit 2 ;;
  esac
  $PY -u "${A[@]}" --model "$MODEL" --out-dir "$od" --stage all
done
