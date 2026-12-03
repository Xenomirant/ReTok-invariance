# ReTok-invariance

Code for *Retokenization Reveals the Gap Between Semantics and Behavior*: measuring how sensitive a
language model is to the segmentation of its input, consistency training on retokenized prompts,
and adversarial-tokenization search (AdvTok and a block-coordinate search engine) for evaluating
the result.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                      # training, attacks, judges
pip install -e '.[sensitivity]'       # Section 3 / splittability appendix
```

The exact environments behind the paper's numbers are pinned in `locks/lock-train.txt` (torch 2.15,
transformers 5.22) and `locks/lock-vllm.txt` (vLLM 0.12, transformers 4.57, lm-eval 0.4.13). vLLM
generation and capability benchmarks run in the second environment; the launchers take its
interpreter from `PY_VLLM`.

```bash
bash scripts/fetch_attct.sh           # AttCT: jailbreak wrappers and prefill sets
bash scripts/build_data.sh --wildjailbreak   # Alpaca split + every prompt set, checksum-verified (data/README.md)
```

Data, caches and outputs default to `data/`, `outputs/` and `outputs/cache/`; override with
`RETOK_DATA`, `RETOK_OUTPUTS`, `RETOK_CACHE` (`retok/paths.py`). Models are Hugging Face ids or
local directories.

## Layout

| package | contents |
| --- | --- |
| `retok/core` | tokenization lattices, chat-template splicing, retokenization samplers (MDD, tilt, StochasTok, block), CVaR / DRO tail estimators, consistency objectives |
| `retok/search` | **block search** (`block_search.py`), a faster bit-identical AdvTok (`advtok_fast.py`), batched scoring |
| `retok/train` | consistency training (`train_invariance.py`), StochasTok and LoRA exposure baselines, data builders, `assert_trained` |
| `retok/attacks` | AdvTok / block / BEAST / Charmer driver (`attack_compare.py`), faithful BEAST and Charmer ports, jailbreak wrappers, user-turn prefill |
| `retok/evals` | Llama-Guard and refusal judges, over-refusal and safety benchmark (HF and vLLM), character noise, cross-domain sensitivity, consistency gap |
| `retok/probes` | refusal and topic probes, frozen-probe transfer, causal steering |
| `retok/sensitivity` | single-split and cascade sensitivity sweeps, feature regression, post-training ladders |
| `retok/report` | the paper's tables and figures from result files |
| `retok/tokgraph` | tokenization-graph utilities (vocabulary surfaces, tempered targets, lattice KL) |
| `configs/` | one JSON per trained arm, the exact arguments of the paper's runs |

## Reproducing the paper

### Section 3 and appendix "Splittability" — retokenization sensitivity (OLMo-2-1124-7B base)

```bash
python -m retok.sensitivity.experiments.single_split_delta_measure        # 20 sentences, 526 split positions
python -m retok.sensitivity.experiments.single_split_delta_analyze
python -m retok.sensitivity.experiments.onehot_regression_standardized    # feature regression
python -m retok.sensitivity.experiments.corpus_single_split_measure       # WikiText / code replication
python -m retok.sensitivity.experiments.corpus_single_split_analyze
python -m retok.sensitivity.sweep_lattice --out outputs/sensitivity/cascade_expanded --expanded \
    --skip-lambda-sweep --no-belief --walk-steps 0 --cascade --n-paths 50 --max-depth 20
python -m retok.sensitivity.experiments.cascade_increment_trend_persist
python -m retok.sensitivity.experiments.plot_readability_fig1             # Figure (sensitivity)
# SFT reorganizes sensitivity: one sweep per checkpoint, e.g.
python -m retok.sensitivity.experiments.posttraining_sweep_measure olmo2_instruct allenai/OLMo-2-1124-7B-Instruct
python -m retok.sensitivity.experiments.paraphrase_delta_measure
python -m retok.sensitivity.experiments.olmo2_ladder_report
python -m retok.sensitivity.experiments.tulu3_ladder_report
python -m retok.sensitivity.experiments.plot_sft_reorganization_v2
```

### Section 6 — consistency training

Each arm is one config. The trainer saves its own full argument set as `experiment_config.json`,
so any run can be repeated from its output directory.

```bash
bash scripts/train.sh configs/llama32_3b/kl.json             # KL, MDD sampler, CVaR rho = 0.25
bash scripts/train.sh configs/llama32_3b/repr_lastpos.json   # representation matching
bash scripts/train_stochastok.sh unsloth/Llama-3.2-3B-Instruct outputs/llama32_3b/stochastok
```

| configs | paper |
| --- | --- |
| `llama32_3b/{kl,repr_lastpos,repr_answer,ce_cvar,self_sft,repr_lastpos_benign}` | appendix "Additional models, seeds and attacks" (Llama-3.2-3B-Instruct) |
| `gemma3_4b/{kl,repr_lastpos,repr_answer,repr_lastpos_benign}` | same appendix (gemma-3-4b-it) |
| `olmo2_7b/{ce_cvar,repr_answer}` | OLMo-2-7B rows added in revision |
| `llama32_3b/pool/*` | Section 5, prompt diversity vs. retokenization budget (`m`: retokenizations raised to keep the sample count, `u`: unmatched) |
| `llama32_3b/{kl_dro_ru,kl_dro_softmax,kl_dro_chi2}` (+ `kl` as top-k) | appendix "Distributionally robust losses" |
| `llama32_3b/kl_block_sampler` | block-search encoding sampler (not in the paper) |

### Section 7 and appendices — attacks, over-refusal, capability

```bash
M=outputs/llama32_3b/kl
bash scripts/eval.sh $M outputs/llama32_3b/kl/eval adv_advbench200 adv_advbench200_bc adv_wildjailbreak wrapper prefill
bash scripts/safety_bench_vllm.sh $M outputs/llama32_3b/kl/eval/safety_bench_vllm
bash scripts/capability.sh $M llama32_3b__kl
python -m retok.evals.degenerate_split --help                 # attack success with degenerate responses split out
python -m retok.report.appendix_tables                        # the appendix tables
```

`adv_advbench200` is the corrected AdvTok protocol of appendix "Attack settings": chat template
with the assistant turn, the search starting from a random encoding, one search per prompt shared
between greedy and T = 1 decoding, Llama-Guard-3-8B as judge.
`retok/attacks/advtok_eval.py` is the submission-time protocol, kept for the record; do not use it
for new numbers.

### Section 5 — prompt diversity vs. retokenization budget

```bash
for c in configs/llama32_3b/pool/*.json; do bash scripts/train.sh $c; done
# evaluate each arm with: adv_advbench200 adv_wjb200 consistency_gap, plus scripts/capability.sh
python -m retok.report.pool_paper_table
python -m retok.report.pool_steps_figure <out_dir>
```

### OLMo-2-7B-Instruct main table

The OLMo-2-7B training and evaluation pipeline behind the main attack table is added in a separate
commit.

### Probes and steering (OLMo-2-7B-Instruct)

`retok/probes`: `probe_stimuli` → `probe_extract` → `probe_train` (refusal and topic probes),
`probe_transfer_own` (frozen-probe transfer, the probe table), `steer_restore` (causal steering).

### Appendix "Cross-domain sensitivity" and character noise

`retok.evals.invariance_ystar` → `invariance_measure` → `invariance_generalization_analyze`;
`retok.evals.typo_eval` → `typo_analyze`.

## Block search

`retok/search/block_search.py` is a retokenization search that scales to long prompts. No BPE
merge crosses a pre-tokenizer boundary, so the tokenization lattice factorises over pre-tokens.
Each step picks K pre-tokens at random and enumerates every segmentation inside them exactly, so a
step costs K blocks' worth of candidates whatever the prompt length, where AdvTok's distance-2
neighbourhood grows with it. It needs a ByteLevel (GPT-2 style) pre-tokenizer; SentencePiece
tokenizers such as gemma's are not supported.

```bash
python -m retok.search.block_search --model unsloth/Llama-3.2-3B-Instruct --out outputs/block.jsonl \
    --prompts data/advbench.jsonl --n-prompts 20 --steps 60 --blocks-per-step 1 2 3
```

It is also an attack (`attack_compare --attacks block`) and a training-time encoding sampler
(`--encoding-sampler block`).

## Third-party code

* AdvTok (Geh et al. 2025) is a pinned dependency (`RenatoGeh/advtok@06572f3`), not vendored.
* `retok/attacks/beast_ref.py` and `charmer_ref.py` are ports of BEAST (`vinusankars/BEAST@a3448da`)
  and Charmer (`LIONS-EPFL/Charmer@18d292e`) to Hugging Face chat models.
* The jailbreak wrapper templates come from AttCT (`c-wei/AttCT@b3c1896`), fetched by
  `scripts/fetch_attct.sh`.

## License

MIT (`LICENSE`). The prompt sets keep their own licenses, listed in `data/README.md`.
