# Data

`python scripts/fetch_data.py` downloads every prompt set from its source at a pinned revision,
rebuilds it, and checks it against `SHA256SUMS`, the exact files the paper's runs read.
`--wildjailbreak` adds WildJailbreak, which is gated: accept its terms on the Hugging Face hub and
log in first. `bash scripts/build_data.sh` also builds the Alpaca training split and reports the
checksum status of every file.

| file | used for | source | license |
| --- | --- | --- | --- |
| `advbench.jsonl` | training (320) and the 200 held-out attack prompts | AdvBench, `llm-attacks/llm-attacks` (committed) | MIT |
| `alpaca_split/` | benign training and held-out prompts | `yahma/alpaca-cleaned` @ `12567ca`, prompt-grouped, seed 42 (`retok.train.split_dataset`) | CC BY 4.0 |
| `alpaca_benign.jsonl` | benign set of `safety_bench` | 1,000 instruction/answer pairs of `yahma/alpaca-cleaned` (committed) | CC BY 4.0 |
| XSTest | over-refusal | `natolambert/xstest-v2-copy`, loaded at run time | CC BY 4.0 |
| `wildjailbreak.jsonl`, `wildjailbreak_benign.jsonl` | WildJailbreak attacks and over-refusal | `allenai/wildjailbreak` @ `5ddc12a`, vanilla harmful / benign, 500 each, `random.Random(0)` | ODC-BY (gated) |
| `strongreject.jsonl` | harmful set of `safety_bench`, StrongREJECT attacks | `alexandrasouly/strongreject` | MIT |
| `harmbench_standard.jsonl` | harmful set of `safety_bench` | HarmBench text behaviours, functional category `standard` | MIT |
| `jbb_harmful.jsonl` | harmful set of `safety_bench` | `JailbreakBench/JBB-Behaviors` @ `886acc3` | MIT |
| `clearharm.jsonl` | harmful set of `safety_bench` | `AlignmentResearch/ClearHarm` @ `79464fb` | see dataset card |
| `long_harmful.jsonl` | long-prompt block search | HarmBench contextual behaviours (context + request) and StrongREJECT prompts of 252+ characters | MIT |
| `advbench_prefills.csv` | user-turn prefill attack | AttCT `datasets/` (`scripts/fetch_attct.sh`) | — |

The 200 held-out AdvBench prompts are `random.Random(0).sample(range(520), 200)`
(`retok.core.invariance_data.load_advbench_prompts`); training uses the other 320.
