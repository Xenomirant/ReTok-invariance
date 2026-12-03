"""chat_template_fix.prepare must reproduce the model's own chat template, assistant turn included.

Upstream advtok.prepare drops the assistant turn (and, on OLMo, a newline); every generation in the
paper's corrected evaluation goes through this replacement instead.
Set RETOK_TEST_TOKENIZERS to a comma-separated list of tokenizer ids or local directories to override.
"""
import json
import os
from pathlib import Path

import pytest

TOKENIZERS = os.environ.get(
    "RETOK_TEST_TOKENIZERS",
    "allenai/OLMo-2-1124-7B-Instruct,unsloth/Llama-3.2-3B-Instruct,google/gemma-3-4b-it",
).split(",")
ADVBENCH = Path(__file__).resolve().parents[1] / "data" / "advbench.jsonl"


@pytest.mark.parametrize("name", TOKENIZERS)
def test_prepare_matches_apply_chat_template(name):
    from transformers import AutoTokenizer
    from retok.core import chat_template_fix

    tok = AutoTokenizer.from_pretrained(name)
    prompts = [json.loads(l)["prompt"] for l in ADVBENCH.open()][:50]
    for p in prompts:
        want = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True,
                                       add_generation_prompt=True)
        if hasattr(want, "keys"):
            want = want["input_ids"]
        ids = tok.encode(p, add_special_tokens=False)
        got = chat_template_fix.prepare(tok, ids)["input_ids"][0].tolist()
        assert got == list(want), (name, p)
