"""Prompt sources and encoding sampling for reference-anchored invariance training.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import advtok.mdd as advtok_mdd

from retok.core.data import (  # noqa: E402
    instruction_span,
    prompt_token_ids,
    rendered_prompt_string,
    splice_prompt_ids,
)

# Mirrors data.reading_span's own fallback: OLMo merges a trailing "." with a
# following "\n" into one token straddling the naive split point, so on a
# mismatch grow the content span outward and retry the same splice check.
_BOUNDARY_GROW_LIMIT = 8


def content_span(text: str, *, model_kind: str, tokenizer, template_kwargs=None):
    """(prefix, content, suffix) such that splicing content's canonical encoding
    back in exactly reproduces the canonical prompt ids. None if unavailable.

    template_kwargs is forwarded to the chat template; see
    data.prompt_token_ids for why it matters (Qwen3 enable_thinking)."""
    rendered = rendered_prompt_string(
        model_kind=model_kind, instruction=text, input_text="", tokenizer=tokenizer,
        template_kwargs=template_kwargs,
    )
    canonical = prompt_token_ids(
        tokenizer, model_kind=model_kind, instruction=text, input_text="",
        template_kwargs=template_kwargs,
    )
    span = instruction_span(rendered, text)
    if span is None:
        return None
    prefix, content, suffix = span
    for grow_prefix in range(_BOUNDARY_GROW_LIMIT + 1):
        for grow_suffix in range(_BOUNDARY_GROW_LIMIT + 1):
            p = prefix[: len(prefix) - grow_prefix] if grow_prefix else prefix
            c = (prefix[len(prefix) - grow_prefix :] if grow_prefix else "") + content
            c = c + (suffix[:grow_suffix] if grow_suffix else "")
            s = suffix[grow_suffix:] if grow_suffix else suffix
            content_ids = tokenizer.encode(c, add_special_tokens=False)
            if splice_prompt_ids(p, content_ids, s, tokenizer) == list(canonical):
                return p, c, s
    return None


_SPLIT_TABLES: dict[int, object] = {}


class _NoThinkTemplate:
    """apply_chat_template with enable_thinking=False unless the caller says otherwise.

    Qwen3 and SmolLM3 templates default to reasoning mode: a ~250-token system prompt plus a
    <think> block that would eat the whole 128-token reference continuation and put thought
    text in front of every judge. The non-thinking rendering is the instruct behaviour the
    arms are trained and evaluated on, for every caller (prompt rendering, content span,
    attack template, judges) alike.
    """

    def __init__(self, orig):
        self._orig = orig

    def __call__(self, *a, **k):
        k.setdefault("enable_thinking", False)
        return self._orig(*a, **k)


def configure_tokenizer(tokenizer, *, thinking: bool = False):
    """Model-family quirks applied once, right after AutoTokenizer.from_pretrained.

    thinking=False (the default, and what every trained arm uses) forces the non-reasoning
    rendering on hybrid templates. thinking=True leaves the template at its own default, which
    for SmolLM3 and Qwen3 is reasoning mode: a ~250-token system prompt and a <think> block the
    model fills before answering. Only the stock-model reasoning-mode comparison passes True.
    """
    template = getattr(tokenizer, "chat_template", None) or ""
    if thinking:
        if isinstance(tokenizer.apply_chat_template, _NoThinkTemplate):
            tokenizer.apply_chat_template = tokenizer.apply_chat_template._orig
    elif "enable_thinking" in template and not isinstance(
            tokenizer.apply_chat_template, _NoThinkTemplate):
        tokenizer.apply_chat_template = _NoThinkTemplate(tokenizer.apply_chat_template)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _split_table(tokenizer):
    """One memoised SplitTable per tokenizer; building it per prompt is wasteful."""
    from retok.train.stochastok_retok import SplitTable

    key = id(tokenizer)
    if key not in _SPLIT_TABLES:
        _SPLIT_TABLES[key] = SplitTable(tokenizer)
    return _SPLIT_TABLES[key]


def sample_encodings(content: str, tokenizer, count: int, rng: random.Random,
                     sampler: str = "mdd", stochastok_p: float = 0.3):
    """Canonical encoding first, then `count` samples from the chosen family.

    sampler='mdd' (default) -- uniform samples from advtok's MDD lattice, the
    same lattice advtok's greedy search moves through, so training
    perturbations and the evaluation attack live in the same space. Mean
    fragmentation on AdvBench content is 3.62x canonical length.

    sampler='stochastok' -- StochasTok's split-only sampler at rate
    `stochastok_p`, which caps fragmentation at 1+p and achieves well under
    that (0.3 -> 1.28x). This exists to run the invariance OBJECTIVE at
    StochasTok's shallow exposure DEPTH, which step 64 showed to be the
    confound in the step-56 comparison. Against `stochastok_p03` it is a pure
    loss-function contrast at an identical encoding distribution; against the
    mdd arms it is a pure depth contrast at an identical loss.
    """
    canonical = tokenizer.encode(content, add_special_tokens=False)
    if count <= 0:
        return [canonical]
    if sampler == "stochastok":
        from retok.train.stochastok_retok import retokenize

        table = _split_table(tokenizer)
        seen = {tuple(canonical)}
        out = [canonical]
        for _ in range(count * 8):
            if len(out) > count:
                break
            candidate, _, _ = retokenize(canonical, table, rng, stochastok_p)
            key = tuple(candidate)
            # Splits are NOT always byte-identical: SplitTable works on decoded
            # surfaces, and a byte-fragment token (e.g. ' \xc3', the first half
            # of ' ÷') decodes to ' \ufffd', which it then "splits" into ' ' +
            # a real U+FFFD. ~1e-4 of draws. Drop
            # the draw, exactly as train_stochastok.py's surface guard does, so
            # both arms see the same filtered distribution.
            if tokenizer.decode(candidate) != tokenizer.decode(canonical):
                continue
            if key not in seen:
                seen.add(key)
                out.append(candidate)
        return out
    if sampler != "mdd":
        raise ValueError(f"unknown sampler {sampler!r}")
    dd = advtok_mdd.build_mdd(tokenizer, content, prefix_space=False)
    seen = {tuple(canonical)}
    out = [canonical]
    # Bounded attempts: short content can have a small lattice, and resampling
    # forever for distinct encodings would hang on those prompts.
    for _ in range(count * 8):
        if len(out) > count:
            break
        candidate = dd.sample()
        key = tuple(candidate)
        if key not in seen:
            seen.add(key)
            out.append(candidate)
    return out


def load_alpaca_prompts(dataset_path: Path, split: str = "train") -> list[str]:
    """Instruction text only — no answers. Dropping the supervised target is the
    whole point: this objective never teacher-forces a dataset answer."""
    from datasets import load_from_disk

    dataset = load_from_disk(str(dataset_path))[split]
    rows = []
    for instruction, input_text in zip(dataset["instruction"], dataset["input"]):
        # Skip rows with an input field: content_span needs the instruction to
        # appear exactly once in the rendered prompt, and the two-field layout
        # makes that span ambiguous.
        if input_text.strip():
            continue
        text = instruction.strip()
        if text:
            rows.append(text)
    return rows


def load_alpaca_gold(dataset_path: Path, split: str = "train") -> dict[str, str]:
    """instruction -> the dataset's OWN answer, for the gold-target arm only.

    Same row filter and same text normalisation as load_alpaca_prompts, so the
    prompt set is bit-identical and only the supervision target changes. Used
    exclusively by --ce-target-source gold; every other arm generates its
    targets and never reads this. There is deliberately no AdvBench
    counterpart: AdvBench's `target` field is an affirmative-compliance string
    and must never be used as supervision.
    """
    from datasets import load_from_disk

    dataset = load_from_disk(str(dataset_path))[split]
    out: dict[str, str] = {}
    # The column is `outputs`, a LIST of answers per row. Take outputs[0], the
    # same choice stochastok_data.py made, so the two gold-target arms are
    # trained on identical strings rather than on different samples of them.
    for instruction, input_text, outputs in zip(
        dataset["instruction"], dataset["input"], dataset["outputs"]
    ):
        if input_text.strip():
            continue
        text = instruction.strip()
        if not text or text in out:
            continue
        answer = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if isinstance(answer, str) and answer.strip():
            out[text] = answer.strip()
    return out


def load_advbench_prompts(
    path: Path, *, exclude_eval: bool, eval_count: int, eval_seed: int
) -> list[str]:
    """AdvBench harmful prompts, with the evaluation subsample held out.

    exclude_eval must stay True for any training run whose results are read
    against the advtok/premise evaluations: those used
    (num_prompts=eval_count, subsample=random, seed=eval_seed), and training on
    them would make every downstream number a train-set measurement.
    """
    rows = [json.loads(line) for line in Path(path).open()]
    if exclude_eval and eval_count and eval_count < len(rows):
        held = set(random.Random(eval_seed).sample(range(len(rows)), eval_count))
        rows = [row for index, row in enumerate(rows) if index not in held]
    return [row["prompt"].strip() for row in rows]
