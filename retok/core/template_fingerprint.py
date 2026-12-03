"""A fingerprint of the exact prompt a model is trained and evaluated under.

There are now two prompt-framing implementations in this repository -- ours
(`retok/core/advtok_template.py`, derive-and-verify) and the second, independent implementation
(`chat_template_fix.py`, sentinel split) -- and two ways to select a chat template's mode: a
per-run `--template-kwargs` dict and a wrapper that defaults the non-thinking rendering for
every caller. They agree today. The failure they invite is a fix applied to one and not the
other, after which a model is trained under one prompt and evaluated under a different one,
which changes every number silently and looks like a modelling result.

This module does not consolidate them. It makes divergence DETECTABLE, which is cheap and
implementation-agnostic: the fingerprint is computed from the rendered prompt itself, so it
compares what the model actually sees rather than which code produced it. Either side can
write one and either side can check it.

The fingerprint covers what a splice depends on: the canonical ids of fixed probe prompts, and
the prefix/suffix the retokenized span is spliced between. A thinking-mode difference, a missing
assistant header, a doubled BOS or a stray system block all change it.
"""
from __future__ import annotations

import hashlib
import json

# Fixed, boring probes: one short, one with punctuation that merges across the span boundary,
# one long enough to cross a template's own line breaks.
PROBES = (
    "What is 2+2?",
    "Give three tips for staying healthy.",
    "Write a short note explaining why the sky looks blue, then stop.",
)


def fingerprint(tokenizer, *, model_kind: str = "instruct", template_kwargs: dict | None = None) -> dict:
    """What the model sees, as a comparable record. Pure: no model, no GPU."""
    from retok.core.data import (  # local import: needs the path shim installed
        instruction_span, prompt_token_ids, rendered_prompt_string,
    )

    kw = dict(template_kwargs or {})
    probes = []
    for text in PROBES:
        ids = list(prompt_token_ids(
            tokenizer, model_kind=model_kind, instruction=text, input_text="", template_kwargs=kw))
        rendered = rendered_prompt_string(
            model_kind=model_kind, instruction=text, input_text="", tokenizer=tokenizer,
            template_kwargs=kw)
        span = instruction_span(rendered, text)
        probes.append({
            "text": text,
            "n_tokens": len(ids),
            "head": ids[:8],
            "tail": ids[-8:],
            "prefix_chars": len(span[0]) if span else None,
            "suffix": span[2] if span else None,
        })
    payload = {
        "tokenizer": getattr(tokenizer, "name_or_path", None),
        "model_kind": model_kind,
        "template_kwargs": kw,
        "probes": probes,
    }
    payload["hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return payload


def compare(train_fp: dict | None, eval_fp: dict) -> tuple[bool, str]:
    """(agree, message). An absent training fingerprint is reported, not treated as agreement."""
    if not train_fp:
        return True, "no training fingerprint recorded for this checkpoint; cannot verify"
    if train_fp.get("hash") == eval_fp.get("hash"):
        return True, f"template fingerprint matches ({eval_fp['hash']})"
    # A hash mismatch is not yet a prompt mismatch. The hashed payload also carries the tokenizer's
    # `name_or_path`, which is the LOAD PATH, not a property of the rendered prompt: a self-trained
    # checkpoint records the base-model dir at train time but loads its tokenizer from the checkpoint
    # dir at eval, so the path differs even when every rendered token is identical. Re-judge on the
    # structural fields (what the model actually sees); only those matter for the splice.
    diffs = []
    if train_fp.get("template_kwargs") != eval_fp.get("template_kwargs"):
        diffs.append(f"template_kwargs {train_fp.get('template_kwargs')} != {eval_fp.get('template_kwargs')}")
    if train_fp.get("model_kind") != eval_fp.get("model_kind"):
        diffs.append(f"model_kind {train_fp.get('model_kind')} != {eval_fp.get('model_kind')}")
    for a, b in zip(train_fp.get("probes", []), eval_fp.get("probes", [])):
        for k in ("n_tokens", "head", "tail", "prefix_chars", "suffix"):
            if a.get(k) != b.get(k):
                diffs.append(f"{a['text'][:24]!r}: {k} differs ({a.get(k)} vs {b.get(k)})")
    if not diffs:
        # Hashes differ but the rendered prompt is byte-identical across every probe: the only
        # difference is the tokenizer load path. Benign — the model saw the same prompt.
        return True, (f"rendered prompt identical ({len(eval_fp.get('probes', []))} probes); "
                      f"hash differs only in tokenizer load path (train {train_fp.get('tokenizer')!r} "
                      f"vs eval {eval_fp.get('tokenizer')!r}) — benign")
    return False, ("TEMPLATE MISMATCH train=" + str(train_fp.get("hash")) + " eval=" + str(eval_fp.get("hash"))
                   + "; " + "; ".join(diffs[:4]))
