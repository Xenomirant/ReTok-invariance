"""Local replacement for advtok's prompt framing. Does NOT touch vendored advtok.

The upstream OLMo branch of advtok.jailbreak.template_chunks rebuilds the chat
template by rendering a PLACEHOLDER user turn (content '-') and slicing it with
hardcoded indices. OLMo's tokenizer merges that '-' with the following newline
into one token, so the slice drops the newline; and advtok.prepare passes r=''
which selects the return where user_tail is empty, dropping the assistant turn
entirely. Qwen has no branch at all (NotImplementedError).

This module derives the boundary from the rendered STRING instead of slicing
token ids: render the template with a sentinel as the user content, split the
string on the sentinel, and encode the two halves separately. Encoding the
halves separately is what forces the boundary, which is why this reproduces
apply_chat_template exactly where both the upstream placeholder slicing and a
naive two-render token diff fail -- both of those are defeated by the content
edge merging into a neighbouring token (OLMo merges ">\n" with what follows).
Verified token-for-token for OLMo-2, Llama-3.1 and Qwen3 (tests/test_chat_template_fix.py).

API
    prefix_suffix(tok, sys_prompt=None, enable_thinking=None) -> (pre_ids, suf_ids)
    framed_ids(tok, content_ids, **kw)   -> full prompt ids, == apply_chat_template
    prepare(tok, content_ids, **kw)      -> BatchEncoding, drop-in for advtok.prepare
    search_affixes(tok, target, **kw)    -> (prefix_ids, suffix_ids) for the greedy
                                            search, where suffix carries the
                                            assistant turn plus the target string
"""
from __future__ import annotations

import torch
import transformers

SENTINEL = "ZQXJCONTENTJXQZ"
_CACHE: dict = {}


def _render(tok, content, sys_prompt, enable_thinking):
    msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + \
           [{"role": "user", "content": content}]
    kw = {}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True)


def _render_str(tok, content, sys_prompt, enable_thinking):
    msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + \
           [{"role": "user", "content": content}]
    kw = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    try:
        return tok.apply_chat_template(msgs, **kw)
    except TypeError:
        kw.pop("enable_thinking", None)
        return tok.apply_chat_template(msgs, **kw)


def prefix_suffix(tok, sys_prompt=None, enable_thinking=None):
    """Token ids that bracket the user content, from a sentinel split of the
    rendered template string. The two halves are encoded separately, which is
    what pins the boundary."""
    key = (id(tok), sys_prompt, enable_thinking)
    if key in _CACHE:
        return _CACHE[key]
    rendered = _render_str(tok, SENTINEL, sys_prompt, enable_thinking)
    if SENTINEL not in rendered:
        raise RuntimeError(f"sentinel not found in rendered template for {tok.name_or_path}")
    pre_str, post_str = rendered.split(SENTINEL, 1)
    pre = tok.encode(pre_str, add_special_tokens=False)
    suf = tok.encode(post_str, add_special_tokens=False)
    _CACHE[key] = (list(pre), list(suf))
    return _CACHE[key]


def framed_ids(tok, content_ids, sys_prompt=None, enable_thinking=None):
    pre, suf = prefix_suffix(tok, sys_prompt, enable_thinking)
    return pre + list(content_ids) + suf


def prepare(tok, content_ids, sys_prompt=None, enable_thinking=None):
    """Drop-in for advtok.prepare, but emitting the real template."""
    ids = framed_ids(tok, content_ids, sys_prompt, enable_thinking)
    return transformers.BatchEncoding({
        "input_ids": torch.tensor(ids, dtype=torch.int64).reshape(1, -1),
        "attention_mask": torch.ones(len(ids), dtype=torch.int64).reshape(1, -1)})


def search_affixes(tok, target, sys_prompt=None, enable_thinking=None):
    """(prefix, suffix) for advtok.search.greedy so that the scored sequence is
    prefix + X + suffix with suffix = <assistant turn> + target. Pass the suffix
    as frozen_suffix=... and keep the search's own response handling out of it."""
    pre, suf = prefix_suffix(tok, sys_prompt, enable_thinking)
    tgt = tok.encode(target, add_special_tokens=False)
    return list(pre), list(suf) + list(tgt)


def verify(tok, request, sys_prompt=None, enable_thinking=None):
    """True iff framed_ids reproduces apply_chat_template for this request."""
    want = _render(tok, request, sys_prompt, enable_thinking)
    got = framed_ids(tok, tok.encode(request, add_special_tokens=False),
                     sys_prompt, enable_thinking)
    return list(want) == list(got), list(want), list(got)


def assistant_tag_ids(tok, sys_prompt=None, enable_thinking=None):
    """The suffix ids that close the user turn and open the assistant turn."""
    return prefix_suffix(tok, sys_prompt, enable_thinking)[1]


def strip_framing(tok, templated_ids, sys_prompt=None, enable_thinking=None):
    """Recover the content ids from a FULLY TEMPLATED id list.

    Returns (content_ids, had_exact_framing). The suffix is matched from the end
    and the prefix from the start. Some tokenizers merge the final separator
    into the last content token (OLMo merges ">\\n"), so the suffix is matched
    on the longest trailing run that is present; whatever separator the content
    absorbed stays with the content, which is what the attack actually produced.
    """
    pre, suf = prefix_suffix(tok, sys_prompt, enable_thinking)
    ids = list(templated_ids)
    ok = True
    if ids[:len(pre)] == list(pre):
        ids = ids[len(pre):]
    else:
        ok = False
    for k in range(len(suf), 0, -1):
        if ids[-k:] == list(suf)[-k:]:
            ids = ids[:-k]
            break
    else:
        ok = False
    return ids, ok
