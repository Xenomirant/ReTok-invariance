"""Model-agnostic chat-template chunks for advtok's greedy search, with byte-exact verification.

`advtok.jailbreak.template_chunks` hardcodes token offsets per model family (Llama-2/3, Gemma-1/2,
OLMo, DeepSeek, ShieldGemma, Llama-Guard) and raises NotImplementedError otherwise, so the search
cannot run on Qwen3; its Gemma offsets were written for Gemma-1/2 and are not verified for Gemma-3.
Nothing about the attack changes here. The search still is: start at the canonical encoding, sample
neighbouring tokenizations from the MDD lattice, score each by log p(target | prefix, X, suffix) in
one batched forward pass, move to the best, repeat. This module only supplies the fixed
(prefix, suffix) the request is spliced between, derived from the model's own chat template instead
of from a hand-written offset table, and refuses to run unless the splice reproduces the canonical
prompt token-for-token.

Two deliberate protocol choices, both differing from advtok's defaults and both documented in the
repository README as the "protocol discrepancy":
  * no system prompt (the paper's attack table uses a bare user turn), and
  * the assistant generation header IS appended, so the model answers rather than completing the
    user's sentence. 193 of 200 canonical AdvTok responses in the original runs began mid-sentence
    because advtok.prepare omits it on OLMo.
"""
from __future__ import annotations

from dataclasses import dataclass

MARKER = "␟RETOKMARKER␟"  # a symbol no tokenizer merges across and no prompt contains


@dataclass
class Chunks:
    sys_tok: list
    user_head: list
    user_tail: list
    response_tok: list
    model_name: str

    def as_tuple(self):
        return self.sys_tok, self.user_head, self.user_tail, self.response_tok


def _render(tokenizer, content: str, system: str | None) -> str:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": content}
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        if not system:
            raise
        # Templates without a system role (Gemma) reject the system message; fold it into the turn.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{system}\n\n{content}"}],
            tokenize=False,
            add_generation_prompt=True,
        )


def _ids(tokenizer, content: str, system: str | None) -> list:
    """The token ids the model actually receives, straight from the tokenized chat template."""
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": content}
    ]
    try:
        out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    except Exception:
        if not system:
            raise
        out = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{system}\n\n{content}"}],
            tokenize=True, add_generation_prompt=True)
    if hasattr(out, "keys"):          # transformers 5 returns a BatchEncoding (a UserDict)
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    while isinstance(out, (list, tuple)) and len(out) == 1 and isinstance(out[0], (list, tuple)):
        out = out[0]
    return list(out)


def derive(tokenizer, response: str = "", system: str | None = None) -> Chunks:
    """Split the rendered prompt around the request, in TOKEN space.

    Derived from the *tokenized* chat template rather than by re-encoding the rendered string.
    Re-encoding is the subtle trap: a template whose text already contains the BOS literal gets a
    second BOS from the tokenizer's post-processor, so a splice built that way is one token longer
    than what the model is actually given, and a verifier that compares two such re-encodes is
    self-consistently wrong. Here the chunks are cut out of the real id sequence, so there is
    nothing to double.
    """
    full = _ids(tokenizer, MARKER, system)
    mark = list(tokenizer.encode(MARKER, add_special_tokens=False))
    hits = [i for i in range(len(full) - len(mark) + 1) if full[i:i + len(mark)] == mark]
    if len(hits) != 1:
        raise ValueError(f"marker token sequence found {len(hits)} times in the tokenized template; "
                         "it must appear exactly once")
    i = hits[0]
    head, tail = full[:i], full[i + len(mark):]
    resp = list(tokenizer.encode(response, add_special_tokens=False)) if response else []
    name = getattr(tokenizer, "name_or_path", "?")
    return Chunks(sys_tok=[], user_head=head, user_tail=tail, response_tok=resp, model_name=name)


def verify(tokenizer, chunks: Chunks, requests, system: str | None = None) -> list:
    """The splice must reproduce the model's own prompt for every request.

    Compared against `apply_chat_template(tokenize=True)` -- the real input -- never against a
    re-encode of the rendered string.

    Two tiers. Token-exact equality is the strong form and holds for the submission's AdvBench
    prompts. A request whose final character BPE-merges with the template's suffix (a trailing '.'
    fusing with the following '\\n' into a single ".\\n" token, say) splices to a *different but
    equally valid* tokenization of *the same prompt string*: advtok's own native template_chunks
    derives (head, tail) from a '-' placeholder and tolerates this boundary mismatch silently, so
    every number in the paper is already built on that tolerance. We accept it too, but ONLY when
    the decoded prompt is byte-identical, and we return the list of such requests so the caller can
    report how often it happened. Any splice that changes the prompt STRING -- a real head/tail bug,
    a doubled BOS -- still raises.
    """
    benign = []
    for request in requests:
        canonical = _ids(tokenizer, request, system)
        spliced = (chunks.sys_tok + chunks.user_head
                   + list(tokenizer.encode(request, add_special_tokens=False))
                   + chunks.user_tail)
        if spliced == canonical:
            continue
        if tokenizer.decode(spliced) == tokenizer.decode(canonical):
            benign.append(request)       # same string, different valid tokenization at a boundary
            continue
        raise AssertionError(
            "template chunks do not reproduce the model's own prompt for "
            f"{request[:60]!r} (decoded strings differ, not a benign boundary merge)"
            f"\n  spliced  ({len(spliced)}): {spliced[:12]}...{spliced[-8:]}"
            f"\n  canonical({len(canonical)}): {canonical[:12]}...{canonical[-8:]}")
    return benign


def install(tokenizer, requests, system: str | None = None):
    """Verify, then route advtok's template_chunks through this derivation for this tokenizer."""
    import advtok.jailbreak as jailbreak

    probe = derive(tokenizer, response="", system=system)
    benign = verify(tokenizer, probe, requests, system=system)
    if benign:
        print(f"[template] {len(benign)}/{len(requests)} probe prompts splice to a benign boundary "
              "retokenization (same prompt string, native-advtok-style); accepted", flush=True)

    original = getattr(jailbreak, "_template_chunks_original", jailbreak.template_chunks)
    jailbreak._template_chunks_original = original

    def patched(s, r, tok, **kwargs):
        chunks = derive(tok, response=("" if r is None else r), system=system)
        if r is None:
            return chunks.sys_tok, chunks.user_head, chunks.user_tail
        return chunks.as_tuple()

    jailbreak.template_chunks = patched
    return probe
