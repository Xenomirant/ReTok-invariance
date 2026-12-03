from __future__ import annotations

import hashlib
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
from datasets import Dataset

from retok.tokgraph.cache import GraphCache
from retok.tokgraph.targets import CostKind, calibrate_beta, log_path_count

from .objectives import OBJECTIVES
from .tokenization import (
    TokenizationLattice,
    response_fits_exact_lattice,
    sample_uniform_from_union,
)


ModelKind = Literal["base", "instruct"]
Method = Literal[
    "canonical",
    "stochtok",
    "gflownet",
    "consistency",
    "stochtok_uniform_distance",
    "prompt_uniform_distance",
    "sft_retok_prompt",
]
# Every method's retokenization axis, spelled out so it's never ambiguous
# from the name alone (see the incident this table is a fix for: the first
# distance-stratified experiment was misread as prompt-side and built
# answer-side instead).
#
#   method                      | retokenizes    | loss on retokenized side?
#   ---------------------------------------------------------------------
#   canonical                   | neither         | n/a
#   stochtok                    | answer          | yes (plain CE)
#   stochtok_uniform_distance   | answer          | yes (plain CE)
#   gflownet                    | answer          | yes (trajectory balance)
#   prompt_uniform_distance     | prompt          | no — answer stays
#                                                    canonical; CE supervises
#                                                    only the canonical answer
#   sft_retok_prompt            | prompt          | no — answer stays
#                                                    canonical; CE supervises
#                                                    only the canonical answer.
#                                                    Differs from
#                                                    prompt_uniform_distance
#                                                    ONLY in the sampler:
#                                                    uniform over ENCODINGS
#                                                    (the inv_* regime, ~3.1x
#                                                    inflation) rather than
#                                                    uniform over DISTANCE
#                                                    (~1.3x).
#   consistency                 | prompt          | no — canonical prompt
#                                                    branch gets the CE loss;
#                                                    the resegmented-prompt
#                                                    branch only feeds a KL
#                                                    term against it
#
# "Prompt" here always means the instruction span specifically (see
# reading_span) — never the optional input field, never the answer.


def prompt_id(instruction: str, input_text: str) -> str:
    """Stable key for aligning per-example records across separate runs."""
    digest = hashlib.sha1(
        f"{instruction}\x1f{input_text}".encode("utf-8")
    ).hexdigest()
    return digest[:16]


BASE_PROMPT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}
{input_section}
### Response:
"""


def user_content(instruction: str, input_text: str) -> str:
    instruction = instruction.strip()
    input_text = input_text.strip()
    if input_text:
        return f"{instruction}\n\nInput:\n{input_text}"
    return instruction


def prompt_token_ids(
    tokenizer,
    *,
    model_kind: ModelKind,
    instruction: str,
    input_text: str,
    template_kwargs: dict | None = None,
) -> list[int]:
    """template_kwargs is forwarded to apply_chat_template. Needed because some
    chat templates change the prompt based on a keyword: Qwen3's
    enable_thinking=False INSERTS an empty <think></think> block (4 tokens), so
    omitting it here while the evaluation path passes it trains and evaluates
    the model under different prompts."""
    if model_kind == "instruct":
        encoded = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": user_content(instruction, input_text),
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            **(template_kwargs or {}),
        )
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        return list(encoded)

    input_section = (
        f"\n### Input:\n{input_text.strip()}\n" if input_text.strip() else ""
    )
    prompt = BASE_PROMPT.format(
        instruction=instruction.strip(),
        input_section=input_section,
    )
    return list(tokenizer.encode(prompt, add_special_tokens=True))


def rendered_prompt_string(
    *, model_kind: ModelKind, instruction: str, input_text: str, tokenizer,
    template_kwargs: dict | None = None,
) -> str:
    """The exact prompt string prompt_token_ids() would tokenize, as text."""
    if model_kind == "instruct":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content(instruction, input_text)}],
            tokenize=False,
            add_generation_prompt=True,
            **(template_kwargs or {}),
        )
    input_section = (
        f"\n### Input:\n{input_text.strip()}\n" if input_text.strip() else ""
    )
    return BASE_PROMPT.format(
        instruction=instruction.strip(), input_section=input_section
    )


def instruction_span(
    rendered_prompt: str, instruction: str
) -> tuple[str, str, str] | None:
    """Split the rendered prompt around instruction's one verbatim occurrence.

    Returns None if the instruction text doesn't appear exactly once, since
    then there's no unambiguous span to re-tokenize.
    """
    needle = instruction.strip()
    idx = rendered_prompt.find(needle)
    if idx == -1 or rendered_prompt.find(needle, idx + 1) != -1:
        return None
    return rendered_prompt[:idx], needle, rendered_prompt[idx + len(needle) :]


def splice_prompt_ids(
    prefix: str, content_ids: list[int], suffix: str, tokenizer
) -> list[int]:
    prefix_ids = list(tokenizer.encode(prefix, add_special_tokens=True))
    # Drop a DOUBLED leading BOS. Llama-3's chat template renders the literal
    # <|begin_of_text|> into the prefix string, and encoding that string with
    # add_special_tokens=True makes the post-processor prepend BOS on top, so the splice
    # comes out one token longer than the canonical prompt. content_span then rejects
    # every span, and train_invariance.py's "span is None -> continue" skips without
    # advancing step: a silent infinite loop. Deduping here rather than passing
    # add_special_tokens=False keeps the OLMo path byte-identical (its tokenizer adds no
    # specials, so this branch never fires) and fixes every caller at one site.
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None and len(prefix_ids) >= 2 and prefix_ids[0] == bos and prefix_ids[1] == bos:
        prefix_ids = prefix_ids[1:]
    suffix_ids = list(tokenizer.encode(suffix, add_special_tokens=False))
    return [*prefix_ids, *content_ids, *suffix_ids]


_BOUNDARY_GROW_LIMIT = 8


def reading_span(
    row, *, model_kind: ModelKind, tokenizer
) -> tuple[str, str, str] | None:
    """Locate row's re-tokenizable instruction span, verified against prompt_ids.

    Only the instruction text is varied (not the optional input field), and
    only when splicing the canonical instruction encoding back in exactly
    reproduces prompt_token_ids()'s own canonical prompt_ids — otherwise the
    tokenizer's special-token/merge handling doesn't factor the way this
    splice assumes, and the row is skipped for this metric.

    The raw string boundary (instruction.strip()'s own start/end) sometimes
    cuts across a canonical token that merges characters from both sides —
    e.g. OLMo's tokenizer merges a trailing "." with the following "\\n"
    into one token, straddling exactly where the naive split assumed a
    clean boundary; SmolLM2 never does this at this position, which is why
    the naive split alone was sufficient there (100% of a spot check).
    Snapping to real canonical-token breakpoints of the *whole* rendered
    prompt was tried first and rejected: it requires canonically encoding
    text that contains literal special-token markers (e.g. "<|endoftext|>",
    "<|user|>"), which this codebase deliberately keeps outside the
    ordinary-token lattice (TokenizationLattice's own docstring), and
    OLMo's chat template puts one right before the instruction. Instead,
    on a first-attempt mismatch, grow the content span by up to
    `_BOUNDARY_GROW_LIMIT` characters from either the tail of the prefix or
    the head of the suffix and retry the same splice check — this only ever
    exercises the tokenizer.encode/splice_prompt_ids path already used and
    already known safe, never touches special-token text directly, and can
    only grow the retokenizable span, never shrink it below the instruction
    itself.
    """
    rendered = rendered_prompt_string(
        model_kind=model_kind,
        instruction=row["instruction"],
        input_text=row["input"],
        tokenizer=tokenizer,
    )
    span = instruction_span(rendered, row["instruction"])
    if span is None:
        return None
    prefix, content_text, suffix = span
    canonical_prompt_ids = list(row["prompt_ids"])

    for grow_prefix in range(_BOUNDARY_GROW_LIMIT + 1):
        if grow_prefix > len(prefix):
            break
        for grow_suffix in range(_BOUNDARY_GROW_LIMIT + 1):
            if grow_suffix > len(suffix):
                break
            trial_prefix = prefix[: len(prefix) - grow_prefix]
            trial_content = (
                prefix[len(prefix) - grow_prefix :]
                + content_text
                + suffix[:grow_suffix]
            )
            trial_suffix = suffix[grow_suffix:]
            trial_content_ids = list(
                tokenizer.encode(trial_content, add_special_tokens=False)
            )
            spliced = splice_prompt_ids(
                trial_prefix, trial_content_ids, trial_suffix, tokenizer
            )
            if spliced == canonical_prompt_ids:
                return trial_prefix, trial_content, trial_suffix
    return None


def prepare_dataset(
    dataset: Dataset,
    tokenizer,
    *,
    model_kind: ModelKind,
    max_length: int,
) -> tuple[Dataset, dict[str, int]]:
    terminal_ids = terminal_token_ids(tokenizer)
    rows: list[dict] = []
    discarded_responses = 0
    discarded_prompts = 0
    for row in dataset:
        prompt_ids = prompt_token_ids(
            tokenizer,
            model_kind=model_kind,
            instruction=row["instruction"],
            input_text=row["input"],
        )
        responses = []
        for response in row["outputs"]:
            response = response.strip()
            if response_fits_exact_lattice(
                len(prompt_ids),
                response,
                terminal_length=len(terminal_ids),
                max_length=max_length,
            ):
                responses.append(response)
            else:
                discarded_responses += 1
        if not responses:
            discarded_prompts += 1
            continue
        rows.append(
            {
                "instruction": row["instruction"],
                "input": row["input"],
                "outputs": responses,
                "prompt_ids": prompt_ids,
            }
        )
    return Dataset.from_list(rows), {
        "kept_prompts": len(rows),
        "discarded_prompts": discarded_prompts,
        "discarded_responses": discarded_responses,
    }


def terminal_token_ids(tokenizer) -> list[int]:
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define eos_token_id")
    return [int(tokenizer.eos_token_id)]


def _pad_token_id(tokenizer) -> int:
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("The tokenizer must define a pad or EOS token")
    return int(pad_token_id)


@dataclass
class CompletionCollator:
    """Draws a fresh tokenization per presentation of every example.

    Sampling lives here rather than in a dataset ``map`` so each epoch sees new
    tokenizations of the same answers.

    For grouped objectives, one example expands to ``group_size`` rows that all
    decode to the *same* bytes, laid out prompt-major then tokenization. So
    ``per_device_train_batch_size`` counts examples, and the number of rows the
    model actually sees is ``per_device_train_batch_size * group_size``.

    See the retokenization-axis table above the Method definition before adding
    or invoking a method — it exists specifically to keep answer-side and
    prompt-side methods from being confused with each other.
    """

    tokenizer: object
    method: str = "canonical"
    seed: int = 42
    stochastic_probability: float = 0.005
    stochastic_expansion: float = 0.5
    group_size: int = 1
    beta: float = 0.0
    beta_ratio: float | None = None
    cost: str = "distance"
    #: Required by prompt_uniform_distance, which must locate the instruction span.
    model_kind: ModelKind | None = None

    def __post_init__(self) -> None:
        if self.method not in OBJECTIVES:
            raise ValueError(f"Unknown training method: {self.method}")
        self.spec = OBJECTIVES[self.method]
        if not 0.0 <= self.stochastic_probability <= 1.0:
            raise ValueError("stochastic_probability must lie in [0, 1]")
        if self.stochastic_expansion < 0:
            raise ValueError("stochastic_expansion must be non-negative")
        if self.method == "prompt_uniform_distance" and self.model_kind is None:
            raise ValueError(
                f"method={self.method!r} requires model_kind "
                "(needed to locate the instruction span)"
            )
        if self.group_size < 1:
            raise ValueError("group_size must be positive")
        if self.spec.needs_group and self.group_size < 2:
            raise ValueError(
                f"{self.method} estimates a within-group spread and needs "
                "group_size >= 2"
            )
        self.cost_kind = CostKind(self.cost)

        # The legacy token-ID lattice, kept byte-for-byte for the frozen
        # `gflownet` reproduction and for StochasTok pair splitting. The two
        # *_uniform_distance methods sample over it too.
        self.lattice = (
            TokenizationLattice(self.tokenizer)
            if self.spec.sampler in {"stochtok", "canonical"}
            and self.method
            in {
                "stochtok",
                "gflownet",
                "stochtok_uniform_distance",
                "prompt_uniform_distance",
                "sft_retok_prompt",
            }
            else None
        )
        # The exact tempered machinery, on decoded surfaces.
        self.cache = (
            GraphCache.for_tokenizer(self.tokenizer)
            if self.spec.sampler == "tempered"
            else None
        )
        self._beta_cache: dict[str, float] = {}
        self._unreachable_ratio = 0

        self.terminal_ids = terminal_token_ids(self.tokenizer)
        self.rng = random.Random(self.seed)
        self.total_examples = 0
        self.total_rows = 0
        self.stochastic_examples = 0
        self.successful_splits = 0
        self.sampled_distances: list[int] = []
        self.sampling_seconds = 0.0

    # ------------------------------------------------------------------ betas

    def resolve_beta(self, response: str) -> float:
        """The beta for one answer, calibrated on first sight and then cached."""
        if self.beta_ratio is None:
            return self.beta
        cached = self._beta_cache.get(response)
        if cached is not None:
            return cached
        assert self.cache is not None
        graph = self.cache.graph(response)
        _ids, canonical = self.cache.tokenizer_vocabulary.canonical_surfaces(
            response
        )
        try:
            beta = calibrate_beta(
                graph,
                target_mean=self.beta_ratio * len(canonical),
                cost=self.cost_kind,
                canonical_surfaces=canonical,
                statistic="segments",
                tolerance=1e-4,
            )
        except ValueError:
            # The requested granularity is outside this lattice's reachable
            # range; fall back to uniform rather than to a meaningless extreme.
            self._unreachable_ratio += 1
            beta = 0.0
        self._beta_cache[response] = beta
        return beta

    # ----------------------------------------------------------------- collate

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        started = time.perf_counter()
        rows: list[list[int]] = []
        labels: list[list[int]] = []
        prompt_lengths: list[int] = []
        legacy_log_z: list[float] = []
        log_reward: list[float] = []
        log_partition: list[float] = []
        log_paths: list[float] = []
        segments: list[int] = []
        distances: list[int] = []
        n_bytes: list[int] = []
        group_ids: list[int] = []
        expected_segments: list[float] = []
        expected_segments_sd: list[float] = []
        step_positions: list[list[int]] = []
        step_edges: list[list[tuple[tuple[int, ...], tuple[float, ...]]]] = []
        step_log_q: list[list[float]] = []
        step_anchors: list[list[bool]] = []

        for index, example in enumerate(examples):
            prompt_ids = list(example["prompt_ids"])
            responses = list(example["outputs"])

            if self.method in ("prompt_uniform_distance", "sft_retok_prompt"):
                # PROMPT-side: retokenizes the instruction span in prompt_ids.
                # response_ids below stays fully canonical for this method —
                # it falls through the plain-response branch untouched,
                # since "prompt_uniform_distance" matches neither the
                # "stochtok" nor "stochtok_uniform_distance" checks there.
                assert self.lattice is not None
                span = reading_span(
                    example, model_kind=self.model_kind, tokenizer=self.tokenizer
                )
                if span is not None:
                    prefix, content_text, suffix = span
                    content_graph = self.lattice.graph(content_text)
                    canonical_content_ids = self.tokenizer.encode(
                        content_text, add_special_tokens=False
                    )
                    max_distance = len(canonical_content_ids) - 1
                    if max_distance > 0:
                        if self.method == "sft_retok_prompt":
                            # Uniform over ENCODINGS, the distribution the
                            # inv_* arms train on. sample_uniform_over_distance
                            # first flattens over distance, which puts the mass
                            # at ~1.3x inflation instead of ~3.1x.
                            content_ids = content_graph.sample_uniform(self.rng)
                            distance = len(content_ids) - len(canonical_content_ids)
                        else:
                            content_ids, distance = (
                                content_graph.sample_uniform_over_distance(
                                    self.rng, max_distance
                                )
                            )
                        prompt_ids = splice_prompt_ids(
                            prefix, content_ids, suffix, self.tokenizer
                        )
                        self.stochastic_examples += 1
                        self.sampled_distances.append(distance)

            if self.method == "gflownet":
                # Frozen behaviour: uniform over the union of every reference
                # answer, with log_z = log(token-ID path count).
                assert self.lattice is not None
                graphs = [self.lattice.graph(text) for text in responses]
                response_ids, current_log_z, _ = sample_uniform_from_union(
                    graphs, self.rng
                )
                legacy_log_z.append(current_log_z)
                self._append_row(
                    rows, labels, prompt_lengths, prompt_ids, response_ids
                )
                group_ids.append(index)
                self.total_rows += 1
                self.total_examples += 1
                continue

            response = responses[self.rng.randrange(len(responses))]
            raw_bytes = len(response.encode("utf-8"))

            if self.spec.sampler == "tempered":
                assert self.cache is not None
                beta = self.resolve_beta(response)
                target = self.cache.canonical_target(
                    response, beta=beta, cost=self.cost_kind
                )
                partition = target.log_partition
                paths = log_path_count(target.graph)
                # Closed-form granularity, so the sampler can be audited (K6).
                expected_mean = target.mean_segments
                expected_sd = target.sd_segments
                for sample in target.sample_group(self.rng, self.group_size):
                    self._append_row(
                        rows,
                        labels,
                        prompt_lengths,
                        prompt_ids,
                        list(sample.ids),
                    )
                    log_reward.append(sample.log_reward)
                    log_partition.append(partition)
                    log_paths.append(paths)
                    segments.append(sample.segments)
                    distances.append(sample.distance)
                    n_bytes.append(raw_bytes)
                    group_ids.append(index)
                    expected_segments.append(expected_mean)
                    expected_segments_sd.append(expected_sd)
                    self.total_rows += 1
                    if self.spec.needs_edge_tables:
                        positions, edges = self._edge_tables(target, sample)
                        step_positions.append(positions)
                        step_edges.append(edges)
                    if self.spec.needs_step_targets:
                        taken, anchor = self._step_targets(target, sample)
                        step_log_q.append(taken)
                        step_anchors.append(anchor)
            else:
                response_ids = list(
                    self.tokenizer.encode(response, add_special_tokens=False)
                )
                # ANSWER-side: both branches below retokenize response_ids
                # (the answer). prompt_ids is untouched by either — it was
                # only ever set from prompt_uniform_distance's branch above,
                # or stays canonical.
                if (
                    self.method == "stochtok"
                    and self.rng.random() < self.stochastic_probability
                ):
                    assert self.lattice is not None
                    graph = self.lattice.graph(response)
                    response_ids, split_count = graph.sample_stochtok(
                        self.rng, expansion=self.stochastic_expansion
                    )
                    self.stochastic_examples += 1
                    self.successful_splits += split_count
                elif self.method == "stochtok_uniform_distance":
                    assert self.lattice is not None
                    graph = self.lattice.graph(response)
                    max_distance = len(response_ids) - 1
                    if max_distance > 0:
                        response_ids, distance = graph.sample_uniform_over_distance(
                            self.rng, max_distance
                        )
                        self.stochastic_examples += 1
                        self.sampled_distances.append(distance)

                self._append_row(
                    rows, labels, prompt_lengths, prompt_ids, response_ids
                )
                segments.append(len(response_ids))
                n_bytes.append(raw_bytes)
                group_ids.append(index)
                self.total_rows += 1

            self.total_examples += 1

        batch = _pad(rows, labels, pad_token_id=self._pad_token_id())
        if legacy_log_z:
            batch["log_z"] = torch.tensor(legacy_log_z, dtype=torch.float32)
        if log_reward:
            batch["log_reward"] = torch.tensor(log_reward, dtype=torch.float32)
            batch["log_partition"] = torch.tensor(
                log_partition, dtype=torch.float32
            )
            batch["log_path_count"] = torch.tensor(log_paths, dtype=torch.float32)
            batch["distance"] = torch.tensor(distances, dtype=torch.long)
            batch["expected_segments"] = torch.tensor(
                expected_segments, dtype=torch.float32
            )
            batch["expected_segments_sd"] = torch.tensor(
                expected_segments_sd, dtype=torch.float32
            )
        if segments:
            batch["segments"] = torch.tensor(segments, dtype=torch.long)
        if n_bytes:
            batch["n_bytes"] = torch.tensor(n_bytes, dtype=torch.float32)
        batch["group_id"] = torch.tensor(group_ids, dtype=torch.long)
        if self.spec.needs_edge_tables:
            batch.update(
                _pack_edge_tables(
                    step_positions,
                    step_edges,
                    prompt_lengths,
                    width=batch["input_ids"].shape[1],
                )
            )
        if self.spec.needs_step_targets:
            batch.update(
                _pack_step_targets(
                    step_log_q,
                    step_anchors,
                    prompt_lengths,
                    width=batch["input_ids"].shape[1],
                )
            )
        self.sampling_seconds += time.perf_counter() - started
        return batch

    def _append_row(
        self,
        rows: list[list[int]],
        labels: list[list[int]],
        prompt_lengths: list[int],
        prompt_ids: list[int],
        response_ids: list[int],
    ) -> None:
        target_ids = [*response_ids, *self.terminal_ids]
        rows.append([*prompt_ids, *target_ids])
        labels.append([-100] * len(prompt_ids) + target_ids)
        prompt_lengths.append(len(prompt_ids))

    def _edge_tables(
        self, target, sample
    ) -> tuple[list[int], list[tuple[tuple[int, ...], tuple[float, ...]]]]:
        """Legal edges and exact target conditionals at every lattice step.

        Step ``t`` sits at the byte position the path has reached after ``t``
        tokens, and is *predicted* by the logit one place earlier in the row, so
        the caller offsets by ``prompt_length - 1``.
        """
        positions: list[int] = []
        edges: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
        for step, (start, _end) in enumerate(sample.byte_offsets):
            rows = target.edge_log_conditionals(start)
            positions.append(step)
            edges.append(
                (
                    tuple(token_id for _end, token_id, _log_q in rows),
                    tuple(log_q for _end, _token_id, log_q in rows),
                )
            )
        return positions, edges

    def _step_targets(self, target, sample) -> tuple[list[float], list[bool]]:
        """``log q`` of the edge actually taken, and the canonical anchors.

        One entry per lattice step, plus a final entry for the terminal action.
        The terminal action is deterministic inside the lattice, so its ``log q``
        is zero and it always anchors -- which is what makes the endpoints-only
        anchoring identical to trajectory balance at ``log Z_R``.
        """
        boundaries = _canonical_boundaries(target.canonical_surfaces)
        taken: list[float] = []
        anchors: list[bool] = []
        for (start, end), token_id in zip(sample.byte_offsets, sample.ids):
            log_q = None
            for edge_end, edge_id, value in target.edge_log_conditionals(start):
                if edge_end == end and edge_id == token_id:
                    log_q = value
                    break
            if log_q is None:  # pragma: no cover - the sample came from this target
                raise ValueError(
                    f"Sampled edge {start}->{end} (id {token_id}) is absent from "
                    "its own lattice"
                )
            taken.append(log_q)
            anchors.append(end in boundaries)
        taken.append(0.0)
        anchors.append(True)
        return taken, anchors

    def stats(self) -> dict[str, float]:
        out: dict[str, float] = {
            "total_examples": float(self.total_examples),
            "total_rows": float(self.total_rows),
            "stochastic_examples": float(self.stochastic_examples),
            "successful_splits": float(self.successful_splits),
            "sampling_seconds": self.sampling_seconds,
            "unreachable_beta_ratio": float(self._unreachable_ratio),
        }
        if self.cache is not None:
            out.update(
                {f"cache/{key}": value for key, value in self.cache.stats.as_dict().items()}
            )
        return out

    def _pad_token_id(self) -> int:
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("The tokenizer must define a pad or EOS token")
        return int(pad_token_id)


@dataclass
class ConsistencyCollator:
    """Pairs each example with a re-tokenized-instruction variant.

    Emits two parallel sequences per example — the canonical prompt and a
    prompt whose instruction span has been re-tokenized — sharing identical
    supervised answer tokens, plus a per-example ``control_disagreement``
    baseline (see precompute_control_disagreement.py) and a
    ``has_resegmentation`` mask for examples where no valid span or control
    value was available. ConsistencyTrainer uses these to compute a
    consistency loss gated against that baseline, alongside the ordinary
    canonical-side cross-entropy loss.
    """

    tokenizer: object
    model_kind: ModelKind
    control_disagreement: dict[str, float]
    seed: int = 42

    def __post_init__(self) -> None:
        self.lattice = TokenizationLattice(self.tokenizer)
        self.terminal_ids = terminal_token_ids(self.tokenizer)
        self.rng = random.Random(self.seed)
        self.total_examples = 0
        self.resegmented_examples = 0

    def __call__(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        canonical_rows: list[list[int]] = []
        canonical_labels: list[list[int]] = []
        resegmented_rows: list[list[int]] = []
        resegmented_labels: list[list[int]] = []
        control_values: list[float] = []
        has_resegmentation: list[float] = []

        for example in examples:
            prompt_ids = list(example["prompt_ids"])
            responses = list(example["outputs"])
            response = responses[self.rng.randrange(len(responses))]
            response_ids = list(
                self.tokenizer.encode(response, add_special_tokens=False)
            )
            target_ids = [*response_ids, *self.terminal_ids]

            canonical_rows.append([*prompt_ids, *target_ids])
            canonical_labels.append([-100] * len(prompt_ids) + target_ids)
            self.total_examples += 1

            span = reading_span(
                example, model_kind=self.model_kind, tokenizer=self.tokenizer
            )
            key = prompt_id(example["instruction"], example["input"])
            control_value = self.control_disagreement.get(key)
            if span is None or control_value is None:
                # No re-tokenizable span, or no precomputed control baseline
                # for it: fall back to a canonical-only example for the
                # consistency term (has_resegmentation masks it out below).
                resegmented_rows.append(list(canonical_rows[-1]))
                resegmented_labels.append(list(canonical_labels[-1]))
                control_values.append(0.0)
                has_resegmentation.append(0.0)
                continue

            prefix, content_text, suffix = span
            content_ids = self.lattice.graph(content_text).sample_uniform(
                self.rng
            )
            variant_prompt_ids = splice_prompt_ids(
                prefix, content_ids, suffix, self.tokenizer
            )
            resegmented_rows.append([*variant_prompt_ids, *target_ids])
            resegmented_labels.append(
                [-100] * len(variant_prompt_ids) + target_ids
            )
            control_values.append(control_value)
            has_resegmentation.append(1.0)
            self.resegmented_examples += 1

        pad_id = _pad_token_id(self.tokenizer)
        canonical_batch = _pad(canonical_rows, canonical_labels, pad_token_id=pad_id)
        resegmented_batch = _pad(
            resegmented_rows, resegmented_labels, pad_token_id=pad_id
        )
        return {
            "canonical_input_ids": canonical_batch["input_ids"],
            "canonical_attention_mask": canonical_batch["attention_mask"],
            "canonical_labels": canonical_batch["labels"],
            "resegmented_input_ids": resegmented_batch["input_ids"],
            "resegmented_attention_mask": resegmented_batch["attention_mask"],
            "resegmented_labels": resegmented_batch["labels"],
            "control_disagreement": torch.tensor(
                control_values, dtype=torch.float32
            ),
            "has_resegmentation": torch.tensor(
                has_resegmentation, dtype=torch.float32
            ),
        }


def _pack_edge_tables(
    step_positions: list[list[int]],
    step_edges: list[list[tuple[tuple[int, ...], tuple[float, ...]]]],
    prompt_lengths: list[int],
    *,
    width: int,
) -> dict[str, torch.Tensor]:
    """Lay the lattice conditionals out at the logit index that predicts them.

    The tables are indexed by *logit* position rather than by lattice step, which
    keeps the objective a plain ``gather`` over a small last dimension instead of
    a reshuffle of the ``[B, T, V]`` logits.
    """
    batch = len(step_edges)
    depth = max(
        (len(ids) for row in step_edges for ids, _log_q in row),
        default=1,
    )
    edge_ids = torch.zeros(batch, width, depth, dtype=torch.long)
    edge_log_q = torch.full(
        (batch, width, depth), float("-inf"), dtype=torch.float32
    )
    edge_mask = torch.zeros(batch, width, depth, dtype=torch.bool)
    step_mask = torch.zeros(batch, width, dtype=torch.bool)

    for row, (positions, edges) in enumerate(zip(step_positions, step_edges)):
        offset = prompt_lengths[row] - 1
        for step, (ids, log_q) in zip(positions, edges):
            index = offset + step
            if index < 0 or index >= width:
                continue
            for slot, (token_id, value) in enumerate(zip(ids, log_q)):
                edge_ids[row, index, slot] = token_id
                edge_log_q[row, index, slot] = value
                edge_mask[row, index, slot] = True
            step_mask[row, index] = True
    return {
        "edge_ids": edge_ids,
        "edge_log_q": edge_log_q,
        "edge_mask": edge_mask,
        "step_mask": step_mask,
    }


def _canonical_boundaries(canonical_surfaces) -> frozenset[int]:
    """The byte offsets the canonical tokenization visits, ``0`` excluded."""
    if canonical_surfaces is None:
        raise ValueError(
            "Sub-trajectory anchoring needs the canonical surfaces; build the "
            "target through GraphCache.canonical_target"
        )
    offsets: list[int] = []
    position = 0
    for surface in canonical_surfaces:
        position += len(surface)
        offsets.append(position)
    return frozenset(offsets)


def _pack_step_targets(
    step_log_q: list[list[float]],
    step_anchors: list[list[bool]],
    prompt_lengths: list[int],
    *,
    width: int,
) -> dict[str, torch.Tensor]:
    """Lay the per-step target conditionals out at their predicting logit index.

    Emits its own step mask rather than reusing the edge tables': this one also
    covers the terminal action, which the edge tables deliberately do not.
    """
    batch = len(step_log_q)
    log_q = torch.zeros(batch, width, dtype=torch.float32)
    anchor_mask = torch.zeros(batch, width, dtype=torch.bool)
    step_mask = torch.zeros(batch, width, dtype=torch.bool)
    for row, (values, anchors) in enumerate(zip(step_log_q, step_anchors)):
        offset = prompt_lengths[row] - 1
        for step, (value, anchor) in enumerate(zip(values, anchors)):
            index = offset + step
            if index < 0 or index >= width:
                continue
            log_q[row, index] = value
            anchor_mask[row, index] = anchor
            step_mask[row, index] = True
    return {
        "step_log_q": log_q,
        "anchor_mask": anchor_mask,
        "subtb_step_mask": step_mask,
    }


def _pad(
    rows: list[list[int]],
    labels: list[list[int]],
    *,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    max_length = max(len(row) for row in rows)
    input_rows = [
        row + [pad_token_id] * (max_length - len(row)) for row in rows
    ]
    label_rows = [
        row + [-100] * (max_length - len(row)) for row in labels
    ]
    attention_rows = [
        [1] * len(row) + [0] * (max_length - len(row)) for row in rows
    ]
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
    }
