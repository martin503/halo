#!/usr/bin/env python
"""Per-message loss weights on the VLM path. On Inkling-2-Mini's processor an assistant message weighted 0 stays in the
row token for token and trains none of its segments, while every other turn keeps the labels it trains unweighted: its
reasoning, its bash call and the end of sampling. The row map refuses a weight other than the integer 0 or 1, one off
an assistant message and a row that trains nothing; the text path and the offline VLM bake refuse any weight. A span's
place is read off the rendered text: a template rewriting an earlier turn raises, as does a span holding a weight-0
and a trained message, and a processor's image expansion outside the spans keeps each span paired with its message."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from halo.data.chat_render import render_conversation
from halo.data.collators.vlm import VLMDataCollator
from halo.data.completion_spans import (
    PADDED_SPAN_POLICY,
    SpanBounds,
    mask_spans_within_ranges,
    resolve_completion_spans,
)
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_vlm_row
from halo.data.vlm_render import render_vlm_text, resolve_unweighted_ranges
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from tests.common.models import INKLING_2_MINI, PINNED_REVISIONS
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_config, load_cached_generation_config, load_cached_processor
from tests.common.trained_spans import trained_pieces

BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a command.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
    },
}
# (reasoning, command) of each calling turn; the last turn answers.
CALLS = [
    ("List the files.", "ls"),
    ("Read the test.", "cat test_a.py"),
    ("Run it.", "pytest -q"),
    ("Fix f.", "sed -i s/1/2/ a.py"),
]
# One weight per assistant message, None for none: the first and the third weigh 0, the fourth carries an explicit 1.
WEIGHTS = (0, None, 0, 1, None)
START, ASSISTANT, USER, IMAGE, CLOSER, EOS = 9, 10, 11, 12, 7, 8
SEGMENTED = SpanBounds(turn_opener=START, segment_closer=CLOSER)


def _calling_turn(reasoning: str, command: str) -> str:
    """A calling turn as Inkling 2's template writes it: the reasoning, the call, the end of sampling."""
    call = json.dumps({"name": "bash", "args": {"command": command}}, separators=(",", ":"))
    return (
        f"<|message_model|><|content_thinking|>{reasoning}<|end_message|><|message_model|>bash"
        f"<|content_invoke_tool_json|>{call}<|end_message|><|content_model_end_sampling|>"
    )


TURNS = [
    *(_calling_turn(reasoning, command) for reasoning, command in CALLS),
    "<|message_model|><|content_thinking|>Done.<|end_message|><|message_model|><|content_text|>Fixed.<|end_message|>"
    "<|content_model_end_sampling|>",
]


def _image(seed: int, height: int, width: int) -> Image.Image:
    return Image.fromarray(np.random.RandomState(seed).randint(0, 255, (height, width, 3), dtype=np.uint8))


def _conversation(weights) -> list[dict]:
    """System, a user turn with an image, four bash calls each answered by a tool, two of the answers images, then the
    final answer."""
    replies = [
        [{"type": "image", "image": _image(1, 80, 80)}],
        "def test_a(): assert f() == 2",
        [{"type": "image", "image": _image(2, 120, 40)}, {"type": "text", "text": "1 failed"}],
        "ok",
    ]
    turns = [
        {"role": "system", "content": "You are a coding agent."},
        {
            "role": "user",
            "content": [{"type": "image", "image": _image(0, 64, 96)}, {"type": "text", "text": "Fix it."}],
        },
    ]
    for (reasoning, command), reply in zip(CALLS, replies, strict=True):
        call = {"type": "function", "function": {"name": "bash", "arguments": {"command": command}}}
        turns.append({"role": "assistant", "content": "", "reasoning_content": reasoning, "tool_calls": [call]})
        turns.append({"role": "tool", "name": "bash", "content": reply})
    turns.append({"role": "assistant", "content": "Fixed.", "reasoning_content": "Done."})
    assistant = [turn for turn in turns if turn["role"] == "assistant"]
    for turn, weight in zip(assistant, weights, strict=True):
        if weight is not None:
            turn["weight"] = weight
    return turns


def _row(conversation) -> dict:
    history, images = build_vlm_history(conversation)
    return {"history": history, "images": images, "tools_json": json.dumps([BASH]), "reasoning_effort": None}


def _inkling_collator(*, completions_only: bool = True) -> VLMDataCollator:
    revision = PINNED_REVISIONS[INKLING_2_MINI]
    processor = load_cached_processor(INKLING_2_MINI, revision=revision)
    return VLMDataCollator(
        processor,
        processor.tokenizer,
        4096,
        train_on_completions_only=completions_only,
        response_prompt_template="<|message_model|>" if completions_only else None,
        model_config=load_cached_config(INKLING_2_MINI, revision=revision),
        generation_config=load_cached_generation_config(INKLING_2_MINI, revision=revision),
    )


def _trained_runs(labels: list[int]) -> list[tuple[int, int]]:
    """``[start, end)`` of each run of trained positions."""
    runs = []
    for position, label in enumerate(labels):
        if label == LABEL_IGNORE_INDEX:
            continue
        if runs and runs[-1][1] == position:
            runs[-1][1] += 1
        else:
            runs.append([position, position + 1])
    return [tuple(run) for run in runs]


def test_weight_zero_turns_train_nothing_and_every_other_turn_keeps_its_labels():
    collator = _inkling_collator()
    tokenizer = collator.tokenizer
    unweighted = collator([_row(_conversation((None,) * len(WEIGHTS)))])
    weighted = collator([_row(_conversation(WEIGHTS))])
    ids, labels = unweighted["input_ids"][0].tolist(), unweighted["labels"][0].tolist()
    expected = list(labels)
    runs = _trained_runs(labels)
    for turn, weight in enumerate(WEIGHTS):
        if weight == 0:
            start, end = runs[turn]
            expected[start:end] = [LABEL_IGNORE_INDEX] * (end - start)
    trained = [turn for turn, weight in enumerate(WEIGHTS) if weight != 0]
    assert {
        "unweighted turns": trained_pieces(tokenizer, ids, labels),
        "input_ids": weighted["input_ids"].tolist(),
        "labels": weighted["labels"][0].tolist(),
        "trained tokens": int((weighted["labels"] != LABEL_IGNORE_INDEX).sum()),
    } == {
        "unweighted turns": TURNS,
        "input_ids": unweighted["input_ids"].tolist(),
        "labels": expected,
        "trained tokens": sum(len(tokenizer(TURNS[turn], add_special_tokens=False)["input_ids"]) for turn in trained),
    }


def test_a_weight_needs_completion_only_labels():
    collator = _inkling_collator(completions_only=False)
    with pytest.raises(ValueError, match="train_on_completions_only: false"):
        collator([_row(_conversation(WEIGHTS))])


def test_no_template_reads_a_message_weight():
    owner = word_level_tokenizer()
    owner.chat_template = "{% for m in messages %}{{ m.role }}:{{ m.keys() | sort | join(',') }};{% endfor %}"
    history, _ = build_vlm_history(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "reasoning_content": "r", "weight": 1},
        ]
    )
    keys = render_vlm_text(owner, history).split(";")[1].removeprefix("assistant:").split(",")
    assert ("reasoning_content" in keys, "weight" in keys) == (True, False)


@pytest.mark.parametrize(
    "message",
    [
        {"role": "assistant", "content": "a", "weight": 2},
        {"role": "assistant", "content": "a", "weight": 0.5},
        {"role": "assistant", "content": "a", "weight": True},
        {"role": "user", "content": "q", "weight": 0},
    ],
    ids=["two", "half", "true", "user"],
)
def test_a_weight_other_than_0_or_1_on_an_assistant_message_is_refused(message):
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, message]
    with pytest.raises(ValueError, match="A weight is the integer 0 or 1 on an assistant message"):
        build_vlm_history([*conversation, {"role": "assistant", "content": "b"}])


def test_a_row_weighing_every_assistant_message_0_is_refused():
    conversation = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "weight": 0},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "b", "weight": 0},
    ]
    with pytest.raises(ValueError, match="trains nothing"):
        build_vlm_history(conversation)


def test_the_text_path_refuses_a_weight():
    tokenizer = word_level_tokenizer(["q", "a"])
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": 1}]
    with pytest.raises(ValueError, match="Only the runtime VLM path applies message weights"):
        render_conversation(tokenizer, conversation, {}, conversation_field="messages")


def test_the_vlm_bake_refuses_a_weight_rather_than_dropping_the_row():
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": 0}]
    config = PreprocessingConfig(model_name_or_path="unused", conversation_field="conversation", is_vlm=True)
    with pytest.raises(ValueError, match="Only the runtime VLM path applies message weights"):
        tokenize_vlm_row(
            {"conversation": conversation},
            config=config,
            processor=None,
            tokenizer=None,
            response_token_ids=None,
            image_token_ids=(),
            eos_token_ids=frozenset({EOS}),
            span_bounds=None,
        )


def test_a_template_rewriting_an_earlier_turn_refuses_weights():
    """Each render opens with its message count, so no shorter render opens the whole row's."""
    owner = word_level_tokenizer()
    owner.chat_template = "{{ messages | length }}{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}"
    history, _ = build_vlm_history(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a", "weight": 0},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "b"},
        ]
    )
    with pytest.raises(ValueError, match="does not open the render of the whole row"):
        resolve_unweighted_ranges(owner, history, render_vlm_text(owner, history))


def _mask(sequence: list[int], reference: list[int], ranges, *, bounds: SpanBounds, marker: list[int]) -> list[int]:
    """``sequence`` as labels, masked within ``ranges`` of a text in which each ``reference`` token is one character."""
    labels = torch.tensor(sequence)

    def resolve(ids):
        return resolve_completion_spans(ids, marker, frozenset({EOS}), span_bounds=bounds, **PADDED_SPAN_POLICY)

    offsets = [(position, position + 1) for position in range(len(reference))]
    mask_spans_within_ranges(labels, torch.tensor(sequence), None, (reference, offsets), ranges, resolve)
    return labels.tolist()


def test_an_expanded_image_outside_the_spans_keeps_each_span_paired():
    """The reference holds one image token where the row holds three, before the weight-0 turn at characters 4-8."""
    turns = [START, ASSISTANT, 30, EOS, START, USER, 21, EOS, START, ASSISTANT, 40, EOS]
    reference = [START, USER, IMAGE, EOS, *turns]
    sequence = [START, USER, IMAGE, IMAGE, IMAGE, EOS, *turns]
    masked = _mask(sequence, reference, [(4, 8)], bounds=SEGMENTED, marker=[START, ASSISTANT])
    assert masked == [*sequence[:6], *[LABEL_IGNORE_INDEX] * 4, *sequence[10:]]


def test_a_closing_token_past_the_range_masks_with_its_span():
    """A template closing a turn with the next message's opener (GLM's ``<|observation|>``, here the terminator
    ``EOS``): the weight-0 message holds characters 0-2, and its span runs to the tool message's opener at 2."""
    sequence = [ASSISTANT, 30, EOS, 50, ASSISTANT, 40, EOS]
    masked = _mask(sequence, sequence, [(0, 2)], bounds=SpanBounds(), marker=[ASSISTANT])
    assert masked == [LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, LABEL_IGNORE_INDEX, *sequence[3:]]


def test_a_span_holding_a_weight_0_and_a_trained_message_raises():
    """The closer joins two assistant messages into one span; only the first, at characters 4-8, weighs 0."""
    sequence = [START, USER, 20, EOS, START, ASSISTANT, 30, CLOSER, START, ASSISTANT, 40, EOS]
    with pytest.raises(ValueError, match="reaches across the edge"):
        _mask(sequence, sequence, [(4, 8)], bounds=SEGMENTED, marker=[START, ASSISTANT])


def test_a_processor_rewriting_a_span_raises():
    """An image token inside the assistant turn, which the row expands."""
    reference = [START, USER, 20, EOS, START, ASSISTANT, IMAGE, 30, EOS]
    sequence = [START, USER, 20, EOS, START, ASSISTANT, IMAGE, IMAGE, 30, EOS]
    with pytest.raises(ValueError, match="holds different tokens"):
        _mask(sequence, reference, [(4, 9)], bounds=SEGMENTED, marker=[START, ASSISTANT])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
