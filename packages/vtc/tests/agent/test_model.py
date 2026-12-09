import json

import pytest

from vtc.agent.model import context_limit, is_context_cut, parse_reply, to_template


def test_parses_thinking_text_and_two_tool_calls() -> None:
    raw = (
        '<|message_model|><|content_thinking|>look first<|end_message|>'
        '<|message_model|><|content_text|>THOUGHT: list files<|end_message|>'
        '<|message_model|>bash<|content_invoke_tool_json|>'
        '{"name":"bash","args":{"command":"ls"}}<|end_message|>'
        '<|message_model|>bash<|content_invoke_tool_json|>'
        '{"name":"bash","args":{"command":"pwd"}}<|end_message|>'
        '<|content_model_end_sampling|>'
    )
    assert parse_reply(raw) == (
        'look first',
        'THOUGHT: list files',
        [
            {'name': 'bash', 'args': {'command': 'ls'}},
            {'name': 'bash', 'args': {'command': 'pwd'}},
        ],
    )


def test_reply_truncated_in_thinking_has_no_text_or_calls() -> None:
    assert parse_reply('<|message_model|><|content_thinking|>still going and') == (
        'still going and',
        None,
        [],
    )


def test_bad_tool_json_becomes_an_error_call() -> None:
    raw = '<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{<|end_message|>'
    calls = parse_reply(raw)[2]
    assert ([c['name'] for c in calls], 'error' in calls[0]) == (['bash'], True)


def test_assistant_history_keeps_or_drops_thinking_and_parses_arguments() -> None:
    message = {
        'role': 'assistant',
        'content': '',
        'reasoning_content': 'why',
        'tool_calls': [
            {
                'id': 'call_1_0',
                'type': 'function',
                'function': {'name': 'bash', 'arguments': json.dumps({'command': 'ls'})},
            }
        ],
        'extra': {'raw': 'x'},
    }
    call = {
        'id': 'call_1_0',
        'type': 'function',
        'function': {'name': 'bash', 'arguments': {'command': 'ls'}},
    }
    assert {
        'kept': to_template(message, keep_thinking=True),
        'dropped': to_template(message, keep_thinking=False),
    } == {
        'kept': {
            'role': 'assistant',
            'content': '',
            'reasoning_content': 'why',
            'tool_calls': [call],
        },
        'dropped': {'role': 'assistant', 'content': '', 'tool_calls': [call]},
    }


def test_only_a_reply_that_fills_the_context_is_a_context_cut() -> None:
    # Pilot cases on the free variant (65,536): cut at 65,419 + 117; a 16,384 cap hit at 19,972.
    assert [
        is_context_cut('length', 65_419, 117, 65_536),
        is_context_cut('length', 19_972, 16_384, 65_536),
        is_context_cut('stop', 65_000, 536, 65_536),
    ] == [True, False, False]


@pytest.mark.parametrize(
    ('model', 'cap', 'expected'),
    [
        ('thinkingmachines/Inkling-2-Mini:peft:65536:free', None, 65_536),
        ('thinkingmachines/Inkling-2-Mini:peft:262144', 200_000, 200_000),
        ('thinkingmachines/Inkling-2-Small', 95_000, 95_000),
    ],
)
def test_context_limit_takes_the_cap_or_the_model_limit(
    model: str, cap: int | None, expected: int
) -> None:
    assert context_limit(model, cap) == expected


@pytest.mark.parametrize(
    ('model', 'cap'),
    [
        ('thinkingmachines/Inkling-2-Small', None),
        ('thinkingmachines/Inkling-2-Mini:peft:65536:free', 70_000),
    ],
)
def test_context_limit_refuses_unknown_models_without_a_cap_and_caps_above_the_limit(
    model: str, cap: int | None
) -> None:
    with pytest.raises(ValueError):
        context_limit(model, cap)
