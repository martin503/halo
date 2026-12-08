from vtc.agent.records import usage_fields


def _call(prompt: int, cached: int, completion: int, seconds: float, seed: int) -> dict:
    return {
        'prompt_tokens': prompt,
        'cache_hit_tokens': cached,
        'completion_tokens': completion,
        'sample_seconds': seconds,
        'seed': seed,
    }


def test_usage_counts_replies_format_errors_and_a_context_cut_once_each() -> None:
    messages = [
        {'role': 'system', 'content': 's'},
        {'role': 'user', 'content': 'task'},
        {
            'role': 'assistant',
            'content': '',
            'extra': {'actions': [], **_call(1000, 0, 200, 2.0, 0)},
        },
        {'role': 'tool', 'content': 'out', 'extra': {'returncode': 0}},
        {
            'role': 'user',
            'content': 'cut off',
            'extra': {'interrupt_type': 'FormatError', **_call(1500, 1024, 16384, 30.5, 1)},
        },
        {
            'role': 'exit',
            'content': 'ContextOverflow',
            'extra': _call(60000, 59904, 5536, 9.25, 2),
        },
    ]
    # By hand: three calls; prompts 1000 + 1500 + 60000; cached 0 + 1024 + 59904;
    # completions 200 + 16384 + 5536; one reply at the 16,384 cap; one format error.
    assert usage_fields(messages, max_tokens=16_384) == {
        'model_calls': 3,
        'prompt_tokens': 62_500,
        'cache_hit_tokens': 60_928,
        'completion_tokens': 22_120,
        'peak_prompt_tokens': 60_000,
        'text_prompt_tokens': None,
        'peak_text_prompt_tokens': None,
        'image_tokens': None,
        'replies_at_token_cap': 1,
        'format_errors': 1,
        'sample_seconds': 41.75,
    }


def test_overflow_before_sampling_is_not_a_call() -> None:
    messages = [{'role': 'exit', 'content': 'ContextOverflow', 'extra': {'prompt_tokens': 70_000}}]
    assert usage_fields(messages, max_tokens=16_384)['model_calls'] == 0


def test_text_mode_and_image_tokens_sum_over_calls() -> None:
    first = _call(1000, 0, 10, 1.0, 0) | {'text_prompt_tokens': 1000, 'image_tokens': 0}
    second = _call(1500, 900, 10, 1.0, 1) | {'text_prompt_tokens': 2600, 'image_tokens': 400}
    messages = [
        {'role': 'assistant', 'content': '', 'extra': first},
        {'role': 'assistant', 'content': '', 'extra': second},
    ]
    fields = usage_fields(messages, max_tokens=16_384)
    # By hand: text 1000 + 2600 = 3600, peak 2600; images 0 + 400.
    assert {
        k: fields[k] for k in ('text_prompt_tokens', 'peak_text_prompt_tokens', 'image_tokens')
    } == {
        'text_prompt_tokens': 3600,
        'peak_text_prompt_tokens': 2600,
        'image_tokens': 400,
    }
