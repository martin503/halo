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
        'replies_at_token_cap': 1,
        'format_errors': 1,
        'sample_seconds': 41.75,
    }


def test_overflow_before_sampling_is_not_a_call() -> None:
    messages = [{'role': 'exit', 'content': 'ContextOverflow', 'extra': {'prompt_tokens': 70_000}}]
    assert usage_fields(messages, max_tokens=16_384)['model_calls'] == 0
