from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict


class TaskRecord(BaseModel):
    """One instance of one run: what ran, how it ended, and what it used. Written by `vtc run`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: str
    instance_id: str
    task_subset: str
    git_sha: str
    git_dirty: bool
    harness: str
    provider: str
    model: str
    effort: str
    level: str
    render_config_id: str | None
    seed: int
    exit_status: str
    submitted: bool
    patch: str
    model_calls: int
    prompt_tokens: int  # summed over calls
    cache_hit_tokens: int  # of prompt_tokens, billed as prefix-cache hits
    completion_tokens: int
    peak_prompt_tokens: int
    # The same calls' prompts in text mode (L0), and the image patches in prompt_tokens. None in
    # records written before 2026-12-07; at L0, text_prompt_tokens equals prompt_tokens.
    text_prompt_tokens: int | None = None
    peak_text_prompt_tokens: int | None = None
    image_tokens: int | None = None
    replies_at_token_cap: int
    format_errors: int
    sample_seconds: float
    wall_seconds: float
    error: str | None  # an infrastructure failure (not an agent outcome); the task is rerun
    trajectory: str  # path relative to the run directory
    # Sandboxes still running when the instance ended, stopped by tag or label: normally 1 on
    # Modal, 0 on Daytona (whose environment deletes its own). None before 2026-12-06's leak fix.
    sandboxes_terminated: int | None = None


class CallUsage(BaseModel):
    """Token use of one model call, as `InklingTinkerModel` stores it in a message's `extra`."""

    model_config = ConfigDict(extra='ignore')

    prompt_tokens: int
    cache_hit_tokens: int
    completion_tokens: int
    sample_seconds: float
    text_prompt_tokens: int | None = None  # absent in trajectories written before 2026-12-07
    image_tokens: int | None = None


def call_usages(messages: Sequence[dict[str, Any]]) -> list[CallUsage]:
    """One entry per model call. A call's usage sits on its reply, on the format-error message that
    replaced a reply without a valid tool call, or on the exit message of a reply the context cut;
    only calls carry a `seed`."""
    return [
        CallUsage.model_validate(m['extra'])
        for m in messages
        if isinstance(m.get('extra'), dict) and 'seed' in m['extra']
    ]


def usage_fields(
    messages: Sequence[dict[str, Any]], max_tokens: int
) -> dict[str, int | float | None]:
    """The token and count fields of a `TaskRecord`, from an instance's trajectory messages."""
    calls = call_usages(messages)
    format_errors = sum(
        1
        for m in messages
        if isinstance(m.get('extra'), dict) and m['extra'].get('interrupt_type') == 'FormatError'
    )
    return {
        'model_calls': len(calls),
        'prompt_tokens': sum(c.prompt_tokens for c in calls),
        'cache_hit_tokens': sum(c.cache_hit_tokens for c in calls),
        'completion_tokens': sum(c.completion_tokens for c in calls),
        'peak_prompt_tokens': max((c.prompt_tokens for c in calls), default=0),
        **_text_and_image_fields(calls),
        'replies_at_token_cap': sum(1 for c in calls if c.completion_tokens >= max_tokens),
        'format_errors': format_errors,
        'sample_seconds': round(sum(c.sample_seconds for c in calls), 2),
    }


def _text_and_image_fields(calls: Sequence[CallUsage]) -> dict[str, int | None]:
    texts = [c.text_prompt_tokens for c in calls]
    images = [c.image_tokens for c in calls]
    if not calls or None in texts or None in images:
        return {'text_prompt_tokens': None, 'peak_text_prompt_tokens': None, 'image_tokens': None}
    return {
        'text_prompt_tokens': sum(t for t in texts if t is not None),
        'peak_text_prompt_tokens': max(t for t in texts if t is not None),
        'image_tokens': sum(i for i in images if i is not None),
    }
