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
    replies_at_token_cap: int
    format_errors: int
    sample_seconds: float
    wall_seconds: float
    error: str | None  # an infrastructure failure (not an agent outcome); the task is rerun
    trajectory: str  # path relative to the run directory
    # Modal sandboxes still running when the instance ended, terminated by tag (normally 1).
    # None in records written before 2026-12-06's leak fix.
    sandboxes_terminated: int | None = None


class CallUsage(BaseModel):
    """Token use of one model call, as `InklingTinkerModel` stores it in a message's `extra`."""

    model_config = ConfigDict(extra='ignore')

    prompt_tokens: int
    cache_hit_tokens: int
    completion_tokens: int
    sample_seconds: float


def call_usages(messages: Sequence[dict[str, Any]]) -> list[CallUsage]:
    """One entry per model call. A call's usage sits on its reply, on the format-error message that
    replaced a reply without a valid tool call, or on the exit message of a reply the context cut;
    only calls carry a `seed`."""
    return [
        CallUsage.model_validate(m['extra'])
        for m in messages
        if isinstance(m.get('extra'), dict) and 'seed' in m['extra']
    ]


def usage_fields(messages: Sequence[dict[str, Any]], max_tokens: int) -> dict[str, int | float]:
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
        'replies_at_token_cap': sum(1 for c in calls if c.completion_tokens >= max_tokens),
        'format_errors': format_errors,
        'sample_seconds': round(sum(c.sample_seconds for c in calls), 2),
    }
