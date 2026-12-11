from collections.abc import Callable
from pathlib import Path

import pytest

from tests._mocks.chat_client import FakeChatClient
from tests._mocks.grade_sandbox import FakeGradeSandbox
from tests._mocks.task_hub import FakeTaskHub


@pytest.fixture
def fake_grade_sandbox() -> Callable[[dict[str, tuple[int, str]]], FakeGradeSandbox]:
    """A factory for scripted grading sandboxes."""
    return lambda replies: FakeGradeSandbox(replies)


@pytest.fixture
def fake_chat_client() -> Callable[[dict[str, object]], FakeChatClient]:
    """A factory for chat clients that answer with one scripted response."""
    return lambda response: FakeChatClient(response)


@pytest.fixture
def fake_task_hub() -> Callable[[Path, Path, int], FakeTaskHub]:
    """A factory for task caches in a directory, rate-limited for their first downloads."""
    return lambda cache, source, rate_limited: FakeTaskHub(cache, source, rate_limited)
