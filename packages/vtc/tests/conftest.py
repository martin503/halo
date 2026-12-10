from collections.abc import Callable

import pytest

from tests._mocks.chat_client import FakeChatClient
from tests._mocks.grade_sandbox import FakeGradeSandbox


@pytest.fixture
def fake_grade_sandbox() -> Callable[[dict[str, tuple[int, str]]], FakeGradeSandbox]:
    """A factory for scripted grading sandboxes."""
    return lambda replies: FakeGradeSandbox(replies)


@pytest.fixture
def fake_chat_client() -> Callable[[dict[str, object]], FakeChatClient]:
    """A factory for chat clients that answer with one scripted response."""
    return lambda response: FakeChatClient(response)
