from collections.abc import Callable

import pytest

from tests._mocks.grade_sandbox import FakeGradeSandbox


@pytest.fixture
def fake_grade_sandbox() -> Callable[[dict[str, tuple[int, str]]], FakeGradeSandbox]:
    """A factory for scripted grading sandboxes."""
    return lambda replies: FakeGradeSandbox(replies)
