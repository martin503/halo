from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from vtc.render.tokens import ReasoningEffort


@dataclass(frozen=True, slots=True)
class TextPart:
    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    png: bytes


type Part = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class Message:
    """One chat message; user messages may mix text and images, in order."""

    role: Literal['system', 'user', 'assistant']
    parts: tuple[Part, ...]


@dataclass(frozen=True, slots=True)
class Sampling:
    max_tokens: int
    seed: int
    effort: ReasoningEffort
    temperature: float = 1.0


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int  # completion tokens before the answer starts
    cached_prompt_tokens: int | None


@dataclass(frozen=True, slots=True)
class Completion:
    text: str | None  # None when the reply ended before its answer (e.g. truncated in thinking)
    thinking: str | None
    finish_reason: Literal['stop', 'length']
    usage: Usage
    raw: str  # the decoded completion, special tokens included
    provider: str  # where it was served, e.g. 'tinker:<model>'


class ChatProvider(Protocol):
    async def chat(self, messages: Sequence[Message], sampling: Sampling) -> Completion: ...
