from dataclasses import dataclass, field

from vtc.agent.grade import GradeSandbox


@dataclass
class FakeGradeSandbox(GradeSandbox):
    """A grading sandbox whose commands answer from a script: the first entry whose key occurs in
    the command gives (exit code, output); unmatched commands succeed with no output."""

    replies: dict[str, tuple[int, str]]
    commands: list[str] = field(default_factory=list)
    files: dict[str, bytes] = field(default_factory=dict)
    terminated: bool = False

    @property
    def name(self) -> str:
        return 'fake'

    async def shell(self, command: str, timeout: int | None = None) -> tuple[int, str]:
        self.commands.append(command)
        return next((r for key, r in self.replies.items() if key in command), (0, ''))

    async def write_bytes(self, data: bytes, path: str) -> None:
        self.files[path] = data

    async def terminate(self) -> None:
        self.terminated = True
