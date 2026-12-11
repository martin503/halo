import shutil
from collections.abc import Sequence
from pathlib import Path

from vtc.tasks.swe_rebench import RateLimited, TaskHub


class FakeTaskHub(TaskHub):
    """A task cache in a directory: `download` answers HTTP 429 for its first `rate_limited`
    calls, then copies one source task in under each requested id; keeps the requests."""

    def __init__(self, cache: Path, source: Path, rate_limited: int) -> None:
        self.cache = cache
        self.source = source
        self.rate_limited = rate_limited
        self.downloads: list[list[str]] = []

    def cached(self, instance_id: str, revision: str) -> Path | None:
        task_dir = self.cache / instance_id
        return task_dir if task_dir.is_dir() else None

    def download(self, instance_ids: Sequence[str], revision: str) -> None:
        self.downloads.append(list(instance_ids))
        if self.rate_limited:
            self.rate_limited -= 1
            raise RateLimited('HTTP 429')
        for i in instance_ids:
            shutil.copytree(self.source, self.cache / i)
