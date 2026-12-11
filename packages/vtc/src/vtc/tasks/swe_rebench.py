import argparse
import random
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict

# The Harbor task tree on the Hub (CC-BY-4.0): tasks/<instance_id>/{task.toml, instruction.md,
# tests/, solution/}, byte-identical to the Harbor registry's swe-rebench-v2.1 tasks.
REPO = 'ibragim-bad/SWE-rebench-V2.1-harbor'
REVISION = '0e0ee91c0e8b09472167ed6edc36dd22dd8e4c09'  # Hub commit of 2026-11-13
# Our eval's repos (SWE-bench Verified): no task of theirs may train (decision log 2026-12-08).
VERIFIED_REPOS = frozenset({
    'astropy/astropy', 'django/django', 'matplotlib/matplotlib', 'mwaskom/seaborn',
    'pallets/flask', 'psf/requests', 'pydata/xarray', 'pylint-dev/pylint', 'pytest-dev/pytest',
    'scikit-learn/scikit-learn', 'sphinx-doc/sphinx', 'sympy/sympy',
})  # fmt: skip
EXCLUDED_LICENSES = frozenset({'custom-check-github'})  # not verifiably permissive (user decision)
HELD_OUT_SHARE = 0.05  # of the pool, as whole repos never seen in training
VALIDATION_SHARE = 0.05  # of the remaining tasks, from repos that do train
PILOT_TASKS = 50
# What a run and its grading need; solution/ (the reference fix) never leaves the Hub cache.
TASK_FILES = ('task.toml', 'instruction.md', 'tests/*')
REQUIRED_FILES = (
    'task.toml', 'instruction.md', 'tests/test.sh', 'tests/grade.py', 'tests/config.json',
)  # fmt: skip
# The Hub's file endpoint throttles bursts of downloads: on 2026-12-10 it answered HTTP 429 for
# over 20 minutes after about 460 task files, while huggingface_hub's own retries span seconds.
RATE_LIMIT_BACKOFF_SECONDS = (60, 120, 300, 600, 900)


class SweRebenchTask(BaseModel):
    """One SWE-rebench V2.1 task, as our harness and grader use it."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    instance_id: str
    repo: str
    docker_image: str  # pinned by digest
    workdir: str  # the repository inside the image; not /testbed
    problem_statement: str
    verifier_timeout_seconds: float
    tests_dir: Path  # local copy of tests/: test.sh, test.patch, grade.py, config.json

    def instance(self) -> dict[str, str]:
        """The instance dict mini-swe-agent's SWE-bench runner reads (`docker_image` sets the
        sandbox image there)."""
        return {
            'instance_id': self.instance_id,
            'problem_statement': self.problem_statement,
            'docker_image': self.docker_image,
            'workdir': self.workdir,
        }


class _Metadata(BaseModel):
    model_config = ConfigDict(extra='ignore')
    repo: str


class _Environment(BaseModel):
    model_config = ConfigDict(extra='ignore')
    docker_image: str
    workdir: str


class _Verifier(BaseModel):
    model_config = ConfigDict(extra='ignore')
    timeout_sec: float


class _TaskToml(BaseModel):
    model_config = ConfigDict(extra='ignore')
    metadata: _Metadata
    environment: _Environment
    verifier: _Verifier


class RateLimited(Exception):
    """The Hub answered HTTP 429."""


class TaskHub(Protocol):
    """Where task directories come from: a local cache, filled from the Hub."""

    def cached(self, instance_id: str, revision: str) -> Path | None:
        """The task's directory if all of its files are cached, else None."""
        ...

    def download(self, instance_ids: Sequence[str], revision: str) -> None:
        """Fetch these tasks' files into the cache; raises `RateLimited` on HTTP 429."""
        ...


class HubCache(TaskHub):
    """The HF cache of the Harbor task tree (network only in `download`)."""

    def cached(self, instance_id: str, revision: str) -> Path | None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            # Checked against the cached tree listing, so a partly downloaded task is not cached.
            root = snapshot_download(
                REPO,
                repo_type='dataset',
                revision=revision,
                allow_patterns=_patterns([instance_id]),
                local_files_only=True,
            )
        except LocalEntryNotFoundError:
            return None
        task_dir = Path(root) / 'tasks' / instance_id
        return task_dir if all((task_dir / f).is_file() for f in REQUIRED_FILES) else None

    def download(self, instance_ids: Sequence[str], revision: str) -> None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError

        try:
            snapshot_download(
                REPO,
                repo_type='dataset',
                revision=revision,
                allow_patterns=_patterns(instance_ids),
            )
        except HfHubHTTPError as exc:
            if exc.response.status_code == 429:
                raise RateLimited(str(exc)[:300]) from exc
            raise


def _patterns(instance_ids: Sequence[str]) -> list[str]:
    return [f'tasks/{i}/{f}' for i in instance_ids for f in TASK_FILES]


def fetch_task(instance_id: str, revision: str) -> SweRebenchTask:
    """The task at a pinned revision of the Hub tree (see `fetch_tasks`)."""
    return fetch_tasks([instance_id], revision)[instance_id]


def fetch_tasks(
    instance_ids: Sequence[str],
    revision: str,
    hub: TaskHub | None = None,
    sleep: Callable[[float], None] = time.sleep,
    backoff: Sequence[float] = RATE_LIMIT_BACKOFF_SECONDS,
) -> dict[str, SweRebenchTask]:
    """The tasks at a pinned revision of the Hub tree, read from the HF cache. The uncached ones
    are downloaded first in one batch, waiting out the Hub's rate limit; a run calls this before
    its first sandbox, so a failure costs nothing."""
    hub = hub or HubCache()
    dirs = {i: hub.cached(i, revision) for i in instance_ids}
    missing = [i for i, d in dirs.items() if d is None]
    if missing:
        logger.info(f'{len(missing)} of {len(dirs)} tasks not cached; downloading from the Hub')
        _download_waiting_out_rate_limits(hub, missing, revision, sleep, backoff)
        dirs |= {i: hub.cached(i, revision) for i in missing}
    incomplete = [i for i, d in dirs.items() if d is None]
    if incomplete:
        raise RuntimeError(f'{len(incomplete)} tasks incomplete after download: {incomplete[:5]}')
    return {i: parse_task(d) for i, d in dirs.items() if d is not None}


def _download_waiting_out_rate_limits(
    hub: TaskHub,
    instance_ids: Sequence[str],
    revision: str,
    sleep: Callable[[float], None],
    backoff: Sequence[float],
) -> None:
    for attempt, wait in enumerate([*backoff, None], start=1):
        try:
            hub.download(instance_ids, revision)
            return
        except RateLimited:
            if wait is None:
                raise
            logger.warning(f'Hub rate limit (HTTP 429), attempt {attempt}; retry in {wait} s')
            sleep(wait)


def parse_task(task_dir: Path) -> SweRebenchTask:
    toml = _TaskToml.model_validate(tomllib.loads((task_dir / 'task.toml').read_text()))
    tests_dir = task_dir / 'tests'
    missing = [f for f in ('test.sh', 'grade.py', 'config.json') if not (tests_dir / f).exists()]
    if missing:
        raise ValueError(f'{task_dir.name}: tests/ lacks {missing}')
    return SweRebenchTask(
        instance_id=task_dir.name,
        repo=toml.metadata.repo,
        docker_image=toml.environment.docker_image,
        workdir=toml.environment.workdir,
        problem_statement=(task_dir / 'instruction.md').read_text(),
        verifier_timeout_seconds=toml.verifier.timeout_sec,
        tests_dir=tests_dir,
    )


class ManifestRow(BaseModel):
    """One row of the Hub tree's manifest.parquet (the fields the pool filter reads)."""

    model_config = ConfigDict(extra='ignore')

    instance_id: str
    repo: str
    language: str
    license: str | None  # None on some tasks: dropped (decision log 2026-12-08)
    source: str  # swe-rebench-v1 or swe-rebench-v2
    quality_flags: list[str]


def training_pool(rows: list[ManifestRow]) -> list[ManifestRow]:
    """Python tasks with a known permissive licence, outside our eval's repos, with no quality
    flag."""
    return [
        r
        for r in rows
        if r.language == 'python'
        and r.license is not None
        and r.license not in EXCLUDED_LICENSES
        and r.repo.lower() not in VERIFIED_REPOS
        and not r.quality_flags
    ]


def split_pool(pool: list[ManifestRow], seed: int) -> dict[str, list[ManifestRow]]:
    """Train, validation (whole held-out repos plus a share of the other repos' tasks) and a pilot
    drawn from train with at most one task per repo, V1 and V2 in pool proportion."""
    rng = random.Random(seed)
    by_repo = Counter(r.repo for r in pool)
    held_out: set[str] = set()
    for repo in rng.sample(sorted(by_repo), len(by_repo)):
        if sum(by_repo[h] for h in held_out) >= HELD_OUT_SHARE * len(pool):
            break
        held_out.add(repo)
    rest = sorted((r for r in pool if r.repo not in held_out), key=lambda r: r.instance_id)
    in_repo = set(rng.sample([r.instance_id for r in rest], round(VALIDATION_SHARE * len(rest))))
    train = [r for r in rest if r.instance_id not in in_repo]
    validation = [r for r in pool if r.repo in held_out or r.instance_id in in_repo]
    return {'train': train, 'validation': validation, 'pilot50': pilot(train, rng)}


def pilot(train: list[ManifestRow], rng: random.Random) -> list[ManifestRow]:
    return one_per_repo(train, PILOT_TASKS, v1_share(train), rng)


def batch(
    train: list[ManifestRow], n: int, taken_repos: set[str], rng: random.Random
) -> list[ManifestRow]:
    """`n` training tasks, one per repo and none from `taken_repos` (repos of earlier batches),
    V1 and V2 in the train split's proportion."""
    rows = [r for r in train if r.repo not in taken_repos]
    chosen = one_per_repo(rows, n, v1_share(train), rng)
    assert len(chosen) == n, f'only {len(chosen)} of {n} tasks: too few untaken repos per source'
    return chosen


def one_per_repo(
    rows: list[ManifestRow], n: int, share_v1: float, rng: random.Random
) -> list[ManifestRow]:
    first: dict[str, ManifestRow] = {}
    for r in rng.sample(rows, len(rows)):
        first.setdefault(r.repo, r)
    candidates = list(first.values())
    n_v1 = round(n * share_v1)
    v1 = [r for r in candidates if r.source == 'swe-rebench-v1'][:n_v1]
    v2 = [r for r in candidates if r.source != 'swe-rebench-v1'][: n - n_v1]
    return sorted(v1 + v2, key=lambda r: r.instance_id)


def v1_share(rows: list[ManifestRow]) -> float:
    return sum(r.source == 'swe-rebench-v1' for r in rows) / len(rows)


def main() -> None:
    """Write the pool's train / validation / pilot subsets as configs/tasks/*.yaml, or with
    `--batch N --name X --exclude ...` only a batch of N tasks (from the train split, or the
    validation split with `--from validation`) from repos the excluded subsets don't use."""
    logger.remove()
    logger.add(sys.stderr)
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='e.g. configs/tasks')
    parser.add_argument('--batch', type=int, help='write only a batch of this many tasks')
    parser.add_argument('--from', dest='source', choices=('train', 'validation'), default='train')
    parser.add_argument('--name', help='the batch subset is swe-rebench-v2.1-<name>')
    parser.add_argument(
        '--exclude', type=Path, nargs='*', default=[], help='subsets whose repos to skip'
    )
    args = parser.parse_args()
    from datasets import Dataset  # heavy; only this entry point needs it
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, 'manifest.parquet', repo_type='dataset', revision=REVISION)
    rows = [ManifestRow.model_validate(r) for r in Dataset.from_parquet(path)]
    pool = training_pool(rows)
    parts = split_pool(pool, args.seed)
    logger.info(
        f'manifest {len(rows)} tasks, pool {len(pool)}, repos {len({r.repo for r in pool})}'
    )
    if args.batch:
        assert args.name, '--batch needs --name'
        taken = {r.instance_id for path in args.exclude for r in _subset_rows(path, rows)}
        taken_repos = {r.repo for r in rows if r.instance_id in taken}
        rng = random.Random(f'{args.seed}:{args.name}')
        parts = {args.name: batch(parts[args.source], args.batch, taken_repos, rng)}
        excluded = ', '.join(p.stem for p in args.exclude) or 'none'
        source = '' if args.source == 'train' else f' from the {args.source} split'
    for name, part in parts.items():
        how = (
            f'one task per repo{source}, repos of {excluded} skipped, '
            f'random.Random("{args.seed}:{name}"): {name}'
            if args.batch
            else name
        )
        subset = {
            'id': f'swe-rebench-v2.1-{name}',
            'dataset': REPO,
            'split': 'train',
            'selection': (
                f'vtc.tasks.swe_rebench.split_pool(seed={args.seed}) of the training pool '
                '(Python, licence not custom-check-github, outside SWE-bench Verified repos, no '
                f'quality flag): {how}'
            ),
            'revision': REVISION,
            'instance_ids': [r.instance_id for r in part],
        }
        (args.out / f'{subset["id"]}.yaml').write_text(yaml.safe_dump(subset, sort_keys=False))
        logger.info(f'{name}: {len(part)} tasks from {len({r.repo for r in part})} repos')


def _subset_rows(path: Path, rows: list[ManifestRow]) -> list[ManifestRow]:
    ids = set(yaml.safe_load(path.read_text())['instance_ids'])
    found = [r for r in rows if r.instance_id in ids]
    assert len(found) == len(ids), f'{path}: {len(ids) - len(found)} instances not in the manifest'
    return found


if __name__ == '__main__':
    main()
