import argparse
import random
import sys
import tomllib
from collections import Counter
from pathlib import Path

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


def fetch_task(instance_id: str, revision: str) -> SweRebenchTask:
    """The task at a pinned revision of the Hub tree (downloaded once into the HF cache)."""
    from huggingface_hub import snapshot_download  # network and cache; only real runs need it

    root = snapshot_download(
        REPO,
        repo_type='dataset',
        revision=revision,
        allow_patterns=[f'tasks/{instance_id}/{f}' for f in TASK_FILES],
    )
    return parse_task(Path(root) / 'tasks' / instance_id)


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
    one_per_repo: dict[str, ManifestRow] = {}
    for r in rng.sample(train, len(train)):
        one_per_repo.setdefault(r.repo, r)
    candidates = list(one_per_repo.values())
    v1_share = sum(r.source == 'swe-rebench-v1' for r in train) / len(train)
    n_v1 = round(PILOT_TASKS * v1_share)
    v1 = [r for r in candidates if r.source == 'swe-rebench-v1'][:n_v1]
    v2 = [r for r in candidates if r.source != 'swe-rebench-v1'][: PILOT_TASKS - n_v1]
    return sorted(v1 + v2, key=lambda r: r.instance_id)


def main() -> None:
    """Write the pool's train / validation / pilot subsets as configs/tasks/*.yaml."""
    logger.remove()
    logger.add(sys.stderr)
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True, help='e.g. configs/tasks')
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
    for name, part in parts.items():
        subset = {
            'id': f'swe-rebench-v2.1-{name}',
            'dataset': REPO,
            'split': 'train',
            'selection': (
                f'vtc.tasks.swe_rebench.split_pool(seed={args.seed}) of the training pool '
                '(Python, licence not custom-check-github, outside SWE-bench Verified repos, no '
                f'quality flag): {name}'
            ),
            'revision': REVISION,
            'instance_ids': [r.instance_id for r in part],
        }
        (args.out / f'{subset["id"]}.yaml').write_text(yaml.safe_dump(subset, sort_keys=False))
        logger.info(f'{name}: {len(part)} tasks from {len({r.repo for r in part})} repos')


if __name__ == '__main__':
    main()
