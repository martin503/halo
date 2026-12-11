import random
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from tests._mocks.task_hub import FakeTaskHub
from vtc.tasks.swe_rebench import (
    ManifestRow,
    RateLimited,
    batch,
    fetch_tasks,
    parse_task,
    split_pool,
    training_pool,
)

FIXTURE = Path(__file__).parents[1] / 'fixtures/swe_rebench/0b01001001__spectree-64'


def test_parse_task_reads_image_workdir_and_issue_from_a_real_task() -> None:
    task = parse_task(FIXTURE)
    result = {
        'instance_id': task.instance_id,
        'repo': task.repo,
        'docker_image': task.docker_image,
        'workdir': task.workdir,
        'verifier_timeout_seconds': task.verifier_timeout_seconds,
        'issue_starts': task.problem_statement[:36],
        'instance_keys': sorted(task.instance()),
    }
    assert result == {
        'instance_id': '0b01001001__spectree-64',
        'repo': '0b01001001/spectree',
        'docker_image': (
            'docker.io/swerebenchv2/0b01001001-spectree:64-a091fab'
            '@sha256:be06b21afc57a57442c3904e23f48efa077b347389068ae188dce0d8abe41cf3'
        ),
        'workdir': '/spectree',
        'verifier_timeout_seconds': 2400.0,
        'issue_starts': '[BUG]description for query paramters',
        'instance_keys': ['docker_image', 'instance_id', 'problem_statement', 'workdir'],
    }


def _row(instance_id: str, repo: str, **over: object) -> ManifestRow:
    fields: dict[str, object] = {
        'instance_id': instance_id, 'repo': repo, 'language': 'python', 'license': 'MIT',
        'source': 'swe-rebench-v1', 'quality_flags': [],
    }  # fmt: skip
    return ManifestRow.model_validate(fields | over)


def test_training_pool_drops_other_languages_licences_eval_repos_and_flags() -> None:
    rows = [
        _row('keep-1', 'a/keep'),
        _row('go-1', 'a/go', language='go'),
        _row('lic-1', 'a/lic', license='custom-check-github'),
        _row('nolic-1', 'a/nolic', license=None),
        _row('dj-1', 'Django/django'),
        _row('flag-1', 'a/flag', quality_flags=['weak_f2p']),
    ]
    assert [r.instance_id for r in training_pool(rows)] == ['keep-1']


def test_split_is_disjoint_holds_out_whole_repos_and_pilots_one_task_per_repo() -> None:
    pool = [_row(f'r{i}-{j}', f'o/r{i}') for i in range(120) for j in range(i % 4 + 1)]
    parts = split_pool(pool, seed=7)
    train = {r.instance_id for r in parts['train']}
    validation = {r.instance_id for r in parts['validation']}
    train_repos = {r.repo for r in parts['train']}
    held_out = {r.repo for r in parts['validation']} - train_repos
    pilot = parts['pilot50']
    result = {
        'disjoint': not (train & validation),
        'covers_pool': train | validation == {r.instance_id for r in pool},
        'held_out_share_at_least_5pct': sum(r.repo in held_out for r in pool) >= 0.05 * len(pool),
        'pilot_size': len(pilot),
        'pilot_in_train': {r.instance_id for r in pilot} <= train,
        'pilot_one_per_repo': len({r.repo for r in pilot}) == len(pilot),
    }
    assert result == {
        'disjoint': True,
        'covers_pool': True,
        'held_out_share_at_least_5pct': True,
        'pilot_size': 50,
        'pilot_in_train': True,
        'pilot_one_per_repo': True,
    }


def test_batch_takes_one_task_per_untaken_repo_with_the_train_v1_share() -> None:
    # 8 repos with 2 tasks each; half the repos are V1, so a batch of 4 holds 2 V1 and 2 V2 tasks.
    train = [
        _row(f'r{i}-{j}', f'o/r{i}', source='swe-rebench-v1' if i < 4 else 'swe-rebench-v2')
        for i in range(8)
        for j in range(2)
    ]
    chosen = batch(train, 4, taken_repos={'o/r0', 'o/r4'}, rng=random.Random(3))
    result = {
        'size': len(chosen),
        'one_per_repo': len({r.repo for r in chosen}) == len(chosen),
        'avoids_taken': not {r.repo for r in chosen} & {'o/r0', 'o/r4'},
        'v1': sum(r.source == 'swe-rebench-v1' for r in chosen),
    }
    assert result == {'size': 4, 'one_per_repo': True, 'avoids_taken': True, 'v1': 2}


def test_fetch_tasks_downloads_only_uncached_tasks_and_waits_out_rate_limits(
    tmp_path: Path, fake_task_hub: Callable[[Path, Path, int], FakeTaskHub]
) -> None:
    hub = fake_task_hub(tmp_path, FIXTURE, 2)
    shutil.copytree(FIXTURE, tmp_path / 'a')
    sleeps: list[float] = []
    tasks = fetch_tasks(['a', 'b', 'c'], 'rev', hub=hub, sleep=sleeps.append, backoff=(7, 8, 9))
    result = {'downloads': hub.downloads, 'sleeps': sleeps, 'tasks': sorted(tasks)}
    assert result == {
        'downloads': [['b', 'c'], ['b', 'c'], ['b', 'c']],
        'sleeps': [7, 8],
        'tasks': ['a', 'b', 'c'],
    }


def test_fetch_tasks_raises_once_the_backoff_is_spent(
    tmp_path: Path, fake_task_hub: Callable[[Path, Path, int], FakeTaskHub]
) -> None:
    hub = fake_task_hub(tmp_path, FIXTURE, 3)
    with pytest.raises(RateLimited):
        fetch_tasks(['a'], 'rev', hub=hub, sleep=lambda _: None, backoff=(1, 2))
