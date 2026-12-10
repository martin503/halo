import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import anyio
import modal
import pytest
from daytona import AsyncDaytona
from swebench.harness.constants import CONTAINER_PATCH_FILE
from swebench.harness.utils import load_swebench_dataset, make_test_spec
from swebench.types import TestSpec as SwebenchTestSpec

from tests._mocks.grade_sandbox import FakeGradeSandbox
from vtc.agent.grade import (
    NEWER_COMMITS,
    GradeRecord,
    GradeSandbox,
    StartSandbox,
    daytona_starter,
    grade_instance,
    grade_rebench_instance,
    modal_starter,
    pending,
    rebench_status,
    registry_reference,
    status_from_report,
)
from vtc.agent.records import TaskRecord
from vtc.tasks import swe_rebench
from vtc.tasks.swe_rebench import fetch_task, parse_task

PATCH = 'diff --git a/x.py b/x.py\n'


def _task(instance_id: str, patch: str = PATCH, error: str | None = None) -> TaskRecord:
    return TaskRecord(
        run_id='r-s1',
        instance_id=instance_id,
        task_subset='s',
        git_sha='abc',
        git_dirty=False,
        harness='mini-swe-agent 2.4.6',
        provider='tinker',
        model='m',
        effort='high',
        level='L0',
        render_config_id=None,
        seed=1,
        exit_status='Submitted',
        submitted=True,
        patch=patch,
        model_calls=1,
        prompt_tokens=1,
        cache_hit_tokens=0,
        completion_tokens=1,
        peak_prompt_tokens=1,
        replies_at_token_cap=0,
        format_errors=0,
        sample_seconds=1.0,
        wall_seconds=1.0,
        error=error,
        trajectory='t.json',
    )


def _grade(instance_id: str, status: str) -> GradeRecord:
    return GradeRecord.model_validate(
        {
            'run_id': 'r-s1',
            'instance_id': instance_id,
            'status': status,
            'resolved': status == 'resolved',
            'harness': 'h',
            'git_sha': 'abc',
            'git_dirty': False,
            'note': None,
            'report': None,
        }
    )


def test_status_from_swebench_reports() -> None:
    statuses = {
        'resolved': status_from_report({'resolved': True, 'infra_failure': False}),
        'unresolved': status_from_report({'resolved': False, 'infra_failure': False}),
        'infra failure': status_from_report(
            {'resolved': False, 'infra_failure': True, 'infra_failure_reason': 'out_of_memory'}
        ),
        'ambiguous': status_from_report(
            {
                'resolved': False,
                'infra_failure': False,
                'infra_failure_reason': 'no_tests_collected',
            }
        ),
    }
    assert statuses == {
        'resolved': ('resolved', None),
        'unresolved': ('unresolved', None),
        'infra failure': ('error', 'infra failure: out_of_memory'),
        'ambiguous': ('unresolved', 'no_tests_collected'),
    }


def test_pending_skips_failed_runs_and_finished_grades_but_retries_grade_errors() -> None:
    tasks = {i: _task(i) for i in ('a', 'b', 'c', 'd')} | {'e': _task('e', error='Modal down')}
    grades = {'a': _grade('a', 'resolved'), 'b': _grade('b', 'error')}
    ids = ['a', 'b', 'c', 'd', 'e', 'missing']
    picked = {
        'all': [t.instance_id for t in pending(ids, tasks, grades, max_tasks=10)],
        'capped': [t.instance_id for t in pending(ids, tasks, grades, max_tasks=2)],
    }
    assert picked == {'all': ['b', 'c', 'd'], 'capped': ['b', 'c']}


def _spec(eval_script: str = 'echo tests') -> SwebenchTestSpec:
    return SwebenchTestSpec(
        instance_id='x__x-1',
        image='swebench/sweb.eval.x86_64.x_1776_x-1:latest',
        eval_script_list=[eval_script],
        repo='x/x',
        version='1.0',
        FAIL_TO_PASS=[],
        PASS_TO_PASS=[],
        image_assets={},
    )


def _starter(sandbox: GradeSandbox) -> StartSandbox:
    async def start(task: TaskRecord, image: str, workdir: str) -> GradeSandbox:
        return sandbox

    return start


@pytest.mark.parametrize('code', [124, -1])
def test_test_timeout_is_unresolved_with_harness_timeout_line(
    tmp_path: Path, code: int, fake_grade_sandbox: Callable[..., FakeGradeSandbox]
) -> None:
    sandbox = fake_grade_sandbox({'/eval.sh': (code, 'partial log')})
    status = anyio.run(grade_instance, _starter(sandbox), _task('x__x-1'), tmp_path, _spec())
    result = {
        'status': status,
        'log_ends': (tmp_path / 'test_output.txt')
        .read_text()
        .endswith('Timeout error: 1800 seconds exceeded.'),
        'terminated': sandbox.terminated,
    }
    assert result == {
        'status': ('unresolved', 'tests timed out after 1800 s'),
        'log_ends': True,
        'terminated': True,
    }


def test_patch_failing_every_apply_command_is_unresolved_and_tests_never_run(
    tmp_path: Path, fake_grade_sandbox: Callable[..., FakeGradeSandbox]
) -> None:
    sandbox = fake_grade_sandbox({'git apply': (1, 'error: patch failed'), 'patch ': (1, 'fail')})
    status = anyio.run(grade_instance, _starter(sandbox), _task('x__x-1'), tmp_path, _spec())
    result = {
        'status': status,
        'eval_ran': any('/eval.sh' in c for c in sandbox.commands),
        'terminated': sandbox.terminated,
    }
    assert result == {
        'status': ('unresolved', 'patch did not apply (see run_instance.log)'),
        'eval_ran': False,
        'terminated': True,
    }


def test_registry_reference_qualifies_docker_hub_names_only() -> None:
    names = [
        'swebench/sweb.eval.x86_64.django_1776_django-11119:latest',
        'docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest',
        'ghcr.io/org/image:tag',
        'localhost:5000/image',
    ]
    assert [registry_reference(n) for n in names] == [
        'docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest',
        'docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest',
        'ghcr.io/org/image:tag',
        'localhost:5000/image',
    ]


BROKEN_PATCH = (
    'diff --git a/no_such_file.py b/no_such_file.py\n'
    '--- a/no_such_file.py\n+++ b/no_such_file.py\n@@ -1 +1 @@\n-a\n+b\n'
)


async def _grade_both(start: StartSandbox, tmp_path: Path) -> dict[str, tuple[str, str | None]]:
    instance_id = 'django__django-11119'
    row = load_swebench_dataset('SWE-bench/SWE-bench_Verified', 'test', [instance_id])[0]
    spec = make_test_spec(dict(row))
    reference = _task(instance_id, patch=row['patch'])
    unappliable = _task(instance_id, patch=BROKEN_PATCH)
    return {
        'reference': await grade_instance(start, reference, tmp_path / 'reference', spec),
        'unappliable': await grade_instance(start, unappliable, tmp_path / 'broken', spec),
    }


EXPECTED_BOTH = {
    'reference': ('resolved', None),
    'unappliable': ('unresolved', 'patch did not apply (see run_instance.log)'),
}


@pytest.mark.network
def test_reference_patch_resolves_and_unappliable_patch_does_not_on_modal(
    tmp_path: Path,
) -> None:
    # Two real Modal sandboxes (4 CPUs, a few minutes) on a quick Django instance; needs Modal
    # credentials and the SWE-bench/SWE-bench_Verified dataset.
    async def run() -> dict[str, tuple[str, str | None]]:
        app = await modal.App.lookup.aio('vtc-tests', create_if_missing=True)
        return await _grade_both(modal_starter(app), tmp_path)

    assert anyio.run(run) == EXPECTED_BOTH


@pytest.mark.network
def test_reference_patch_resolves_and_unappliable_patch_does_not_on_daytona(
    tmp_path: Path,
) -> None:
    # Two real Daytona sandboxes (4 CPUs, a few minutes); needs DAYTONA_API_KEY and the dataset.
    async def run() -> dict[str, tuple[str, str | None]]:
        root = AsyncDaytona()
        try:
            return await _grade_both(daytona_starter(root), tmp_path)
        finally:
            await root.close()

    assert anyio.run(run) == EXPECTED_BOTH


@pytest.mark.parametrize(
    ('code', 'output', 'reward', 'expected'),
    [
        (0, 'parsed\nF2P 1/1 P2P 7/7\nRESOLVED', (0, '1\n'), ('resolved', None)),
        (0, 'parsed\nF2P 0/1 P2P 7/7\nUNRESOLVED', (0, '0\n'), ('unresolved', 'F2P 0/1 P2P 7/7')),
        (
            0,
            'TEST_PATCH_APPLY_FAILED\nerror: patch failed',
            (0, '0'),
            ('unresolved', 'test patch did not apply over the model patch'),
        ),
        (
            0,
            'GRADER_PYTHON_UNAVAILABLE: the image has no Python >= 3.8',
            (0, '0'),
            ('error', 'the image has no Python >= 3.8 for grade.py'),
        ),
        (-1, '', (0, '0'), ('unresolved', 'verifier ran past 2400 s')),
        (1, 'boom', (1, 'cat: no such file'), ('error', 'no reward written (test.sh exit 1)')),
    ],
)
def test_rebench_status_from_verifier_output(
    code: int, output: str, reward: tuple[int, str], expected: tuple[str, str | None]
) -> None:
    assert rebench_status(code, output, reward, 2400) == expected


def test_rebench_grading_uploads_tests_and_patch_and_reads_the_reward(
    tmp_path: Path, fake_grade_sandbox: Callable[..., FakeGradeSandbox]
) -> None:
    rebench = parse_task(
        Path(__file__).parents[1] / 'fixtures/swe_rebench/0b01001001__spectree-64'
    )
    sandbox = fake_grade_sandbox(
        {
            'cat /logs/verifier/reward.txt': (0, '1\n'),
            'bash /tests/test.sh': (0, 'F2P 1/1 P2P 7/7'),
        }
    )
    status = anyio.run(
        grade_rebench_instance,
        _starter(sandbox),
        _task('0b01001001__spectree-64'),
        tmp_path,
        rebench,
    )
    result = {
        'status': status,
        'files': sorted(sandbox.files),
        'test_sh_ran': any(c == 'bash /tests/test.sh' for c in sandbox.commands),
        'terminated': sandbox.terminated,
    }
    assert result == {
        'status': ('resolved', None),
        'files': sorted(
            [
                CONTAINER_PATCH_FILE,
                '/tests/config.json',
                '/tests/grade.py',
                '/tests/test.patch',
                '/tests/test.sh',
            ]
        ),
        'test_sh_ran': True,
        'terminated': True,
    }


@pytest.mark.network
def test_rebench_gold_patch_resolves_and_unappliable_patch_does_not_on_daytona(
    tmp_path: Path,
) -> None:
    # Two real Daytona sandboxes on a quick SWE-rebench task; needs DAYTONA_API_KEY and the Hub
    # (HF_HUB_OFFLINE=0, HF_HUB_DISABLE_XET=1 in the Claude Code sandbox).
    from huggingface_hub import hf_hub_download

    instance_id = '0b01001001__spectree-64'
    rebench = fetch_task(instance_id, swe_rebench.REVISION)
    gold = Path(
        hf_hub_download(
            swe_rebench.REPO,
            f'tasks/{instance_id}/solution/gold.patch',
            repo_type='dataset',
            revision=swe_rebench.REVISION,
        )
    ).read_text()

    async def run() -> dict[str, tuple[str, str | None]]:
        root = AsyncDaytona()
        start = daytona_starter(root)
        try:
            return {
                'gold': await grade_rebench_instance(
                    start, _task(instance_id, patch=gold), tmp_path / 'gold', rebench
                ),
                'unappliable': await grade_rebench_instance(
                    start, _task(instance_id, patch=BROKEN_PATCH), tmp_path / 'broken', rebench
                ),
            }
        finally:
            await root.close()

    assert anyio.run(run) == {
        'gold': ('resolved', None),
        'unappliable': ('unresolved', 'patch did not apply (see run_instance.log)'),
    }


def test_newer_commits_lists_only_later_commits_off_heads_history(tmp_path: Path) -> None:
    def git(*args: str, date: str = '2022-12-28T15:41:59+01:00') -> str:
        env = {**os.environ, 'GIT_AUTHOR_DATE': date, 'GIT_COMMITTER_DATE': date,
               'GIT_CONFIG_GLOBAL': '/dev/null', 'GIT_CONFIG_NOSYSTEM': '1'}  # fmt: skip
        command = ['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *args]
        return subprocess.run(command, cwd=tmp_path, env=env, check=True, capture_output=True,
                              text=True).stdout.strip()  # fmt: skip

    git('init', '-q', '-b', 'main')
    git('commit', '-q', '--allow-empty', '-m', 'root', date='2020-01-01T00:00:00+00:00')
    git('checkout', '-q', '-b', 'old-side')
    git('commit', '-q', '--allow-empty', '-m', 'old side work', date='2020-06-01T00:00:00+00:00')
    git('checkout', '-q', 'main')
    git('commit', '-q', '--allow-empty', '-m', 'same-second ancestor')
    git('commit', '-q', '--allow-empty', '-m', 'base')
    git('commit', '-q', '--allow-empty', '-m', 'same-second descendant')
    git('commit', '-q', '--allow-empty', '-m', 'later fix', date='2023-01-05T10:00:00+01:00')
    git('checkout', '-q', '--detach', 'HEAD~2')
    out = subprocess.run(NEWER_COMMITS, shell=True, cwd=tmp_path, capture_output=True, text=True,
                         env={**os.environ, 'GIT_CONFIG_GLOBAL': '/dev/null'}).stdout  # fmt: skip
    assert [line.split(' ', 2)[2] for line in out.splitlines()] == [
        'later fix',
        'same-second descendant',
    ]
