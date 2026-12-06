from pathlib import Path

import anyio
import modal
import pytest
from swebench.harness.utils import load_swebench_dataset, make_test_spec

from vtc.agent.grade import GradeRecord, grade_instance, pending, status_from_report
from vtc.agent.records import TaskRecord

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


@pytest.mark.network
def test_reference_patch_resolves_and_unappliable_patch_does_not(tmp_path: Path) -> None:
    # Two real Modal sandboxes (4 CPUs, a few minutes) on a quick Django instance; needs Modal
    # credentials and the SWE-bench/SWE-bench_Verified dataset.
    instance_id = 'django__django-11119'
    row = load_swebench_dataset('SWE-bench/SWE-bench_Verified', 'test', [instance_id])[0]
    spec = make_test_spec(dict(row))
    broken = (
        'diff --git a/no_such_file.py b/no_such_file.py\n'
        '--- a/no_such_file.py\n+++ b/no_such_file.py\n@@ -1 +1 @@\n-a\n+b\n'
    )

    async def grade_both() -> dict[str, tuple[str, str | None]]:
        app = await modal.App.lookup.aio('vtc-tests', create_if_missing=True)
        reference = _task(instance_id, patch=row['patch'])
        unappliable = _task(instance_id, patch=broken)
        return {
            'reference': await grade_instance(app, reference, spec, tmp_path / 'reference'),
            'unappliable': await grade_instance(app, unappliable, spec, tmp_path / 'broken'),
        }

    assert anyio.run(grade_both) == {
        'reference': ('resolved', None),
        'unappliable': ('unresolved', 'patch did not apply (see run_instance.log)'),
    }
