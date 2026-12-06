import json
from pathlib import Path

from vtc.agent.grade import (
    GradeRecord,
    clear_failed_logs,
    grade_status,
    pending,
    prediction_rows,
)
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


def _report(log_dir: Path, instance_id: str, entry: dict) -> Path:
    log_dir.mkdir(parents=True)
    (log_dir / 'report.json').write_text(json.dumps({instance_id: entry}))
    return log_dir


def test_status_from_harness_reports(tmp_path: Path) -> None:
    resolved = _report(tmp_path / 'a', 'a', {'resolved': True})
    unresolved = _report(tmp_path / 'b', 'b', {'resolved': False})
    infra = _report(
        tmp_path / 'c',
        'c',
        {'resolved': False, 'infra_failure': True, 'infra_failure_reason': 'disk'},
    )
    ambiguous = _report(
        tmp_path / 'd',
        'd',
        {'resolved': False, 'infra_failure': False, 'infra_failure_reason': 'odd log'},
    )
    statuses = {
        'resolved': grade_status('a', PATCH, resolved),
        'unresolved': grade_status('b', PATCH, unresolved),
        'infra failure': grade_status('c', PATCH, infra),
        'ambiguous': grade_status('d', PATCH, ambiguous),
        'no report': grade_status('e', PATCH, tmp_path / 'e'),
        'empty patch': grade_status('f', '  \n', tmp_path / 'f'),
    }
    assert statuses == {
        'resolved': ('resolved', None),
        'unresolved': ('unresolved', None),
        'infra failure': ('error', 'harness infra failure: disk'),
        'ambiguous': ('unresolved', 'odd log'),
        'no report': ('error', 'no report.json in e (see run_instance.log)'),
        'empty patch': ('empty_patch', None),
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


def test_clear_failed_logs_keeps_reported_instances(tmp_path: Path) -> None:
    _report(tmp_path / 'done', 'done', {'resolved': True})
    (tmp_path / 'failed').mkdir()
    clear_failed_logs(tmp_path, ['done', 'failed', 'never_run'])
    assert sorted(p.name for p in tmp_path.iterdir()) == ['done']


def test_prediction_rows_name_the_run() -> None:
    assert prediction_rows('r-s1', [_task('a')]) == [
        {'instance_id': 'a', 'model_name_or_path': 'r-s1', 'model_patch': PATCH}
    ]
