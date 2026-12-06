import json
import shutil
import subprocess
import sys
from collections.abc import Iterable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict

from vtc.agent.records import TaskRecord
from vtc.agent.run import (
    PACKAGE_ROOT,
    RUNS_DIR,
    SANDBOX_USD_PER_CORE_SECOND,
    RunConfig,
    TaskSubset,
    git_state,
    load_yaml_model,
)

HARNESS = f'swebench {version("swebench")} (modal)'
TEST_TIMEOUT_SECONDS = 1800  # the harness's default per-instance test timeout
# The harness sizes its grading sandboxes itself: 4 CPUs (modal_eval/run_evaluation_modal.py),
# memory left at Modal's default. The cost cap counts the CPUs only.
GRADE_CPUS = 4
GRADE_WORKERS = 8

type GradeStatus = Literal['resolved', 'unresolved', 'empty_patch', 'error']


class GradeRecord(BaseModel):
    """The SWE-bench grade of one instance of one run. Written by `vtc grade`."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: str
    instance_id: str
    status: GradeStatus
    resolved: bool
    harness: str
    git_sha: str  # of the grading code
    git_dirty: bool
    note: str | None  # the harness's reason for an error or an ambiguous unresolved
    report: str | None  # path relative to the run directory


def grade(
    config_path: Path, seed: int, max_tasks: int, dry_run: bool, allow_dirty: bool
) -> list[GradeRecord]:
    """Grade a run's finished instances with the SWE-bench harness on Modal; resumable."""
    config = load_yaml_model(RunConfig, config_path)
    subset = load_yaml_model(TaskSubset, PACKAGE_ROOT / config.tasks)
    run_id = f'{config.id}-s{seed}'
    run_dir = RUNS_DIR / run_id
    tasks = read_records(TaskRecord, run_dir / 'records')
    grades = read_records(GradeRecord, run_dir / 'grades')
    todo = pending(subset.instance_ids, tasks, grades, max_tasks)
    to_test = [t for t in todo if t.patch.strip()]
    cap = len(to_test) * GRADE_CPUS * TEST_TIMEOUT_SECONDS * SANDBOX_USD_PER_CORE_SECOND
    logger.info(
        f'{run_id}: {len(todo)} to grade ({len(to_test)} in sandboxes, '
        f'{len(todo) - len(to_test)} empty patches), {len(grades)} graded, '
        f'{len(subset.instance_ids) - len(tasks)} without a run record; '
        f'sandbox cost cap ${cap:.2f} (CPU only)'
    )
    if dry_run or not todo:
        return []
    git_sha, git_dirty = git_state()
    if git_dirty and not allow_dirty:
        raise SystemExit(
            'the git tree is dirty: commit first, or pass --allow-dirty (exploratory)'
        )
    grading_dir = run_dir / 'grading'
    logs_dir = grading_dir / 'logs' / 'run_evaluation' / run_id / run_id
    clear_failed_logs(logs_dir, [t.instance_id for t in to_test])
    if to_test:
        run_harness(subset, run_id, grading_dir, to_test)
    new = [
        grade_record(task, logs_dir / task.instance_id, run_dir, git_sha, git_dirty)
        for task in todo
    ]
    for record in new:
        path = run_dir / 'grades' / f'{record.instance_id}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.model_dump_json(indent=2) + '\n')
    log_grade_summary(subset, tasks, read_records(GradeRecord, run_dir / 'grades'))
    return new


def pending(
    instance_ids: Sequence[str],
    tasks: dict[str, TaskRecord],
    grades: dict[str, GradeRecord],
    max_tasks: int,
) -> list[TaskRecord]:
    """Run records still to grade, in subset order: finished without an infrastructure error, and
    not yet graded (or graded with an error)."""
    todo = [
        tasks[i]
        for i in instance_ids
        if i in tasks
        and tasks[i].error is None
        and (i not in grades or grades[i].status == 'error')
    ]
    return todo[:max_tasks]


def clear_failed_logs(logs_dir: Path, instance_ids: Iterable[str]) -> None:
    """Remove log dirs without a report.json: the harness skips any instance with a log dir."""
    for instance_id in instance_ids:
        log_dir = logs_dir / instance_id
        if log_dir.exists() and not (log_dir / 'report.json').exists():
            shutil.rmtree(log_dir)


def run_harness(
    subset: TaskSubset, run_id: str, grading_dir: Path, tasks: Sequence[TaskRecord]
) -> None:
    # The harness writes logs/ and its report into its working directory, so it runs as a
    # subprocess inside the run's own folder.
    grading_dir.mkdir(parents=True, exist_ok=True)
    predictions = grading_dir / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(p) + '\n' for p in prediction_rows(run_id, tasks)))
    command = [
        sys.executable,
        '-m',
        'swebench.harness.run_evaluation',
        '--dataset_name',
        subset.dataset,
        '--split',
        subset.split,
        '--predictions_path',
        str(predictions),
        '--run_id',
        run_id,
        '--max_workers',
        str(GRADE_WORKERS),
        '--timeout',
        str(TEST_TIMEOUT_SECONDS),
        '--modal',
        'true',
        '--instance_ids',
        *(t.instance_id for t in tasks),
    ]
    logger.info(f'grading {len(tasks)} instances with {HARNESS}')
    subprocess.run(command, cwd=grading_dir, check=True)


def prediction_rows(run_id: str, tasks: Sequence[TaskRecord]) -> list[dict[str, str]]:
    return [
        {'instance_id': t.instance_id, 'model_name_or_path': run_id, 'model_patch': t.patch}
        for t in tasks
    ]


def grade_record(
    task: TaskRecord, log_dir: Path, run_dir: Path, git_sha: str, git_dirty: bool
) -> GradeRecord:
    status, note = grade_status(task.instance_id, task.patch, log_dir)
    report = log_dir / 'report.json'
    return GradeRecord(
        run_id=task.run_id,
        instance_id=task.instance_id,
        status=status,
        resolved=status == 'resolved',
        harness=HARNESS,
        git_sha=git_sha,
        git_dirty=git_dirty,
        note=note,
        report=str(report.relative_to(run_dir)) if report.exists() else None,
    )


def grade_status(instance_id: str, patch: str, log_dir: Path) -> tuple[GradeStatus, str | None]:
    """The grade from the harness's per-instance report.json.

    An environment fault the harness flags (`infra_failure`) is an error to regrade, not an
    unresolved instance; its reason is kept either way.
    """
    if not patch.strip():
        return 'empty_patch', None
    report = log_dir / 'report.json'
    if not report.exists():
        return 'error', f'no report.json in {log_dir.name} (see run_instance.log)'
    entry = json.loads(report.read_text())[instance_id]
    reason = entry.get('infra_failure_reason')
    if entry.get('infra_failure'):
        return 'error', f'harness infra failure: {reason}'
    return ('resolved' if entry['resolved'] is True else 'unresolved'), reason


def read_records[R: BaseModel](cls: type[R], directory: Path) -> dict[str, R]:
    if not directory.exists():
        return {}
    records = [cls.model_validate_json(p.read_text()) for p in sorted(directory.glob('*.json'))]
    return {getattr(r, 'instance_id'): r for r in records}


def log_grade_summary(
    subset: TaskSubset, tasks: dict[str, TaskRecord], grades: dict[str, GradeRecord]
) -> None:
    counts: dict[str, int] = {}
    for g in grades.values():
        counts[g.status] = counts.get(g.status, 0) + 1
    resolved = counts.get('resolved', 0)
    graded = len(grades) - counts.get('error', 0)
    overflow = sum(
        1
        for i, g in grades.items()
        if not g.resolved and tasks[i].exit_status == 'ContextOverflow'
    )
    logger.info(
        f'resolved {resolved} of {graded} graded ({len(subset.instance_ids)} in the subset); '
        f'statuses {counts}; unresolved by context overflow {overflow}'
    )
