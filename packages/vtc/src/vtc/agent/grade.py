import json
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import anyio
import modal
from loguru import logger
from pydantic import BaseModel, ConfigDict
from swebench.harness.constants import CONTAINER_PATCH_FILE
from swebench.harness.grading import get_eval_report
from swebench.harness.run_evaluation import GIT_APPLY_CMDS
from swebench.harness.utils import load_swebench_dataset, make_test_spec
from swebench.image_builder.constants import CONTAINER_WORKDIR
from swebench.types import TestSpec
from tqdm import tqdm

from vtc.agent.records import TaskRecord
from vtc.agent.run import (
    PACKAGE_ROOT,
    RUNS_DIR,
    RunConfig,
    Sandbox,
    TaskSubset,
    git_state,
    load_yaml_model,
    sandbox_usd,
    terminate_sandboxes,
)

# swebench 5.0.2's own Modal path is broken (it builds images from scripts its TestSpec no longer
# has), so `vtc grade` runs the steps of its Docker `run_instance` in Modal sandboxes started from
# the same prebuilt images; patch application, eval script and grading are swebench's.
HARNESS = f'swebench {version("swebench")} grading, vtc Modal runner'
GRADE_APP = 'vtc-grade'
TEST_TIMEOUT_SECONDS = 1800  # the harness's default per-instance test timeout
TIMEOUT_EXIT_CODE = 124  # coreutils `timeout`
# 4 CPUs as swebench's Modal runner; memory is a request, not a limit.
GRADE_SANDBOX = Sandbox(
    cpu=4, memory_mib=4096, runtime_timeout_seconds=TEST_TIMEOUT_SECONDS + 1200
)
GRADE_WORKERS = 8
EVAL_SCRIPT = '/eval.sh'
GIT_DIFF = 'git -c core.fileMode=false diff'
# swebench 5 grades from datasets carrying each instance's image, eval script and log parser. The
# agent ran on the original dataset; the regraded one has the same instances, problem statements,
# patches and test lists (checked for swebench-verified-100 on 2026-12-06).
GRADING_DATASETS = {'princeton-nlp/SWE-bench_Verified': 'SWE-bench/SWE-bench_Verified'}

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
    note: str | None  # why: an error, an ambiguous unresolved, a patch that didn't apply
    report: str | None  # path relative to the run directory
    # From sandbox request to termination; None for empty patches and older records.
    sandbox_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class Outcome:
    status: GradeStatus
    note: str | None
    sandbox_seconds: float | None


def grade(
    config_path: Path,
    seed: int,
    max_tasks: int,
    dry_run: bool,
    allow_dirty: bool,
    runs_dir: Path = RUNS_DIR,
) -> list[GradeRecord]:
    """Grade a run's finished instances with SWE-bench's grading on Modal; resumable.

    ``runs_dir`` is where the run's folder lives (experiments keep theirs in their own folder).
    """
    config = load_yaml_model(RunConfig, config_path)
    subset = load_yaml_model(TaskSubset, PACKAGE_ROOT / config.tasks)
    run_id = f'{config.id}-s{seed}'
    run_dir = runs_dir / run_id
    tasks = read_records(TaskRecord, run_dir / 'records')
    grades = read_records(GradeRecord, run_dir / 'grades')
    todo = pending(subset.instance_ids, tasks, grades, max_tasks)
    to_test = [t for t in todo if t.patch.strip()]
    cap = len(to_test) * sandbox_usd(GRADE_SANDBOX, GRADE_SANDBOX.runtime_timeout_seconds)
    logger.info(
        f'{run_id}: {len(todo)} to grade ({len(to_test)} in sandboxes, '
        f'{len(todo) - len(to_test)} empty patches), {len(grades)} graded, '
        f'{len(subset.instance_ids) - len(tasks)} without a run record; '
        f'sandbox cost cap ${cap:.2f}'
    )
    if dry_run or not todo:
        return []
    git_sha, git_dirty = git_state()
    if git_dirty and not allow_dirty:
        raise SystemExit(
            'the git tree is dirty: commit first, or pass --allow-dirty (exploratory)'
        )

    def save(task: TaskRecord, outcome: Outcome) -> GradeRecord:
        record = grade_record(task, outcome, run_dir, git_sha, git_dirty)
        path = run_dir / 'grades' / f'{task.instance_id}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.model_dump_json(indent=2) + '\n')
        return record

    new = [save(t, Outcome('empty_patch', None, None)) for t in todo if not t.patch.strip()]
    if to_test:
        dataset = GRADING_DATASETS[subset.dataset]
        specs = load_test_specs(dataset, subset.split, [t.instance_id for t in to_test])
        try:
            new += anyio.run(grade_instances, to_test, specs, run_dir, save)
        finally:
            stopped = terminate_sandboxes({'vtc_grade': run_id}, app_name=GRADE_APP)
            if stopped:
                logger.warning(f'terminated {stopped} grading sandboxes left running')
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


def load_test_specs(dataset: str, split: str, instance_ids: Sequence[str]) -> dict[str, TestSpec]:
    rows = load_swebench_dataset(dataset, split, list(instance_ids))
    specs = {row['instance_id']: make_test_spec(dict(row)) for row in rows}
    with_assets = [i for i, spec in specs.items() if spec.image_assets]
    # Docker's run_instance stages these (multimodal baselines); this runner doesn't.
    assert not with_assets, f'instances with image assets are not supported: {with_assets}'
    return specs


async def grade_instances(
    tasks: Sequence[TaskRecord],
    specs: dict[str, TestSpec],
    run_dir: Path,
    save: Callable[[TaskRecord, Outcome], GradeRecord],
) -> list[GradeRecord]:
    app = await modal.App.lookup.aio(GRADE_APP, create_if_missing=True)
    limiter = anyio.CapacityLimiter(GRADE_WORKERS)
    records: list[GradeRecord] = []
    with tqdm(total=len(tasks), desc='grading', unit='instance') as bar:

        async def grade_one(task: TaskRecord) -> None:
            async with limiter:
                out_dir = run_dir / 'grading' / task.instance_id
                outcome = await timed_grade(app, task, specs[task.instance_id], out_dir)
            record = save(task, outcome)
            note = f' ({record.note})' if record.note else ''
            logger.info(f'{task.instance_id}: {record.status}{note}')
            records.append(record)
            bar.update(1)

        async with anyio.create_task_group() as group:
            for task in tasks:
                group.start_soon(grade_one, task)
    return records


async def timed_grade(app: modal.App, task: TaskRecord, spec: TestSpec, out_dir: Path) -> Outcome:
    """Grade one instance; a failure becomes an `error` grade (regraded later), not a crash."""
    start = time.monotonic()
    try:
        status, note = await grade_instance(app, task, spec, out_dir)
    except Exception as e:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'error.txt').write_text(traceback.format_exc())
        status, note = 'error', f'{type(e).__name__}: {e} (see error.txt)'
    return Outcome(status, note, round(time.monotonic() - start, 1))


async def grade_instance(
    app: modal.App, task: TaskRecord, spec: TestSpec, out_dir: Path
) -> tuple[GradeStatus, str | None]:
    """swebench 5's Docker `run_instance`, step by step, in a Modal sandbox."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'patch.diff').write_text(task.patch)
    (out_dir / 'eval.sh').write_text(spec.eval_script)
    sandbox = await modal.Sandbox.create.aio(
        app=app,
        image=modal.Image.from_registry(spec.image),
        cpu=GRADE_SANDBOX.cpu,
        memory=GRADE_SANDBOX.memory_mib,
        timeout=int(GRADE_SANDBOX.runtime_timeout_seconds),
        workdir=CONTAINER_WORKDIR,
        tags={'vtc_grade': task.run_id, 'vtc_instance': task.instance_id},
    )
    log: list[str] = [f'sandbox {sandbox.object_id}, image {spec.image}']
    try:
        if not await apply_patch(sandbox, task.patch, log):
            return 'unresolved', 'patch did not apply (see run_instance.log)'
        log.append('git diff before tests:\n' + (await shell(sandbox, GIT_DIFF))[1])
        await sandbox.filesystem.write_text.aio(spec.eval_script, EVAL_SCRIPT)
        code, output = await shell(
            sandbox,
            f'timeout {TEST_TIMEOUT_SECONDS} /bin/bash {EVAL_SCRIPT}',
            timeout=TEST_TIMEOUT_SECONDS + 300,
        )
        log.append('git diff after tests:\n' + (await shell(sandbox, GIT_DIFF))[1])
    finally:
        await sandbox.terminate.aio()
        (out_dir / 'run_instance.log').write_text('\n\n'.join(log) + '\n')
    test_output = out_dir / 'test_output.txt'
    # -1: Modal's exec deadline, if `timeout` itself failed to stop the tests.
    if code in (TIMEOUT_EXIT_CODE, -1):
        # The line Docker's run_instance appends, which swebench's log classifier recognizes.
        test_output.write_text(
            f'{output}\n\nTimeout error: {TEST_TIMEOUT_SECONDS} seconds exceeded.'
        )
        return 'unresolved', f'tests timed out after {TEST_TIMEOUT_SECONDS} s'
    test_output.write_text(output)
    prediction = {
        'instance_id': task.instance_id,
        'model_name_or_path': task.run_id,
        'model_patch': task.patch,
    }
    report = get_eval_report(spec, prediction, str(test_output), include_tests_status=True)
    (out_dir / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return status_from_report(report[task.instance_id])


async def apply_patch(sandbox: modal.Sandbox, patch: str, log: list[str]) -> bool:
    """swebench's patch commands in order, from a clean tree each time; the last check catches a
    patch left fully applied by a command that still failed."""
    await sandbox.filesystem.write_text.aio(patch, CONTAINER_PATCH_FILE)
    for attempt, command in enumerate(GIT_APPLY_CMDS):
        if attempt:
            await shell(sandbox, 'git checkout -- . ; git clean -fd')
        code, output = await shell(sandbox, f'{command} {CONTAINER_PATCH_FILE}')
        log.append(f'$ {command} (exit {code})\n{output}')
        if code == 0:
            return True
    code, output = await shell(sandbox, f'git apply --check --reverse {CONTAINER_PATCH_FILE}')
    log.append(f'$ git apply --check --reverse (exit {code})\n{output}')
    return code == 0


async def shell(
    sandbox: modal.Sandbox, command: str, timeout: int | None = None
) -> tuple[int, str]:
    """Exit code and combined output, as Docker's exec_run gives them."""
    process = await sandbox.exec.aio(
        'bash', '-c', f'( {command} ) 2>&1', timeout=timeout, workdir=CONTAINER_WORKDIR
    )
    output = await process.stdout.read.aio()
    return await process.wait.aio(), output


def status_from_report(entry: dict[str, object]) -> tuple[GradeStatus, str | None]:
    """The grade from swebench's report for one instance.

    An environment fault swebench flags (`infra_failure`) is an error to regrade, not an
    unresolved instance; its reason is kept either way.
    """
    reason = entry.get('infra_failure_reason')
    note = None if reason is None else str(reason)
    if entry.get('infra_failure'):
        return 'error', f'infra failure: {note}'
    return ('resolved' if entry['resolved'] is True else 'unresolved'), note


def grade_record(
    task: TaskRecord, outcome: Outcome, run_dir: Path, git_sha: str, git_dirty: bool
) -> GradeRecord:
    report = run_dir / 'grading' / task.instance_id / 'report.json'
    return GradeRecord(
        run_id=task.run_id,
        instance_id=task.instance_id,
        status=outcome.status,
        resolved=outcome.status == 'resolved',
        harness=HARNESS,
        git_sha=git_sha,
        git_dirty=git_dirty,
        note=outcome.note,
        report=str(report.relative_to(run_dir)) if report.exists() else None,
        sandbox_seconds=outcome.sandbox_seconds,
    )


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
    seconds = sum(g.sandbox_seconds or 0 for g in grades.values())
    logger.info(
        f'resolved {resolved} of {graded} graded ({len(subset.instance_ids)} in the subset); '
        f'statuses {counts}; unresolved by context overflow {overflow}; sandboxes '
        f'{seconds:.0f} s, estimated ${sandbox_usd(GRADE_SANDBOX, seconds):.2f} '
        '(wall time; not from a bill)'
    )
