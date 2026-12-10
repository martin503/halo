import functools
import json
import math
import os
import shlex
import time
import traceback
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal, Protocol

import anyio
import modal
from daytona import AsyncDaytona
from daytona.v0 import (
    AsyncSandbox,
    CreateSandboxFromImageParams,
    DaytonaNotFoundError,
    DaytonaProcessExecutionTimeoutError,
    Resources,
)
from loguru import logger
from pydantic import BaseModel, ConfigDict
from swebench.harness.constants import CONTAINER_PATCH_FILE
from swebench.harness.grading import get_eval_report
from swebench.harness.run_evaluation import GIT_APPLY_CMDS
from swebench.harness.utils import load_swebench_dataset, make_test_spec
from swebench.image_builder.constants import CONTAINER_WORKDIR
from swebench.types import TestSpec
from tqdm import tqdm

from vtc.agent import daytona_sandbox
from vtc.agent.daytona_sandbox import delete_labeled_sandboxes
from vtc.agent.proxy import route_daytona_through_proxy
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
from vtc.tasks import swe_rebench
from vtc.tasks.swe_rebench import SweRebenchTask, fetch_task

# swebench 5.0.2's own Modal path is broken (it builds images from scripts its TestSpec no longer
# has), so `vtc grade` runs the steps of its Docker `run_instance` in sandboxes (Modal or Daytona,
# the run's own backend) started from the same prebuilt images; patch application, eval script and
# grading are swebench's.
HARNESS = {
    'modal': f'swebench {version("swebench")} grading, vtc Modal runner',
    'daytona': f'swebench {version("swebench")} grading, vtc Daytona runner',
}
GRADE_APP = 'vtc-grade'
TEST_TIMEOUT_SECONDS = 1800  # the harness's default per-instance test timeout
TIMEOUT_EXIT_CODE = 124  # coreutils `timeout`
# 4 CPUs as swebench's Modal runner; memory is a request, not a limit.
GRADE_SANDBOX = Sandbox(
    cpu=4, memory_mib=4096, runtime_timeout_seconds=TEST_TIMEOUT_SECONDS + 1200
)
# Daytona: the same shape in whole units; the network stays open, as in swebench's harness and the
# Modal runner (test suites may touch it), unlike the agent's sandboxes.
DAYTONA_GRADE_CPU, DAYTONA_GRADE_MEMORY_GIB, DAYTONA_GRADE_DISK_GIB = 4, 4, 10
DAYTONA_COMMAND_SECONDS = 600  # commands other than the eval script (patching, git diff)
GRADE_WORKERS = 8
EVAL_SCRIPT = '/eval.sh'
# Where Harbor puts a SWE-rebench task's tests/ and where its test.sh writes the verdict.
REBENCH_TESTS = '/tests'
REBENCH_VERIFIER = '/logs/verifier'
GIT_DIFF = 'git -c core.fileMode=false diff'
# Commits that a ref reaches, HEAD (the task's base commit) doesn't, and that are not older than
# HEAD: the agent saw the same image, so any line here is a later change it could have read from
# git history. `--not HEAD` keeps out HEAD's ancestors, which a rebase leaves with HEAD's own date.
NEWER_COMMITS = (
    'git log --all --not HEAD --format="%H %cI %s" --since="$(git log -1 --format=%cI HEAD)"; true'
)
NEWER_COMMITS_FILE = 'newer_commits.txt'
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


class GradeSandbox(Protocol):
    """The few operations grading needs from one instance's sandbox."""

    @property
    def name(self) -> str: ...

    async def shell(self, command: str, timeout: int | None = None) -> tuple[int, str]:
        """Exit code and combined output, as Docker's exec_run gives them, run in the task's
        working directory; -1 when the sandbox's own deadline stopped the command."""
        ...

    async def write_bytes(self, data: bytes, path: str) -> None: ...

    async def terminate(self) -> None: ...


# (task, image, working directory) -> a started sandbox.
type StartSandbox = Callable[[TaskRecord, str, str], Awaitable[GradeSandbox]]
# One instance's grading steps in a sandbox it starts: (status, note).
type GradeOne = Callable[
    [StartSandbox, TaskRecord, Path], Awaitable[tuple['GradeStatus', str | None]]
]


def grade(
    config_path: Path,
    seed: int,
    max_tasks: int,
    dry_run: bool,
    allow_dirty: bool,
    runs_dir: Path = RUNS_DIR,
) -> list[GradeRecord]:
    """Grade a run's finished instances in sandboxes of the run's own backend (Modal or Daytona):
    swebench's grading for SWE-bench, the task's own Harbor verifier for SWE-rebench; resumable.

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
    backend = config.sandbox.backend
    cap = len(to_test) * grade_usd(backend, GRADE_SANDBOX.runtime_timeout_seconds)
    logger.info(
        f'{run_id}: {len(todo)} to grade ({len(to_test)} in {backend} sandboxes, '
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
        record = grade_record(task, outcome, run_dir, git_sha, git_dirty, HARNESS[backend])
        path = run_dir / 'grades' / f'{task.instance_id}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.model_dump_json(indent=2) + '\n')
        return record

    new = [save(t, Outcome('empty_patch', None, None)) for t in todo if not t.patch.strip()]
    if backend == 'daytona' and route_daytona_through_proxy(os.environ):
        logger.info('Daytona requests through the configured proxy')
    if to_test:
        graders = task_graders(subset, [t.instance_id for t in to_test])
        try:
            new += anyio.run(grade_on, backend, to_test, graders, run_dir, save)
        finally:
            labels = {'vtc_grade': run_id}
            if backend == 'daytona':
                stopped = delete_labeled_sandboxes(labels)
            else:
                stopped = terminate_sandboxes(labels, app_name=GRADE_APP)
            if stopped:
                logger.warning(f'stopped {stopped} grading sandboxes left running')
    log_grade_summary(subset, tasks, read_records(GradeRecord, run_dir / 'grades'), backend)
    from vtc.agent.checks import check  # imports this module

    check(config_path, seed, rebuild=False, runs_dir=runs_dir)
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


def task_graders(subset: TaskSubset, instance_ids: Sequence[str]) -> dict[str, GradeOne]:
    """Each instance's grading steps: the task's Harbor verifier for SWE-rebench, swebench's
    for SWE-bench."""
    if subset.dataset == swe_rebench.REPO:
        assert subset.revision is not None, 'the subset validator requires a revision'
        revision = subset.revision
        return {
            i: functools.partial(grade_rebench_instance, rebench=fetch_task(i, revision))
            for i in instance_ids
        }
    specs = load_test_specs(GRADING_DATASETS[subset.dataset], subset.split, instance_ids)
    return {i: functools.partial(grade_instance, spec=specs[i]) for i in instance_ids}


def load_test_specs(dataset: str, split: str, instance_ids: Sequence[str]) -> dict[str, TestSpec]:
    rows = load_swebench_dataset(dataset, split, list(instance_ids))
    specs = {row['instance_id']: make_test_spec(dict(row)) for row in rows}
    with_assets = [i for i, spec in specs.items() if spec.image_assets]
    # Docker's run_instance stages these (multimodal baselines); this runner doesn't.
    assert not with_assets, f'instances with image assets are not supported: {with_assets}'
    return specs


async def grade_on(
    backend: Literal['modal', 'daytona'],
    tasks: Sequence[TaskRecord],
    graders: dict[str, GradeOne],
    run_dir: Path,
    save: Callable[[TaskRecord, Outcome], GradeRecord],
) -> list[GradeRecord]:
    """Grade the tasks in sandboxes of this backend."""
    if backend == 'modal':
        app = await modal.App.lookup.aio(GRADE_APP, create_if_missing=True)
        return await grade_instances(modal_starter(app), tasks, graders, run_dir, save)
    root = AsyncDaytona()
    try:
        return await grade_instances(daytona_starter(root), tasks, graders, run_dir, save)
    finally:
        await root.close()


async def grade_instances(
    start: StartSandbox,
    tasks: Sequence[TaskRecord],
    graders: dict[str, GradeOne],
    run_dir: Path,
    save: Callable[[TaskRecord, Outcome], GradeRecord],
) -> list[GradeRecord]:
    limiter = anyio.CapacityLimiter(GRADE_WORKERS)
    records: list[GradeRecord] = []
    with tqdm(total=len(tasks), desc='grading', unit='instance') as bar:

        async def run_one(task: TaskRecord) -> None:
            async with limiter:
                out_dir = run_dir / 'grading' / task.instance_id
                outcome = await timed_grade(graders[task.instance_id], start, task, out_dir)
            record = save(task, outcome)
            note = f' ({record.note})' if record.note else ''
            logger.info(f'{task.instance_id}: {record.status}{note}')
            records.append(record)
            bar.update(1)

        async with anyio.create_task_group() as group:
            for task in tasks:
                group.start_soon(run_one, task)
    return records


async def timed_grade(
    grade_one: GradeOne, start: StartSandbox, task: TaskRecord, out_dir: Path
) -> Outcome:
    """Grade one instance; a failure becomes an `error` grade (regraded later), not a crash."""
    began = time.monotonic()
    try:
        status, note = await grade_one(start, task, out_dir)
    except Exception as e:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / 'error.txt').write_text(traceback.format_exc())
        status, note = 'error', f'{type(e).__name__}: {e} (see error.txt)'
    return Outcome(status, note, round(time.monotonic() - began, 1))


async def grade_instance(
    start: StartSandbox, task: TaskRecord, out_dir: Path, spec: TestSpec
) -> tuple[GradeStatus, str | None]:
    """swebench 5's Docker `run_instance`, step by step, in a sandbox."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'patch.diff').write_text(task.patch)
    (out_dir / 'eval.sh').write_text(spec.eval_script)
    sandbox = await start(task, spec.image, CONTAINER_WORKDIR)
    log: list[str] = [f'sandbox {sandbox.name}, image {spec.image}']
    try:
        if not await apply_patch(sandbox, task.patch, log):
            return 'unresolved', 'patch did not apply (see run_instance.log)'
        log.append('git diff before tests:\n' + (await sandbox.shell(GIT_DIFF))[1])
        await sandbox.write_bytes(spec.eval_script.encode(), EVAL_SCRIPT)
        code, output = await sandbox.shell(
            f'timeout {TEST_TIMEOUT_SECONDS} /bin/bash {EVAL_SCRIPT}',
            timeout=TEST_TIMEOUT_SECONDS + 300,
        )
        log.append('git diff after tests:\n' + (await sandbox.shell(GIT_DIFF))[1])
    finally:
        await sandbox.terminate()
        (out_dir / 'run_instance.log').write_text('\n\n'.join(log) + '\n')
    test_output = out_dir / 'test_output.txt'
    # -1: the sandbox's own exec deadline, if `timeout` itself failed to stop the tests.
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


async def grade_rebench_instance(
    start: StartSandbox, task: TaskRecord, out_dir: Path, rebench: SweRebenchTask
) -> tuple[GradeStatus, str | None]:
    """A SWE-rebench V2.1 task's own Harbor verifier: the model's patch applied in the task's
    working directory (swebench's commands), tests/ uploaded to /tests, `bash /tests/test.sh`,
    which applies the test patch, runs the tests and grades them into /logs/verifier/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'patch.diff').write_text(task.patch)
    sandbox = await start(task, rebench.docker_image, rebench.workdir)
    log: list[str] = [f'sandbox {sandbox.name}, image {rebench.docker_image}']
    try:
        code, newer = await sandbox.shell(NEWER_COMMITS)
        (out_dir / NEWER_COMMITS_FILE).write_text(f'exit {code}\n{newer}')
        if not await apply_patch(sandbox, task.patch, log):
            return 'unresolved', 'patch did not apply (see run_instance.log)'
        await sandbox.shell(f'mkdir -p {REBENCH_TESTS}')
        for path in sorted(rebench.tests_dir.iterdir()):
            await sandbox.write_bytes(path.read_bytes(), f'{REBENCH_TESTS}/{path.name}')
        timeout = int(rebench.verifier_timeout_seconds)
        code, output = await sandbox.shell(f'bash {REBENCH_TESTS}/test.sh', timeout=timeout)
        verifier = {
            name: (await sandbox.shell(f'cat {REBENCH_VERIFIER}/{name}'))
            for name in ('reward.txt', 'report.json', 'test_output.log')
        }
    finally:
        await sandbox.terminate()
        (out_dir / 'run_instance.log').write_text('\n\n'.join(log) + '\n')
    (out_dir / 'test_sh_output.txt').write_text(output)
    for name, (read, text) in verifier.items():
        if read == 0:
            (out_dir / name).write_text(text)
    return rebench_status(code, output, verifier['reward.txt'], timeout)


def rebench_status(
    code: int, output: str, reward: tuple[int, str], timeout: int
) -> tuple[GradeStatus, str | None]:
    """The grade from a Harbor verifier run: test.sh's own output and its reward file."""
    if code == -1:
        return 'unresolved', f'verifier ran past {timeout} s'
    if 'GRADER_PYTHON_UNAVAILABLE' in output:
        return 'error', 'the image has no Python >= 3.8 for grade.py'
    if 'TEST_PATCH_APPLY_FAILED' in output:
        # Harbor scores it 0: the model's patch conflicts with the test patch.
        return 'unresolved', 'test patch did not apply over the model patch'
    read, text = reward
    if read != 0 or text.strip() not in ('0', '1'):
        return 'error', f'no reward written (test.sh exit {code})'
    if text.strip() == '1':
        return 'resolved', None
    return 'unresolved', next((ln for ln in output.splitlines() if ln.startswith('F2P ')), None)


async def apply_patch(sandbox: GradeSandbox, patch: str, log: list[str]) -> bool:
    """swebench's patch commands in order, from a clean tree each time; the last check catches a
    patch left fully applied by a command that still failed."""
    await sandbox.write_bytes(patch.encode(), CONTAINER_PATCH_FILE)
    for attempt, command in enumerate(GIT_APPLY_CMDS):
        if attempt:
            await sandbox.shell('git checkout -- . ; git clean -fd')
        code, output = await sandbox.shell(f'{command} {CONTAINER_PATCH_FILE}')
        log.append(f'$ {command} (exit {code})\n{output}')
        if code == 0:
            return True
    code, output = await sandbox.shell(f'git apply --check --reverse {CONTAINER_PATCH_FILE}')
    log.append(f'$ git apply --check --reverse (exit {code})\n{output}')
    return code == 0


def modal_starter(app: modal.App) -> StartSandbox:
    async def start(task: TaskRecord, image: str, workdir: str) -> GradeSandbox:
        sandbox = await modal.Sandbox.create.aio(
            app=app,
            image=modal.Image.from_registry(image),
            cpu=GRADE_SANDBOX.cpu,
            memory=GRADE_SANDBOX.memory_mib,
            timeout=int(GRADE_SANDBOX.runtime_timeout_seconds),
            workdir=workdir,
            tags={'vtc_grade': task.run_id, 'vtc_instance': task.instance_id},
        )
        return ModalGradeSandbox(sandbox, workdir)

    return start


@dataclass(frozen=True, slots=True)
class ModalGradeSandbox(GradeSandbox):
    sandbox: modal.Sandbox
    workdir: str

    @property
    def name(self) -> str:
        return f'modal {self.sandbox.object_id}'

    async def shell(self, command: str, timeout: int | None = None) -> tuple[int, str]:
        process = await self.sandbox.exec.aio(
            'bash', '-c', f'( {command} ) 2>&1', timeout=timeout, workdir=self.workdir
        )
        output = await process.stdout.read.aio()
        return await process.wait.aio(), output

    async def write_bytes(self, data: bytes, path: str) -> None:
        await self.sandbox.filesystem.write_bytes.aio(data, path)

    async def terminate(self) -> None:
        await self.sandbox.terminate.aio()


def daytona_starter(root: AsyncDaytona) -> StartSandbox:
    async def start(task: TaskRecord, image: str, workdir: str) -> GradeSandbox:
        params = CreateSandboxFromImageParams(
            image=registry_reference(image),
            resources=Resources(
                cpu=DAYTONA_GRADE_CPU, memory=DAYTONA_GRADE_MEMORY_GIB, disk=DAYTONA_GRADE_DISK_GIB
            ),
            labels={'vtc_grade': task.run_id, 'vtc_instance': task.instance_id},
            network_block_all=False,
            ttl_minutes=math.ceil(GRADE_SANDBOX.runtime_timeout_seconds / 60),
            ephemeral=True,  # deleted as soon as it stops
            auto_stop_interval=0,
        )
        sandbox = await root.v0.create(params, timeout=daytona_sandbox.SANDBOX_CREATE_SECONDS)
        return DaytonaGradeSandbox(root, sandbox, workdir)

    return start


def registry_reference(image: str) -> str:
    """A Docker Hub name as a fully qualified reference, the form the agent's Daytona sandboxes
    use, so Daytona reuses the snapshot it built for the run."""
    first = image.split('/', 1)[0]
    qualified = '.' in first or ':' in first or first == 'localhost'
    return image if qualified else f'docker.io/{image}'


@dataclass(frozen=True, slots=True)
class DaytonaGradeSandbox(GradeSandbox):
    root: AsyncDaytona
    sandbox: AsyncSandbox
    workdir: str

    @property
    def name(self) -> str:
        return f'daytona {self.sandbox.id}'

    async def shell(self, command: str, timeout: int | None = None) -> tuple[int, str]:
        try:
            response = await self.sandbox.process.exec(
                f'bash -c {shlex.quote(f"( {command} ) 2>&1")}',
                cwd=self.workdir,
                timeout=timeout or DAYTONA_COMMAND_SECONDS,
            )
        except DaytonaProcessExecutionTimeoutError:
            # Only the command's own deadline: a connection or queue timeout must stay an error
            # (regraded), not read as tests that timed out.
            return -1, ''
        return response.exit_code, response.result

    async def write_bytes(self, data: bytes, path: str) -> None:
        await self.sandbox.fs.upload_file(data, path)

    async def terminate(self) -> None:
        try:
            await self.root.v0.delete(self.sandbox, wait=True)
        except DaytonaNotFoundError:
            pass  # already gone (its TTL)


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
    task: TaskRecord, outcome: Outcome, run_dir: Path, git_sha: str, git_dirty: bool, harness: str
) -> GradeRecord:
    report = run_dir / 'grading' / task.instance_id / 'report.json'
    return GradeRecord(
        run_id=task.run_id,
        instance_id=task.instance_id,
        status=outcome.status,
        resolved=outcome.status == 'resolved',
        harness=harness,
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


def grade_usd(backend: Literal['modal', 'daytona'], seconds: float) -> float:
    """List-price estimate for one grading sandbox over this wall time."""
    if backend == 'daytona':
        return daytona_sandbox.sandbox_usd(
            DAYTONA_GRADE_CPU, DAYTONA_GRADE_MEMORY_GIB, DAYTONA_GRADE_DISK_GIB, seconds
        )
    return sandbox_usd(GRADE_SANDBOX, seconds)


def log_grade_summary(
    subset: TaskSubset,
    tasks: dict[str, TaskRecord],
    grades: dict[str, GradeRecord],
    backend: Literal['modal', 'daytona'],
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
        f'{seconds:.0f} s, estimated ${grade_usd(backend, seconds):.2f} '
        '(wall time; not from a bill)'
    )
