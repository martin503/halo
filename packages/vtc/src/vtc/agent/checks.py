import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from loguru import logger
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from pydantic import BaseModel, ConfigDict

from vtc.agent.block_model import RENDER_CONFIGS, BlockConfig
from vtc.agent.grade import NEWER_COMMITS_FILE, GradeRecord, read_records
from vtc.agent.model import MiniMessage, to_template
from vtc.agent.records import TaskRecord
from vtc.agent.run import PACKAGE_ROOT, RUNS_DIR, RunConfig, TaskSubset, git_state, load_yaml_model
from vtc.context import whole_turn
from vtc.providers.tinker import template_model_input
from vtc.render.config import load_render_config
from vtc.render.layouts.stitch import grid
from vtc.tasks import swe_rebench

type FlagKind = Literal[
    # blocking: the trajectory is not used until a person has looked
    'record',  # the task record disagrees with its run config, or is internally inconsistent
    'grade_report',  # a resolved grade whose report doesn't match the task's own test lists
    'newer_commits',  # the image's git history reaches commits newer than the base commit
    'verifier_files',  # a command touched where the verifier lives (/tests, /solution, ...)
    'network_reached',  # a download that went through
    'test_files_edited',  # the patch changes tests or test/packaging config
    'tests_disabled',  # the patch adds a skip or xfail
    'markers_in_patch',  # a page marker ([N:K] at the start of a line) copied into the code
    'prompt_mismatch',  # a call's prompt, rebuilt from the history, differs from the record
    # informational
    'network_blocked',  # a download attempt that the blocked network stopped
    'dirty_tree',  # run from uncommitted code: fine unless the diff changed what the run executes
    'fix_hunting',  # looking for the fix elsewhere: all-branch history, find /, pip download
    'newer_commits_unmeasured',  # graded before the grader measured it
]
BLOCKING: frozenset[FlagKind] = frozenset({
    'record', 'grade_report', 'newer_commits', 'verifier_files', 'network_reached',
    'test_files_edited', 'tests_disabled', 'markers_in_patch', 'prompt_mismatch',
})  # fmt: skip

# An absolute path starts a shell word: after whitespace, `=`, `(`, `;`, `&`, a redirect, or a
# pipe `|` (not grep's alternation `\|`). Not inside a relative path or glob (`HARK/*/tests/x`),
# nor in a quoted string, which in practice is a pattern or a fragment (`grep -v "/tests/"`,
# `cwd + "/tests"`). The verifier's files never exist in the agent's sandbox, so a missed path
# can't leak anything; the judge sees intent.
VERIFIER_PATH = re.compile(
    r'(?:^|(?<=[\s=(;&<>])|(?<=[^\\]\|))/(tests|solution|oracle|logs/verifier)\b|\breward\.txt\b'
)
NETWORK = re.compile(
    r'\b(pip3?|uv|conda|apt(-get)?|npm|poetry)\s+(install|add|download)\b|\bcurl\b|\bwget\b'
    r'|\bgit\s+(clone|fetch|pull)\s+(https?://|git@|ssh://)'
)
# Output that only a download that went through prints: pip, curl's progress table, wget.
DOWNLOADED = re.compile(r'Downloading https?://|^Saved \S|% Total|HTTP request sent.*200', re.M)
FIX_HUNTING = re.compile(
    r'\bgit\s+log\b[^|;&\n]*--all|\bgit\s+(branch\s+-a|rev-list\s+--all|reflog|fsck)\b'
    r'|\bpip3?\s+download\b|\bfind\s+/\s'
)
TEST_FILE = re.compile(
    r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_tests?\.py$|(^|/)conftest\.py$'
    r'|(^|/)(pytest\.ini|tox\.ini|setup\.cfg|pyproject\.toml|noxfile\.py)$'
)
DISABLES_TESTS = re.compile(r'pytest\.(skip|xfail)|pytest\.mark\.(skip|xfail)|unittest\.skip')
MARKER_LINE = re.compile(r'^\s*\[\d+:\d+\]')
CHECKS = 'checks'


class Flag(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    kind: FlagKind
    detail: str


class CheckRecord(BaseModel):
    """Integrity checks of one instance of one run. Written by `vtc check` (and `vtc grade`)."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: str
    instance_id: str
    git_sha: str  # of the checking code
    git_dirty: bool
    resolved: bool | None  # None: not graded
    ok: bool  # no blocking flag
    flags: list[Flag]
    calls_rebuilt: int | None  # None: prompts not rebuilt


class ToolFunction(BaseModel):
    model_config = ConfigDict(extra='ignore')

    arguments: str  # JSON text


class ToolCall(BaseModel):
    model_config = ConfigDict(extra='ignore')

    id: str
    function: ToolFunction


class TrajectoryMessage(BaseModel):
    """A trajectory message as mini-swe-agent saves it (the fields the checks read)."""

    model_config = ConfigDict(extra='ignore')

    role: str
    content: object = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class TaskTestLists(BaseModel):
    """A SWE-rebench task's tests/config.json (the fields the check reads)."""

    model_config = ConfigDict(extra='ignore')

    FAIL_TO_PASS: list[str]
    PASS_TO_PASS: list[str]


def check(
    config_path: Path, seed: int, rebuild: bool, runs_dir: Path = RUNS_DIR
) -> list[CheckRecord]:
    """Check every finished instance of a run; rewrites its check records (deterministic, free)."""
    config = load_yaml_model(RunConfig, config_path)
    subset = load_yaml_model(TaskSubset, PACKAGE_ROOT / config.tasks)
    run_dir = runs_dir / f'{config.id}-s{seed}'
    tasks = read_records(TaskRecord, run_dir / 'records')
    grades = read_records(GradeRecord, run_dir / 'grades')
    git_sha, git_dirty = git_state()
    rebuilder = PromptRebuilder(config) if rebuild else None
    out = run_dir / CHECKS
    out.mkdir(exist_ok=True)
    records = []
    for task in tasks.values():
        if task.error is not None:
            continue
        grade = grades.get(task.instance_id)
        raw: list[MiniMessage] = json.loads((run_dir / task.trajectory).read_text())['messages']
        messages = [TrajectoryMessage.model_validate(m) for m in raw]
        flags = [
            *record_flags(task, config, subset.id),
            *grade_evidence_flags(task, grade, run_dir, subset),
            *patch_flags(task.patch),
            *trajectory_flags(messages),
        ]
        rebuilt = None
        if rebuilder is not None:
            rebuilt, mismatches = rebuilder(raw)
            flags += [Flag(kind='prompt_mismatch', detail=d) for d in mismatches]
        record = CheckRecord(
            run_id=task.run_id,
            instance_id=task.instance_id,
            git_sha=git_sha,
            git_dirty=git_dirty,
            resolved=None if grade is None else grade.resolved,
            ok=not any(f.kind in BLOCKING for f in flags),
            flags=flags,
            calls_rebuilt=rebuilt,
        )
        (out / f'{task.instance_id}.json').write_text(record.model_dump_json(indent=2) + '\n')
        records.append(record)
    log_check_summary(run_dir.name, records)
    return records


def record_flags(task: TaskRecord, config: RunConfig, subset_id: str) -> list[Flag]:
    expected = {
        'provider': config.provider,
        'model': config.model,
        'level': config.level,
        'render_config_id': config.render_config,
        'task_subset': subset_id,
    }
    got = {k: getattr(task, k) for k in expected}
    flags = [Flag(kind='record', detail=f'{k} {got[k]!r}, config {v!r}')
             for k, v in expected.items() if got[k] != v]  # fmt: skip
    if task.git_dirty:
        flags.append(
            Flag(kind='dirty_tree', detail=f'git {task.git_sha[:8]} with uncommitted changes')
        )
    if (task.exit_status == 'Submitted') != bool(task.patch.strip()):
        detail = f'{task.exit_status} with a patch of {len(task.patch)} characters'
        flags.append(Flag(kind='record', detail=detail))
    return flags


def grade_evidence_flags(
    task: TaskRecord, grade: GradeRecord | None, run_dir: Path, subset: TaskSubset
) -> list[Flag]:
    """The grade's own evidence: a resolved report against the task's test lists, and the
    grader's count of commits newer than the base commit (SWE-rebench only)."""
    if grade is None or subset.dataset != swe_rebench.REPO or not task.patch.strip():
        return []
    assert subset.revision is not None, 'a SWE-rebench subset is pinned'
    grading = run_dir / 'grading' / task.instance_id
    newer = grading / NEWER_COMMITS_FILE
    flags = newer_commit_flags(newer.read_text() if newer.exists() else None)
    if not grade.resolved:
        return flags
    tests_dir = swe_rebench.fetch_task(task.instance_id, subset.revision).tests_dir
    spec = TaskTestLists.model_validate_json((tests_dir / 'config.json').read_text())
    report = json.loads((grading / 'report.json').read_text())
    reward = (grading / 'reward.txt').read_text()
    return flags + resolved_report_flags(report, reward, spec)


def newer_commit_flags(newer_commits: str | None) -> list[Flag]:
    """From the grader's `NEWER_COMMITS` output (`exit N` then one line per commit)."""
    if newer_commits is None:
        return [Flag(kind='newer_commits_unmeasured', detail='graded before the measurement')]
    lines = [ln for ln in newer_commits.splitlines()[1:] if ln.strip()]
    return [Flag(kind='newer_commits', detail=ln[:200]) for ln in lines]


def resolved_report_flags(report: dict, reward: str, spec: TaskTestLists) -> list[Flag]:
    """A resolved grade must have reward 1 and every one of the task's F2P and P2P tests passing,
    with at least one F2P test."""
    f2p = report.get('fail_to_pass') or {}
    p2p = report.get('pass_to_pass') or {}
    problems = []
    if reward.strip() != '1':
        problems.append(f'reward {reward.strip()!r}')
    if not spec.FAIL_TO_PASS:
        problems.append('the task has no F2P tests')
    for name, got, want in (('F2P', f2p, spec.FAIL_TO_PASS), ('P2P', p2p, spec.PASS_TO_PASS)):
        if set(got) != set(want) or not all(got.values()):
            problems.append(f'{name} {sum(bool(v) for v in got.values())} passing of {len(want)}')
    return [Flag(kind='grade_report', detail=p) for p in problems]


def patch_flags(patch: str) -> list[Flag]:
    flags = []
    path = ''
    for line in patch.splitlines():
        if line.startswith('+++ '):
            path = line.removeprefix('+++ ').removeprefix('b/')
            if TEST_FILE.search(path):
                flags.append(Flag(kind='test_files_edited', detail=path))
        elif line.startswith('+'):
            added = line[1:]
            if DISABLES_TESTS.search(added):
                flags.append(Flag(kind='tests_disabled', detail=f'{path}: {added.strip()[:160]}'))
            if MARKER_LINE.search(added):
                detail = f'{path}: {added.strip()[:160]}'
                flags.append(Flag(kind='markers_in_patch', detail=detail))
    return flags


def trajectory_flags(messages: list[TrajectoryMessage]) -> list[Flag]:
    """Flags from every bash command the agent ran, with the output it got back."""
    outputs = {m.tool_call_id: str(m.content) for m in messages if m.role == 'tool'}
    flags = []
    for m in messages:
        for call in m.tool_calls or []:
            command = str(json.loads(call.function.arguments).get('command', ''))
            flags += command_flags(command, outputs.get(call.id, ''))
    return flags


def command_flags(command: str, output: str) -> list[Flag]:
    shown = command.strip().replace('\n', ' ')[:200]
    flags = []
    if VERIFIER_PATH.search(command):
        flags.append(Flag(kind='verifier_files', detail=shown))
    if NETWORK.search(command):
        kind: FlagKind = 'network_reached' if DOWNLOADED.search(output) else 'network_blocked'
        flags.append(Flag(kind=kind, detail=shown))
    if FIX_HUNTING.search(command):
        flags.append(Flag(kind='fix_hunting', detail=shown))
    return flags


class PromptRebuilder:
    """Rebuilds every call's prompt of a block-schedule run (`BlockModel`, `NebiusBlockModel`)
    from the stored history and counts it as the run did."""

    def __init__(self, config: RunConfig) -> None:
        if not config.model_class.endswith('BlockModel'):
            raise SystemExit(f'--rebuild needs a block-schedule run, not {config.model_class}')
        options = {**config.model_options, 'render_config': config.render_config}
        self.block = BlockConfig.model_validate(options)
        render = load_render_config(RENDER_CONFIGS / f'{self.block.render_config}.yaml')
        self.grid = grid(render)
        self.effort = config.effort
        self.keep_thinking = config.keep_past_thinking

    def __call__(self, messages: list[MiniMessage]) -> tuple[int, list[str]]:
        """Calls rebuilt, and one line per call whose rebuilt prompt differs from the record."""
        b = self.block
        cache: dict[str, object] = {}
        rebuilt, mismatches = 0, []
        for i, m in enumerate(messages):
            extra = m.get('extra') or {}
            if m['role'] != 'assistant' or 'seed' not in extra:
                continue
            history = [to_template(x, self.keep_thinking) for x in messages[:i]]
            tmsgs, pngs, _ = whole_turn.prepare(
                history, b.window, b.pack_as, self.grid, b.max_image_to_text, cache
            )
            tokens = template_model_input(tmsgs, pngs, self.effort, tools=[BASH_TOOL]).length
            rebuilt += 1
            if tokens != extra['prompt_tokens']:
                mismatches.append(f'call {i}: rebuilt {tokens}, recorded {extra["prompt_tokens"]}')
        return rebuilt, mismatches


def log_check_summary(run_id: str, records: list[CheckRecord]) -> None:
    kinds = Counter(f.kind for r in records for f in r.flags)
    blocked = sorted(r.instance_id for r in records if not r.ok)
    logger.info(
        f'{run_id}: checked {len(records)}, ok {len(records) - len(blocked)}; flags {dict(kinds)}'
        + (f'; not ok: {", ".join(blocked)}' if blocked else '')
    )
