import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict

from vtc.agent.grade import GradeRecord, grade, read_records
from vtc.agent.records import TaskRecord
from vtc.agent.run import (
    PACKAGE_ROOT,
    RUNS_DIR,
    RunConfig,
    TaskSubset,
    load_yaml_model,
    run,
    stop_sandboxes,
)
from vtc.serving.modal_vllm import ServerConfig, running_server

# Run configs with the live server URL filled in, written per eval; under runs/ (git-ignored).
EVAL_CONFIGS = 'eval_configs'
URL_PLACEHOLDER = 'TUNNEL_URL'


class EvalSummary(BaseModel):
    """One eval's score: resolved over every instance of the subset (unfinished or errored count
    as unresolved), plus the efficiency numbers of the finished instances."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    run_id: str
    model: str
    instances: int
    finished: int
    resolved: int
    resolved_rate: float
    model_calls: int
    completion_tokens: int
    mean_peak_prompt_tokens: float
    mean_peak_text_prompt_tokens: float
    stopped_at_deadline: bool


def evaluate(
    config_path: Path,
    server_path: Path,
    seed: int,
    max_tasks: int,
    budget_minutes: float,
    grade_reserve_minutes: float,
    allow_dirty: bool,
    dry_run: bool = False,
    runs_dir: Path = RUNS_DIR,
) -> EvalSummary | None:
    """Score one model with one command: serve it (configs/servers/<id>.yaml) on a Modal GPU
    behind a tunnel, run the agent on the run config's tasks with the live URL, stop the run when
    the budget minus the grading reserve is spent, grade (the server is already stopped), and
    write runs/<run>/eval_summary.json."""
    started = time.monotonic()
    config = load_yaml_model(RunConfig, config_path)
    server = load_yaml_model(ServerConfig, server_path)
    run_id = f'{config.id}-s{seed}'
    with_url(config_path.read_text(), 'https://example.invalid/v1/chat/completions')
    if dry_run:
        served = server.adapter.name if server.adapter else 'the base model'
        logger.info(
            f'{run_id}: would serve {served} on 1x {server.gpu} ({server.id}), run '
            f'{max_tasks} tasks within {budget_minutes} min ({grade_reserve_minutes} kept for '
            'grading), then grade'
        )
        run(config_path, seed, max_tasks, dry_run=True, allow_dirty=allow_dirty, runs_dir=runs_dir)
        return None
    with running_server(server) as url:
        live = runs_dir / EVAL_CONFIGS / f'{config.id}.yaml'
        live.parent.mkdir(parents=True, exist_ok=True)
        live.write_text(with_url(config_path.read_text(), url))
        logger.info(
            f'{run_id}: server warm after {(time.monotonic() - started) / 60:.1f} min at {url}'
        )
        deadline_s = run_deadline_s(
            budget_minutes, grade_reserve_minutes, time.monotonic() - started
        )
        stopped = run_until(live, seed, max_tasks, allow_dirty, deadline_s)
    if stopped:
        left = stop_sandboxes(config.sandbox, {'vtc_run': run_id})
        logger.warning(
            f'{run_id}: stopped at the deadline; {left} sandboxes left over were stopped'
        )
    grade(live, seed, max_tasks, dry_run=False, allow_dirty=allow_dirty, runs_dir=runs_dir)
    subset = load_yaml_model(TaskSubset, PACKAGE_ROOT / config.tasks)
    run_dir = runs_dir / run_id
    records = read_records(TaskRecord, run_dir / 'records')
    grades = read_records(GradeRecord, run_dir / 'grades')
    summary = summarize(
        run_id, config.model, subset.instance_ids[:max_tasks], records, grades, stopped
    )
    (run_dir / 'eval_summary.json').write_text(summary.model_dump_json(indent=2) + '\n')
    logger.info(f'{run_id}: {summary.model_dump_json()}')
    return summary


def with_url(config_text: str, url: str) -> str:
    """The run config with its URL placeholder replaced by the live server's chat-completions
    URL."""
    data = yaml.safe_load(config_text)
    if data.get('model_options', {}).get('url') != f'{URL_PLACEHOLDER}/v1/chat/completions':
        raise ValueError(
            f"the run config's model_options.url must be {URL_PLACEHOLDER}/v1/chat/completions"
        )
    data['model_options']['url'] = url
    return yaml.safe_dump(data, sort_keys=False)


def run_deadline_s(budget_minutes: float, grade_reserve_minutes: float, elapsed_s: float) -> float:
    """Seconds the agent run may take: the budget minus what the server start took and the grading
    reserve."""
    left = budget_minutes * 60 - grade_reserve_minutes * 60 - elapsed_s
    if left <= 0:
        raise TimeoutError(
            f'no time left for the run: {elapsed_s / 60:.1f} min spent of a {budget_minutes} min '
            f'budget with {grade_reserve_minutes} min kept for grading'
        )
    return left


def run_until(
    config_path: Path, seed: int, max_tasks: int, allow_dirty: bool, deadline_s: float
) -> bool:
    """`vtc run` in a child process (resumable records, its own sandbox cleanup on SIGINT);
    interrupted at the deadline. True if it was stopped there."""
    vtc = str(Path(sys.executable).with_name('vtc'))
    cmd = [vtc, 'run', str(config_path), '--seed', str(seed), '--max-tasks', str(max_tasks)]
    if allow_dirty:
        cmd.append('--allow-dirty')
    child = subprocess.Popen(cmd)
    try:
        child.wait(timeout=deadline_s)
    except subprocess.TimeoutExpired:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        return True
    if child.returncode != 0:
        raise RuntimeError(f'vtc run exited {child.returncode}')
    return False


def summarize(
    run_id: str,
    model: str,
    instance_ids: list[str],
    records: Mapping[str, TaskRecord],
    grades: Mapping[str, GradeRecord],
    stopped: bool,
) -> EvalSummary:
    """The eval's score over `instance_ids`; an instance without a record or a resolved grade is
    unresolved."""
    finished = [records[i] for i in instance_ids if i in records and records[i].error is None]
    resolved = sum(1 for i in instance_ids if i in grades and grades[i].resolved)
    peaks = [r.peak_prompt_tokens for r in finished]
    text_peaks = [
        r.peak_text_prompt_tokens for r in finished if r.peak_text_prompt_tokens is not None
    ]
    return EvalSummary(
        run_id=run_id,
        model=model,
        instances=len(instance_ids),
        finished=len(finished),
        resolved=resolved,
        resolved_rate=resolved / len(instance_ids) if instance_ids else 0.0,
        model_calls=sum(r.model_calls for r in finished),
        completion_tokens=sum(r.completion_tokens for r in finished),
        mean_peak_prompt_tokens=sum(peaks) / len(peaks) if peaks else 0.0,
        mean_peak_text_prompt_tokens=sum(text_peaks) / len(text_peaks) if text_peaks else 0.0,
        stopped_at_deadline=stopped,
    )
