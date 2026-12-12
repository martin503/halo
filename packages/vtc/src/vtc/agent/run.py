import copy
import json
import os
import subprocess
import threading
import time
import traceback
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

import modal
import yaml
from loguru import logger
from minisweagent import __version__ as mini_version
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments.extra.swerex_modal import SwerexModalEnvironment
from minisweagent.models import get_model
from minisweagent.run.benchmarks.swebench import get_sb_environment, get_swebench_docker_image_name
from minisweagent.utils.serialize import recursive_merge
from pydantic import BaseModel, ConfigDict, Field, model_validator
from tqdm import tqdm

from vtc.agent import daytona_sandbox
from vtc.agent.daytona_sandbox import DaytonaEnvironment, delete_labeled_sandboxes
from vtc.agent.proxy import route_daytona_through_proxy, route_swerex_through_proxy
from vtc.agent.records import TaskRecord, usage_fields
from vtc.render.tokens import ReasoningEffort
from vtc.tasks import swe_rebench

PACKAGE_ROOT = Path(__file__).parents[3]
RUNS_DIR = PACKAGE_ROOT / 'runs'
# Modal bills sandboxes at 3x its function rates (modal.com/pricing, 2026-12-06).
SANDBOX_USD_PER_CORE_SECOND = 0.00003942
SANDBOX_USD_PER_GIB_SECOND = 0.00000667
SWEREX_APP = 'swe-rex'  # the Modal app SWE-ReX 1.4.0 creates every sandbox in
OFFLINE_ENVIRONMENT = 'vtc.agent.sandbox.OfflineModalEnvironment'
TASK_ENV_ENVIRONMENT = 'vtc.agent.sandbox.TaskEnvModalEnvironment'
DAYTONA_ENVIRONMENT = 'vtc.agent.daytona_sandbox.DaytonaEnvironment'
SWEBENCH_WORKDIR = '/testbed'  # where SWE-bench images hold the repository
TEXT_MODEL_CLASS = 'vtc.agent.model.InklingTinkerModel'
# Providers sampled through their own model class (the class name a run's model_class ends in).
PROVIDER_MODEL_CLASSES = {
    'nebius': ('NebiusBlockModel',),
    'vllm': ('VllmBlockModel', 'VllmTextModel'),
}

# PLAN.md Phase 3: L0 is text mode; L1..L5 render more and more of the context.
type Level = Literal['L0', 'L1', 'L2', 'L3', 'L4', 'L5']
type ModelOption = str | int | float | bool


class Prices(BaseModel):
    """USD per million tokens, used only for the run summary's cost estimate."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    input: float
    cached_input: float
    output: float
    source: str


class Sandbox(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    # Modal: SWE-ReX sandboxes. Daytona: vtc.agent.daytona_sandbox (whole CPUs and GiB; network
    # always blocked).
    backend: Literal['modal', 'daytona'] = 'modal'
    cpu: float = Field(gt=0)
    memory_mib: int = Field(gt=0)
    disk_gib: int | None = Field(default=None, gt=0)  # Daytona only
    runtime_timeout_seconds: float = Field(gt=0)
    # Block the sandbox's outbound network (vtc.agent.sandbox). Off in configs that ran before
    # 2026-12-08, whose agents could and did fetch upstream releases containing the fix.
    block_network: bool = False
    # Commands run as `bash -c` with the swebench env added to the image's environment, so the
    # task's conda env is active. False reproduces the Modal runs before 2026-12-09, whose `sh -c`
    # replaced the environment (system Python). Daytona always does this, so it must say True.
    task_env: bool = False

    @model_validator(mode='after')
    def _daytona_is_sized_and_offline(self) -> 'Sandbox':
        if self.backend == 'daytona' and (
            self.disk_gib is None or not self.block_network or not self.task_env
        ):
            raise ValueError('a Daytona sandbox needs disk_gib, block_network and task_env: true')
        if self.backend == 'modal' and self.task_env and not self.block_network:
            raise ValueError('task_env on Modal runs only with block_network: true')
        if self.backend == 'daytona' and (self.cpu % 1 or self.memory_mib % 1024):
            raise ValueError('a Daytona sandbox takes whole CPUs and whole GiB of memory')
        if self.backend == 'modal' and self.disk_gib is not None:
            raise ValueError('disk_gib applies to Daytona sandboxes only')
        return self


class RunConfig(BaseModel):
    """A versioned agent-run config (configs/runs/<id>.yaml). Never edit one that has results."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    tasks: str  # path under the package root to a task-subset file
    level: Level
    render_config: str | None = None  # a render config id; required above L0
    # The mini-swe-agent model class (an importable dotted path) and extra settings passed to it,
    # e.g. a rendering level's parameters.
    model_class: str = TEXT_MODEL_CLASS
    model_options: dict[str, ModelOption] = Field(default_factory=dict)
    model: str
    effort: ReasoningEffort
    max_tokens: int = Field(gt=0)
    temperature: float
    keep_past_thinking: bool
    step_limit: int = Field(gt=0)
    wall_time_limit_seconds: int = Field(gt=0)
    workers: int = Field(gt=0)
    sandbox: Sandbox
    prices: Prices
    # Where the model samples. Nebius runs use vtc.agent.block_model.NebiusBlockModel, vLLM runs
    # (a self-hosted server, its URL in model_options) vtc.agent.block_model.VllmBlockModel.
    provider: Literal['tinker', 'nebius', 'vllm'] = 'tinker'
    # Prompt plus reply allowed, below the model's own limit (vtc.agent.model.context_limit).
    context_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def _rendering_needs_render_config(self) -> 'RunConfig':
        if self.level != 'L0' and self.render_config is None:
            raise ValueError(f'level {self.level} needs a render_config')
        for provider, model_classes in PROVIDER_MODEL_CLASSES.items():
            matches = any(self.model_class.endswith(f'.{c}') for c in model_classes)
            if (self.provider == provider) != matches:
                raise ValueError(
                    f'provider {provider} goes with a {" or ".join(model_classes)} model class, '
                    'and only it'
                )
        return self


class TaskSubset(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    dataset: str
    split: str
    selection: str
    instance_ids: list[str]
    # A Hub commit of the dataset; required for SWE-rebench, whose task tree is fetched per task.
    revision: str | None = None

    @model_validator(mode='after')
    def _swe_rebench_is_pinned(self) -> 'TaskSubset':
        if self.dataset == swe_rebench.REPO and not self.revision:
            raise ValueError(f'a {swe_rebench.REPO} subset needs a pinned revision')
        return self


def load_yaml_model[M: BaseModel](cls: type[M], path: Path) -> M:
    """A config from its YAML file; the file must be named after the config's id."""
    model = cls.model_validate(yaml.safe_load(path.read_text()))
    if getattr(model, 'id') != path.stem:
        raise ValueError(
            f'{path.name} holds config {getattr(model, "id")!r}; name the file after it'
        )
    return model


def run(
    config_path: Path,
    seed: int,
    max_tasks: int,
    dry_run: bool,
    allow_dirty: bool,
    runs_dir: Path = RUNS_DIR,
) -> list[TaskRecord]:
    """Run the agent on the config's tasks under one seed; resumable (skips finished tasks).

    ``runs_dir`` is where the run's folder goes (experiments keep theirs in their own folder).
    """
    config = load_yaml_model(RunConfig, config_path)
    subset = load_yaml_model(TaskSubset, PACKAGE_ROOT / config.tasks)
    run_id = f'{config.id}-s{seed}'
    run_dir = runs_dir / run_id
    done = finished_instances(run_dir)
    todo = [i for i in subset.instance_ids if i not in done][:max_tasks]
    sandbox_cap = len(todo) * sandbox_usd(config.sandbox, config.sandbox.runtime_timeout_seconds)
    logger.info(
        f'{run_id}: {len(todo)} to run, {len(done)} finished, {config.workers} workers, '
        f'model {config.model}; sandbox cost cap ${sandbox_cap:.2f}'
    )
    if dry_run or not todo:
        return []
    git_sha, git_dirty = git_state()
    if git_dirty and not allow_dirty:
        raise SystemExit(
            'the git tree is dirty: commit first, or pass --allow-dirty (exploratory)'
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    mini_config = build_mini_config(config, seed)
    (run_dir / 'run.json').write_text(
        json.dumps({'config': config.model_dump(), 'mini_config': mini_config}, indent=2)
    )
    instances = load_instances(subset, todo)
    common = {
        'run_id': run_id,
        'task_subset': subset.id,
        'git_sha': git_sha,
        'git_dirty': git_dirty,
        'harness': f'mini-swe-agent {mini_version}',
        'provider': config.provider,
        'model': config.model,
        'effort': config.effort,
        'level': config.level,
        'render_config_id': config.render_config,
        'seed': seed,
    }
    swerex_proxied = route_swerex_through_proxy(os.environ)
    daytona_proxied = route_daytona_through_proxy(os.environ)
    if swerex_proxied or daytona_proxied:
        logger.info(
            f'requests through the configured proxy: SWE-ReX {swerex_proxied}, '
            f'Daytona {daytona_proxied}'
        )
    stopped = stop_sandboxes(config.sandbox, {'vtc_run': run_id})
    if stopped:
        logger.warning(f'terminated {stopped} sandboxes left running by an earlier attempt')
    try:
        records = run_instances(instances, mini_config, run_dir, common, config)
    finally:
        stopped = stop_sandboxes(config.sandbox, {'vtc_run': run_id})
        if stopped:
            logger.warning(f'terminated {stopped} sandboxes still running at the end of the run')
    log_summary(records, config)
    return records


def run_instances(
    instances: list[dict], mini_config: dict, run_dir: Path, common: dict, config: RunConfig
) -> list[TaskRecord]:
    records: list[TaskRecord] = []
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = [
            pool.submit(run_instance, inst, mini_config, run_dir, common, config)
            for inst in instances
        ]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc='instances', unit='task'
        ):
            record = future.result()
            records.append(record)
            logger.info(
                f'{record.instance_id}: {record.exit_status}, {record.model_calls} calls, '
                f'peak prompt {record.peak_prompt_tokens}, {record.wall_seconds:.0f} s'
            )
    return records


def run_instance(
    instance: dict, mini_config: dict, run_dir: Path, common: dict, config: RunConfig
) -> TaskRecord:
    """One instance as mini-swe-agent's SWE-bench runner does it, then the sandbox is stopped.

    An exception is recorded as the task's error (an infrastructure failure, rerun next time).
    """
    instance_id = instance['instance_id']
    trajectory = Path('trajectories') / f'{instance_id}.traj.json'
    started = time.monotonic()
    agent: DefaultAgent | None = None
    env: Any = None
    error: str | None = None
    tags = {'vtc_run': common['run_id'], 'vtc_instance': instance_id}
    try:
        model = get_model(config=mini_config['model'])
        own_config = instance_config(mini_config, config.sandbox, tags, instance)
        env = get_sb_environment(own_config, instance)
        assert isinstance(env, SwerexModalEnvironment | DaytonaEnvironment), (
            f'expected a Modal or Daytona sandbox: {env}'
        )
        agent = DefaultAgent(model, env, **own_config['agent'])
        agent.run(instance['problem_statement'])
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}'
        logger.error(f'{instance_id}: {type(exc).__name__}: {exc}')
    finally:
        # Neither mini-swe-agent nor SWE-ReX stops the sandbox: SWE-ReX 1.4.0's
        # ModalDeployment.stop() terminates it only once it has already exited, and
        # mini-swe-agent's env.stop() hides every error. Stopping by tag or label also catches
        # a sandbox whose start failed midway, before we had a handle on it.
        if isinstance(env, DaytonaEnvironment):
            env.stop()
        sandboxes_terminated = stop_sandboxes(config.sandbox, tags)
    data = agent.save(run_dir / trajectory, {'instance_id': instance_id}) if agent else {}
    messages = data.get('messages', [])
    info = data.get('info', {})
    patch = info.get('submission') or ''
    record = TaskRecord(
        **common,
        instance_id=instance_id,
        exit_status=info.get('exit_status') or ('Error' if error else ''),
        submitted=info.get('exit_status') == 'Submitted',
        patch=patch,
        **usage_fields(messages, config.max_tokens),
        wall_seconds=round(time.monotonic() - started, 1),
        error=error,
        trajectory=str(trajectory),
        sandboxes_terminated=sandboxes_terminated,
    )
    write_record(run_dir, record)
    return record


def instance_config(
    mini_config: dict, sandbox: Sandbox, tags: dict[str, str], instance: dict
) -> dict:
    """The run's mini-swe-agent config with the instance's tags (Modal) or labels (Daytona), and,
    for a task whose repository isn't at /testbed (SWE-rebench), its own working directory."""
    config = copy.deepcopy(mini_config)
    if sandbox.backend == 'daytona':
        config['environment']['labels'] = tags
    else:
        config['environment']['modal_sandbox_kwargs']['tags'] = tags
    # get_sb_environment fills in the task image only for environment classes it knows by name.
    if config['environment'].get('environment_class') in (
        OFFLINE_ENVIRONMENT,
        TASK_ENV_ENVIRONMENT,
        DAYTONA_ENVIRONMENT,
    ):
        config['environment']['image'] = get_swebench_docker_image_name(instance)
    workdir = instance.get('workdir')
    if workdir is not None:
        config['environment']['cwd'] = workdir
        template = config['agent']['instance_template']
        # swebench.yaml names the working directory once ("files in /testbed (this is the
        # working directory for all your subsequent commands)").
        assert template.count(SWEBENCH_WORKDIR) == 1, 'swebench.yaml no longer names /testbed once'
        config['agent']['instance_template'] = template.replace(SWEBENCH_WORKDIR, workdir)
    return config


def stop_sandboxes(sandbox: Sandbox, tags: dict[str, str]) -> int:
    """Stop every sandbox of the backend with these tags (labels); returns how many there were."""
    if sandbox.backend == 'daytona':
        return delete_labeled_sandboxes(tags)
    return terminate_sandboxes(tags)


def terminate_sandboxes(tags: dict[str, str], app_name: str = SWEREX_APP) -> int:
    """Terminate every running Modal sandbox of the app with these tags; returns how many were
    running.

    Raises if one is still running afterwards: a leaked sandbox bills until its timeout.
    """
    try:
        app_id = modal.App.lookup(app_name).app_id
    except modal.exception.NotFoundError:
        return 0  # SWE-ReX creates the app with its first sandbox; no app, no sandboxes
    running = [sb for sb in modal.Sandbox.list(app_id=app_id, tags=tags) if sb.poll() is None]
    for sandbox in running:
        sandbox.terminate(wait=True)  # without wait, poll() reports it running for a while
    alive = [sb.object_id for sb in running if sb.poll() is None]
    if alive:
        raise RuntimeError(f'sandboxes still running after terminate: {alive}')
    return len(running)


_record_lock = threading.Lock()


def write_record(run_dir: Path, record: TaskRecord) -> None:
    with _record_lock:
        path = run_dir / 'records' / f'{record.instance_id}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(record.model_dump_json(indent=2) + '\n')


def finished_instances(run_dir: Path) -> set[str]:
    """Instances with a record and no infrastructure error."""
    finished = set()
    for path in (run_dir / 'records').glob('*.json'):
        record = TaskRecord.model_validate_json(path.read_text())
        if record.error is None:
            finished.add(record.instance_id)
    return finished


def build_mini_config(config: RunConfig, seed: int) -> dict[str, Any]:
    """mini-swe-agent's swebench.yaml + swebench_modal.yaml, with our model, limits and sandbox."""
    benchmarks = builtin_config_dir / 'benchmarks'
    environment = sandbox_environment(config.sandbox)
    ours = {
        'agent': {
            'step_limit': config.step_limit,
            'cost_limit': 0,
            'wall_time_limit_seconds': config.wall_time_limit_seconds,
        },
        'environment': environment,
        'model': {
            **config.model_options,
            'model_class': config.model_class,
            'level': config.level,
            'render_config': config.render_config,
            'model_name': config.model,
            'effort': config.effort,
            'max_tokens': config.max_tokens,
            'temperature': config.temperature,
            'keep_past_thinking': config.keep_past_thinking,
            'context_tokens': config.context_tokens,
            'seed': seed,
        },
    }
    specs = [benchmarks / 'swebench.yaml', benchmarks / 'swebench_modal.yaml']
    return recursive_merge(*(get_config_from_spec(s) for s in specs), ours)


def sandbox_environment(sandbox: Sandbox) -> dict[str, Any]:
    """The mini-swe-agent `environment` settings our sandbox adds to swebench_modal.yaml's."""
    if sandbox.backend == 'daytona':
        assert sandbox.disk_gib is not None, 'the config validator requires disk_gib on Daytona'
        return {
            'environment_class': DAYTONA_ENVIRONMENT,
            'cpu': int(sandbox.cpu),
            'memory_gib': sandbox.memory_mib // 1024,
            'disk_gib': sandbox.disk_gib,
            'block_network': sandbox.block_network,
            'lifetime_seconds': int(sandbox.runtime_timeout_seconds),
        }
    environment: dict[str, Any] = {
        'runtime_timeout': sandbox.runtime_timeout_seconds,
        'deployment_timeout': sandbox.runtime_timeout_seconds,
        'modal_sandbox_kwargs': {'cpu': sandbox.cpu, 'memory': sandbox.memory_mib},
    }
    if sandbox.block_network:
        environment['environment_class'] = (
            TASK_ENV_ENVIRONMENT if sandbox.task_env else OFFLINE_ENVIRONMENT
        )
    return environment


def load_instances(subset: TaskSubset, instance_ids: list[str]) -> list[dict]:
    if subset.dataset == swe_rebench.REPO:
        assert subset.revision is not None, 'the subset validator requires a revision'
        tasks = swe_rebench.fetch_tasks(instance_ids, subset.revision)
        return [tasks[i].instance() for i in instance_ids]
    from datasets import load_dataset  # heavy; only a real run needs it

    return in_task_order(load_dataset(subset.dataset, split=subset.split), instance_ids, subset)


def in_task_order(rows: Iterable[dict], instance_ids: list[str], subset: TaskSubset) -> list[dict]:
    """The dataset rows of `instance_ids`, in the task file's order (workers start instances in
    this order, so a task file can put the longest first)."""
    wanted = set(instance_ids)
    by_id = {r['instance_id']: r for r in rows if r['instance_id'] in wanted}
    missing = wanted - by_id.keys()
    if missing:
        raise ValueError(
            f'{len(missing)} instances not in {subset.dataset}: {sorted(missing)[:5]}'
        )
    return [by_id[i] for i in instance_ids]


def git_state() -> tuple[str, bool]:
    sha = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=PACKAGE_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ['git', 'status', '--porcelain', '--', '.'],
        cwd=PACKAGE_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sha, bool(status.strip())


def sandbox_usd(sandbox: Sandbox, seconds: float) -> float:
    """List-price estimate for one sandbox of this config over this wall time."""
    if sandbox.backend == 'daytona':
        assert sandbox.disk_gib is not None, 'the config validator requires disk_gib on Daytona'
        return daytona_sandbox.sandbox_usd(
            int(sandbox.cpu), sandbox.memory_mib // 1024, sandbox.disk_gib, seconds
        )
    per_second = (
        sandbox.cpu * SANDBOX_USD_PER_CORE_SECOND
        + sandbox.memory_mib / 1024 * SANDBOX_USD_PER_GIB_SECOND
    )
    return per_second * seconds


def token_usd(records: list[TaskRecord], prices: Prices) -> float:
    uncached = sum(r.prompt_tokens - r.cache_hit_tokens for r in records)
    cached = sum(r.cache_hit_tokens for r in records)
    output = sum(r.completion_tokens for r in records)
    return (uncached * prices.input + cached * prices.cached_input + output * prices.output) / 1e6


def log_summary(records: list[TaskRecord], config: RunConfig) -> None:
    statuses: dict[str, int] = {}
    for r in records:
        statuses[r.exit_status] = statuses.get(r.exit_status, 0) + 1
    failed = sum(1 for r in records if r.error is not None)
    sandbox = sum(sandbox_usd(config.sandbox, r.wall_seconds) for r in records)
    prompt = sum(r.prompt_tokens for r in records)
    texts = [r.text_prompt_tokens for r in records]
    text_mode = (
        f'{sum(t for t in texts if t is not None):,} in text mode, '
        f'{sum(r.image_tokens or 0 for r in records):,} image'
        if None not in texts
        else 'text mode not recorded'
    )
    logger.info(
        f'done {len(records) - failed}, failed {failed}; exit statuses {statuses}; tokens: '
        f'prompt {prompt:,} ({text_mode}; cached {sum(r.cache_hit_tokens for r in records):,}), '
        f'completion {sum(r.completion_tokens for r in records):,}; estimated cost: tokens '
        f'${token_usd(records, config.prices):.2f} ({config.prices.source}), '
        f'sandboxes ${sandbox:.2f} (wall time; not from a bill)'
    )
