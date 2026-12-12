import math
import shlex
import time
from collections.abc import Callable, Sequence
from typing import Any

from daytona import Daytona
from daytona.v0 import (
    CreateSandboxFromImageParams,
    DaytonaBadGatewayError,
    DaytonaBadRequestError,
    DaytonaNotFoundError,
    DaytonaTimeoutError,
    ExecuteResponse,
    ListSandboxesQuery,
    Resources,
    Sandbox,
    SandboxState,
)
from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge
from pydantic import BaseModel, ConfigDict, Field

# Daytona list prices (daytona.io/pricing, checked 2026-12-08): $0.0504 per vCPU-hour, $0.0162
# per GiB-hour of memory, disk $0.000108 per GiB-hour past 5 GiB. Assumes a v0 `cpu` is billed as
# one vCPU; check against the first bill.
USD_PER_CPU_SECOND = 0.0504 / 3600
USD_PER_GIB_SECOND = 0.0162 / 3600
USD_PER_DISK_GIB_SECOND = 0.000108 / 3600
FREE_DISK_GIB = 5
# Creating from a registry image builds a Daytona snapshot first (cached for later creates);
# SWE task images are several GB.
SANDBOX_CREATE_SECONDS = 1800
# Waits between create attempts refused for a transient reason (about 15.5 min in all): the org's
# 300 GiB disk limit, which also counts sandboxes still being destroyed after the previous run, and
# the API's 502s. A final eval starting 30 sandboxes at once lost 21 to the disk limit
# (2026-12-12).
CREATE_RETRY_WAITS = (15, 30, 60, 120, 240, 480)


class DaytonaEnvironmentConfig(BaseModel):
    # The run's mini-swe-agent config merges swebench_modal.yaml, whose Modal/SWE-ReX keys
    # (startup_timeout, modal_sandbox_kwargs, interpreter, ...) don't apply here.
    model_config = ConfigDict(extra='ignore')

    image: str  # a registry reference, e.g. docker.io/swebench/sweb.eval.x86_64.<id>:latest
    cwd: str = '/'
    timeout: int = 30
    env: dict[str, str] = {}
    cpu: int = Field(default=1, gt=0)
    memory_gib: int = Field(default=2, gt=0)
    disk_gib: int = Field(default=10, gt=0)
    block_network: bool = True
    labels: dict[str, str] = {}
    # Daytona destroys the sandbox this long after creation, should we never get to it.
    lifetime_seconds: int = Field(default=3600, gt=0)


class DaytonaEnvironment:
    """mini-swe-agent environment running each command in a Daytona sandbox (v0 API, which the
    competition key serves; `process.exec`).

    No runtime is installed in the image, so the sandbox's network can be blocked outright. Each
    command runs as `bash -c` with `env` added to the image's environment, which is what
    mini-swe-agent's swebench.yaml intends (`BASH_ENV` activates the image's conda env). Its
    SWE-ReX Modal environment instead runs `sh -c` with `env` replacing the environment, so
    `python` there is the system Python (PLAN.md decision log 2026-12-08).
    """

    def __init__(self, **kwargs: Any) -> None:
        self.config = DaytonaEnvironmentConfig(**kwargs)
        self._client = Daytona()
        self._sandbox: Sandbox | None = None
        try:
            self._sandbox = self._start()
        except BaseException:
            self.stop()
            raise

    def _start(self) -> Sandbox:
        config = self.config
        params = CreateSandboxFromImageParams(
            image=config.image,
            resources=Resources(cpu=config.cpu, memory=config.memory_gib, disk=config.disk_gib),
            labels=dict(config.labels),
            network_block_all=config.block_network,
            ttl_minutes=math.ceil(config.lifetime_seconds / 60),
            ephemeral=True,  # deleted as soon as it stops
            auto_stop_interval=0,  # a long model call must not stop it mid-task
        )
        return create_retrying(
            lambda: self._client.v0.create(params, timeout=SANDBOX_CREATE_SECONDS)
        )

    def execute(
        self, action: dict, cwd: str = '', *, timeout: int | None = None
    ) -> dict[str, Any]:
        """Run the command; the observation has the fields of mini-swe-agent's Modal env."""
        assert self._sandbox is not None, 'execute() on an environment whose sandbox was deleted'
        command = action.get('command', '') if isinstance(action, dict) else action
        seconds = timeout or self.config.timeout
        try:
            response = self._sandbox.process.exec(
                f'bash -c {shlex.quote(command)}',
                cwd=cwd or self.config.cwd,
                env=self.config.env or None,
                timeout=seconds,
            )
        except DaytonaTimeoutError:
            # TODO: DaytonaTimeoutError also covers connection and queue timeouts, which then
            # read as the command timing out; catch DaytonaProcessExecutionTimeoutError, as
            # vtc grade does.
            # SWE-ReX's own message, so a timeout reads the same as on Modal.
            output = failed_observation(f'Timeout ({seconds}s) exceeded while running command')
        else:
            output = observation(response)
        raise_if_submitted(output)
        return output

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), kwargs)

    def serialize(self) -> dict:
        return {
            'info': {
                'config': {
                    'environment': self.config.model_dump(mode='json'),
                    'environment_type': f'{type(self).__module__}.{type(self).__name__}',
                }
            }
        }

    def stop(self) -> None:
        """Delete the sandbox; idempotent."""
        sandbox, self._sandbox = self._sandbox, None
        try:
            if sandbox is not None:
                # Without wait, delete returns while the sandbox still lists, so a label sweep
                # right after would find (and count) it again.
                self._client.v0.delete(sandbox, wait=True)
        except DaytonaNotFoundError:
            pass  # already gone (its TTL, or a sweep)
        finally:
            self._client.close()


def create_retrying[T](
    create: Callable[[], T],
    sleep: Callable[[float], None] = time.sleep,
    waits: Sequence[float] = CREATE_RETRY_WAITS,
) -> T:
    """`create()`, retried after each wait in `waits` while Daytona refuses it for a transient
    reason (disk limit, bad gateway); any other error, or the last refusal, is raised."""
    for wait in [*waits, None]:
        try:
            return create()
        except (DaytonaBadRequestError, DaytonaBadGatewayError) as error:
            transient = isinstance(error, DaytonaBadGatewayError) or 'disk limit' in str(error)
            if not transient or wait is None:
                raise
            sleep(wait)
    raise AssertionError('unreachable: the last attempt returns or raises')


def observation(response: ExecuteResponse) -> dict[str, Any]:
    return {'output': response.result, 'returncode': response.exit_code, 'exception_info': ''}


def failed_observation(message: str) -> dict[str, Any]:
    """The fields SWE-ReX's Modal environment reports when a command fails to run."""
    return {
        'output': message,
        'returncode': -1,
        'exception_info': f'An error occurred while executing the command: {message}',
    }


def raise_if_submitted(output: dict[str, Any]) -> None:
    """mini-swe-agent's submission check (its Modal environment's `_check_finished`)."""
    lines = output.get('output', '').lstrip().splitlines(keepends=True)
    if lines and lines[0].strip() == 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT':
        if output['returncode'] == 0:
            submission = ''.join(lines[1:])
            raise Submitted(
                {
                    'role': 'exit',
                    'content': submission,
                    'extra': {'exit_status': 'Submitted', 'submission': submission},
                }
            )


def delete_labeled_sandboxes(labels: dict[str, str]) -> int:
    """Delete every live Daytona sandbox carrying these labels; returns how many there were."""
    deleted = 0
    with Daytona() as client:
        for listed in client.v0.list(ListSandboxesQuery(labels=labels)):
            # The list lags deletions by seconds (a deleted sandbox still lists as started), so
            # each one is read again before it counts as a leak.
            try:
                sandbox = client.v0.get(listed.id)
                if sandbox.state in (SandboxState.DESTROYED, SandboxState.DESTROYING):
                    continue
                client.v0.delete(sandbox, wait=True)
            except DaytonaNotFoundError:
                continue
            deleted += 1
    return deleted


def sandbox_usd(cpu: int, memory_gib: int, disk_gib: int, seconds: float) -> float:
    """List-price estimate for one sandbox of this shape over this wall time."""
    per_second = (
        cpu * USD_PER_CPU_SECOND
        + memory_gib * USD_PER_GIB_SECOND
        + max(0, disk_gib - FREE_DISK_GIB) * USD_PER_DISK_GIB_SECOND
    )
    return per_second * seconds
