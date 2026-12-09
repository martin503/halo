import asyncio
from typing import Any

import modal
from minisweagent.environments.extra.swerex_modal import (
    SwerexModalEnvironment,
    SwerexModalEnvironmentConfig,
)
from swerex.deployment.modal import ModalDeployment
from swerex.runtime.abstract import Command as RexCommand

# The SWE-ReX this package's client speaks; the runtime inside the sandbox must match it.
SWEREX_VERSION = '1.4.0'


def offline_image(registry_image: str) -> modal.Image:
    """The task image with the SWE-ReX runtime installed at build time.

    SWE-ReX normally starts its runtime with `pipx run swe-rex`, which downloads it when the
    sandbox starts; with outbound network blocked that download fails, so it is baked in here.
    """
    return (
        modal.Image.from_registry(registry_image)
        .apt_install('pipx')
        .run_commands(
            f'pipx install swe-rex=={SWEREX_VERSION}',
            'ln -sf /root/.local/bin/swerex-remote /usr/local/bin/swerex-remote',
        )
    )


class OfflineModalEnvironment(SwerexModalEnvironment):
    """mini-swe-agent's SWE-ReX Modal environment with the sandbox's outbound traffic blocked.

    With network, agents fetched later releases of the project under test (newer Django and
    pytest wheels, GitHub issue and PR searches), which contain the reference fix
    (PLAN.md, decision log 2026-12-08). The runtime tunnel into the sandbox still works.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.config = SwerexModalEnvironmentConfig(**kwargs)
        self.deployment = ModalDeployment(
            image=offline_image(self.config.image),
            startup_timeout=self.config.startup_timeout,
            runtime_timeout=self.config.runtime_timeout,
            deployment_timeout=self.config.deployment_timeout,
            install_pipx=False,
            # An empty allowlist blocks all outbound traffic; `block_network=True` would too, but
            # Modal refuses it with open ports, and the runtime is reached through one.
            modal_sandbox_kwargs={
                **self.config.modal_sandbox_kwargs,
                'outbound_domain_allowlist': [],
            },
        )
        asyncio.run(self.deployment.start())


class TaskEnvModalEnvironment(OfflineModalEnvironment):
    """`OfflineModalEnvironment` whose commands run as `bash -c` with `env` added to the image's
    environment, as on Daytona and in mini-swe-agent's Docker environment.

    SWE-ReX's Modal environment runs `sh -c` with `env` replacing the environment, so
    swebench.yaml's `BASH_ENV` never activates the task's conda env and `python` is the system
    Python (PLAN.md decision log 2026-12-09).
    """

    def execute(
        self, action: dict, cwd: str = '', *, timeout: int | None = None
    ) -> dict[str, Any]:
        command = action.get('command', '') if isinstance(action, dict) else action
        try:
            result = asyncio.run(
                self.deployment.runtime.execute(
                    RexCommand(
                        command=bash_with_env(command, self.config.env),
                        shell=False,
                        check=False,
                        cwd=cwd or self.config.cwd,
                        timeout=timeout or self.config.timeout,
                        merge_output_streams=True,
                    )
                )
            )
            output = {
                'output': result.stdout,
                'returncode': result.exit_code,
                'exception_info': '',
            }
        except Exception as exc:  # the parent's handling: any runtime failure is an observation
            output = {
                'output': str(exc),
                'returncode': -1,
                'exception_info': f'An error occurred while executing the command: {exc}',
                'extra': {'exception_type': type(exc).__name__, 'exception': str(exc)},
            }
        self._check_finished(output)
        return output


def bash_with_env(command: str, env: dict[str, str]) -> list[str]:
    """argv running `command` under `bash -c` with `env` added to the inherited environment."""
    return ['env', *(f'{name}={value}' for name, value in env.items()), 'bash', '-c', command]
