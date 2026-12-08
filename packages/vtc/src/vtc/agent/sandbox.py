import asyncio
from typing import Any

import modal
from minisweagent.environments.extra.swerex_modal import (
    SwerexModalEnvironment,
    SwerexModalEnvironmentConfig,
)
from swerex.deployment.modal import ModalDeployment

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
