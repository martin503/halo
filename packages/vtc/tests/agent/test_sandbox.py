import os
import uuid

import pytest

from vtc.agent.proxy import route_swerex_through_proxy
from vtc.agent.run import terminate_sandboxes
from vtc.agent.sandbox import OfflineModalEnvironment

IMAGE = 'docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest'


@pytest.mark.network
def test_offline_sandbox_runs_commands_but_reaches_nothing_outside() -> None:
    # Real Modal sandbox on a SWE-bench image (image build once, then seconds): needs Modal
    # credentials. The runtime must answer through its tunnel; PyPI and GitHub must not.
    route_swerex_through_proxy(os.environ)  # as `vtc run` does, for proxied dev machines
    tags = {'vtc_run': f'test-{uuid.uuid4().hex[:8]}', 'vtc_instance': 'offline'}
    env = OfflineModalEnvironment(
        image=IMAGE, cwd='/testbed', timeout=60, modal_sandbox_kwargs={'cpu': 1.0, 'tags': tags}
    )
    try:
        echo = env.execute({'command': 'echo ok'})
        pip = env.execute({'command': 'pip download django==4.2.16 --no-deps -d /tmp/x 2>&1'})
        curl = env.execute({'command': 'curl -sS --max-time 10 https://api.github.com 2>&1'})
    finally:
        terminate_sandboxes(tags)
    # The failures must be network failures, not missing tools.
    assert {
        'echo': (echo['returncode'], echo['output'].strip()),
        'pip_offline': '(from versions: none)' in pip['output'],
        'curl_refused': 'Failed to connect' in curl['output'],
    } == {'echo': (0, 'ok'), 'pip_offline': True, 'curl_refused': True}
