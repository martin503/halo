from collections.abc import Callable
from pathlib import Path

import pytest
from daytona.v0 import DaytonaBadGatewayError, DaytonaBadRequestError, ExecuteResponse
from pydantic import ValidationError

# Through vtc.agent: importing it first points mini-swe-agent's config folder into runs/.
from vtc.agent.daytona_sandbox import (
    DaytonaEnvironmentConfig,
    Submitted,
    create_retrying,
    observation,
    raise_if_submitted,
)
from vtc.agent.run import (
    DAYTONA_ENVIRONMENT,
    RunConfig,
    Sandbox,
    build_mini_config,
    instance_config,
    load_yaml_model,
    sandbox_usd,
)

ROOT = Path(__file__).parents[2]
FETCH_GITHUB = (
    "import urllib.request; urllib.request.urlopen('https://api.github.com', timeout=10)"
)
DAYTONA = Sandbox(
    backend='daytona',
    cpu=1.0,
    memory_mib=2048,
    disk_gib=10,
    runtime_timeout_seconds=3600,
    block_network=True,
    task_env=True,
)


def _daytona_mini_config() -> dict:
    config = load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml')
    return build_mini_config(config.model_copy(update={'sandbox': DAYTONA}), seed=3)


def test_daytona_environment_keeps_the_swebench_shell_settings() -> None:
    """The merged config must reach the environment with the same cwd, timeout and env as Modal."""
    parsed = DaytonaEnvironmentConfig(
        **{
            k: v
            for k, v in _daytona_mini_config()['environment'].items()
            if k != 'environment_class'
        },
        image='docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest',
    )
    assert {
        'cwd': parsed.cwd,
        'timeout': parsed.timeout,
        'bash_env': parsed.env.get('BASH_ENV'),
        'pager': parsed.env.get('PAGER'),
        'shape': (parsed.cpu, parsed.memory_gib, parsed.disk_gib),
        'block_network': parsed.block_network,
        'lifetime_seconds': parsed.lifetime_seconds,
    } == {
        'cwd': '/testbed',
        'timeout': 60,
        'bash_env': '/root/.bashrc',
        'pager': 'cat',
        'shape': (1, 2, 10),
        'block_network': True,
        'lifetime_seconds': 3600,
    }


def test_daytona_instance_config_labels_and_names_the_image() -> None:
    mini = _daytona_mini_config()
    tagged = instance_config(
        mini,
        DAYTONA,
        {'vtc_run': 'r', 'vtc_instance': 'i'},
        {'instance_id': 'django__django-11119'},
    )
    environment = tagged['environment']
    assert {
        'class': environment['environment_class'],
        'labels': environment['labels'],
        'image': environment['image'],
        'shared_untouched': 'labels' not in mini['environment'],
    } == {
        'class': DAYTONA_ENVIRONMENT,
        'labels': {'vtc_run': 'r', 'vtc_instance': 'i'},
        'image': 'docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest',
        'shared_untouched': True,
    }


@pytest.mark.parametrize(
    'fields',
    [{'disk_gib': None}, {'block_network': False}, {'task_env': False}],
    ids=['no-disk', 'network-open', 'replaced-env'],
)
def test_daytona_sandbox_needs_disk_a_blocked_network_and_the_task_env(fields: dict) -> None:
    with pytest.raises(ValidationError):
        Sandbox.model_validate({**DAYTONA.model_dump(), **fields})


def test_daytona_sandbox_cost_at_list_prices() -> None:
    # One hour of 1 CPU ($0.0504) + 2 GiB ($0.0162 each) + 10 GiB disk, 5 GiB free
    # (5 x $0.000108): 0.0504 + 0.0324 + 0.00054 = 0.08334.
    assert sandbox_usd(DAYTONA, 3600) == pytest.approx(0.08334)


@pytest.mark.parametrize('fields', [{'cpu': 1.5}, {'memory_mib': 1536}], ids=['cpu', 'memory'])
def test_daytona_sandbox_takes_whole_units(fields: dict) -> None:
    with pytest.raises(ValidationError):
        Sandbox.model_validate({**DAYTONA.model_dump(), **fields})


def test_observation_of_an_exit() -> None:
    response = ExecuteResponse(exit_code=2, result='out\nerr\n')
    assert observation(response) == {'output': 'out\nerr\n', 'returncode': 2, 'exception_info': ''}


def test_submission_needs_the_marker_and_exit_code_zero() -> None:
    marker = {'output': 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\ndiff --git a b\n', 'returncode': 0}
    raise_if_submitted({**marker, 'returncode': 1})  # a failed submit is just an observation
    with pytest.raises(Submitted) as caught:
        raise_if_submitted(marker)
    assert caught.value.messages[0]['extra']['submission'] == 'diff --git a b\n'


@pytest.mark.network
def test_daytona_sandbox_runs_commands_with_the_network_blocked() -> None:
    # Real Daytona sandbox (1 core, 2 GiB, about a minute): needs DAYTONA_API_KEY.
    import os
    import uuid

    from vtc.agent.daytona_sandbox import DaytonaEnvironment, delete_labeled_sandboxes
    from vtc.agent.proxy import route_daytona_through_proxy

    route_daytona_through_proxy(os.environ)  # as `vtc run` does, for proxied dev machines

    labels = {'vtc_run': f'test-{uuid.uuid4().hex[:8]}', 'vtc_instance': 'i'}
    env = DaytonaEnvironment(
        image='docker.io/library/python:3.12-slim',
        labels=labels,
        timeout=30,
        disk_gib=10,
        env={'VTC_PROBE': 'set'},
    )
    try:
        shell = env.execute(
            {'command': 'echo "$VTC_PROBE ${BASH_VERSION:+bash} $(command -v python)"'}
        )
        echo = env.execute({'command': 'echo out; echo err >&2; exit 3'})
        fetch = env.execute({'command': 'pip download --no-deps -d /tmp requests'})
        url = env.execute({'command': f'python -c "{FETCH_GITHUB}"'})
        slow = env.execute({'command': 'sleep 20'}, timeout=3)
    finally:
        env.stop()
    left = delete_labeled_sandboxes(labels)
    assert {
        'shell': shell['output'].split(),
        'echo': (echo['returncode'], sorted(echo['output'].split())),
        'pip_failed': fetch['returncode'] != 0,
        'url_failed': url['returncode'] != 0,
        'timeout': slow['returncode'],
        'left_running': left,
    } == {
        'shell': ['set', 'bash', '/usr/local/bin/python'],  # env added, bash, the image's PATH
        'echo': (3, ['err', 'out']),
        'pip_failed': True,
        'url_failed': True,
        'timeout': -1,
        'left_running': 0,
    }


def _creator(outcomes: list[object]) -> Callable[[], object]:
    def create() -> object:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return create


DISK = DaytonaBadRequestError(
    'Failed to create sandbox: Total disk limit exceeded. Maximum: 300GiB.'
)


def test_create_waits_out_the_disk_limit_and_bad_gateways() -> None:
    waited: list[float] = []
    create = _creator([DISK, DaytonaBadGatewayError('502 Bad Gateway'), DISK, 'sandbox'])
    result = create_retrying(create, waited.append, waits=(1, 2, 3, 4))
    assert (result, waited) == ('sandbox', [1, 2, 3])


def test_create_raises_other_bad_requests_at_once() -> None:
    waited: list[float] = []
    create = _creator([DaytonaBadRequestError('invalid image reference')])
    with pytest.raises(DaytonaBadRequestError, match='invalid image'):
        create_retrying(create, waited.append, waits=(1, 2))
    assert waited == []


def test_create_gives_up_after_the_last_wait() -> None:
    waited: list[float] = []
    with pytest.raises(DaytonaBadRequestError, match='disk limit'):
        create_retrying(_creator([DISK, DISK, DISK]), waited.append, waits=(1, 2))
    assert waited == [1, 2]
