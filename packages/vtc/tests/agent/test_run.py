from pathlib import Path

import pytest

from vtc.agent.run import (
    RunConfig,
    Sandbox,
    TaskSubset,
    build_mini_config,
    in_task_order,
    instance_config,
    load_yaml_model,
    sandbox_usd,
    terminate_sandboxes,
)
from vtc.agent.sandbox import bash_with_env

ROOT = Path(__file__).parents[2]
MODAL = Sandbox(cpu=1.0, memory_mib=2048, runtime_timeout_seconds=3600)


def test_baseline_config_and_subset_load() -> None:
    config = load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml')
    subset = load_yaml_model(TaskSubset, ROOT / config.tasks)
    assert (len(subset.instance_ids), len(set(subset.instance_ids)), config.level) == (
        100,
        100,
        'L0',
    )


def test_mini_config_uses_our_model_sandbox_and_limits() -> None:
    config = load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml')
    mini = build_mini_config(config, seed=3)
    assert {
        'model_class': mini['model']['model_class'],
        'seed': mini['model']['seed'],
        'environment': mini['environment']['environment_class'],
        'sandbox': mini['environment']['modal_sandbox_kwargs'],
        'cost_limit': mini['agent']['cost_limit'],
        'observation_template_kept': bool(mini['model']['observation_template']),
    } == {
        'model_class': 'vtc.agent.model.InklingTinkerModel',
        'seed': 3,
        'environment': 'swerex_modal',
        'sandbox': {'cpu': 1.0, 'memory': 2048},
        'cost_limit': 0,
        'observation_template_kept': True,
    }


def test_blocked_network_uses_the_offline_environment() -> None:
    config = load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml')
    blocked = config.model_copy(
        update={'sandbox': config.sandbox.model_copy(update={'block_network': True})}
    )
    environments = [
        build_mini_config(c, seed=3)['environment']['environment_class'] for c in (config, blocked)
    ]
    assert environments == ['swerex_modal', 'vtc.agent.sandbox.OfflineModalEnvironment']


def test_sandbox_cost_at_modal_sandbox_rates() -> None:
    # One hour of 1 core + 2 GiB: 3600 * (0.00003942 + 2 * 0.00000667) = 0.189936.
    sandbox = Sandbox(cpu=1.0, memory_mib=2048, runtime_timeout_seconds=3600)
    assert sandbox_usd(sandbox, 3600) == pytest.approx(0.189936)


def test_instance_config_tags_a_copy() -> None:
    shared = {'environment': {'modal_sandbox_kwargs': {'cpu': 1.0}}, 'agent': {}}
    tagged = instance_config(
        shared, MODAL, {'vtc_run': 'r', 'vtc_instance': 'i'}, {'instance_id': 'a__b-1'}
    )
    assert {'shared': shared['environment'], 'tagged': tagged['environment']} == {
        'shared': {'modal_sandbox_kwargs': {'cpu': 1.0}},
        'tagged': {
            'modal_sandbox_kwargs': {'cpu': 1.0, 'tags': {'vtc_run': 'r', 'vtc_instance': 'i'}}
        },
    }


def test_offline_instance_config_names_the_task_image() -> None:
    shared = {
        'environment': {
            'environment_class': 'vtc.agent.sandbox.OfflineModalEnvironment',
            'modal_sandbox_kwargs': {},
        }
    }
    tagged = instance_config(shared, MODAL, {}, {'instance_id': 'django__django-11119'})
    assert tagged['environment']['image'] == (
        'docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest'
    )


@pytest.mark.network
def test_terminate_sandboxes_stops_tagged_sandbox() -> None:
    # Real Modal sandbox (1 CPU, seconds): needs Modal credentials.
    import uuid

    import modal

    tags = {'vtc_run': f'test-{uuid.uuid4().hex[:8]}', 'vtc_instance': 'i'}
    app = modal.App.lookup('vtc-tests', create_if_missing=True)
    sandbox = modal.Sandbox.create('sleep', '600', app=app, tags=tags, timeout=300, cpu=1.0)
    first = terminate_sandboxes(tags, app_name='vtc-tests')
    assert {
        'terminated': first,
        'exited': sandbox.poll() is not None,
        'again': terminate_sandboxes(tags, app_name='vtc-tests'),
    } == {
        'terminated': 1,
        'exited': True,
        'again': 0,
    }


def test_task_env_selects_the_bash_environment_only_when_asked() -> None:
    config = load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml')
    offline = config.sandbox.model_copy(update={'block_network': True})
    fixed = offline.model_copy(update={'task_env': True})
    environments = [
        build_mini_config(config.model_copy(update={'sandbox': s}), seed=3)['environment'][
            'environment_class'
        ]
        for s in (offline, fixed)
    ]
    assert environments == [
        'vtc.agent.sandbox.OfflineModalEnvironment',
        'vtc.agent.sandbox.TaskEnvModalEnvironment',
    ]


def test_bash_with_env_adds_variables_and_keeps_the_command_whole() -> None:
    command = "cd /testbed && python -c 'print(1)' | tail -1"
    assert bash_with_env(command, {'PAGER': 'cat', 'BASH_ENV': '/root/.bashrc'}) == [
        'env',
        'PAGER=cat',
        'BASH_ENV=/root/.bashrc',
        'bash',
        '-c',
        command,
    ]


def _rebench_instance() -> dict[str, str]:
    return {
        'instance_id': '0b01001001__spectree-64',
        'problem_statement': 'issue',
        'docker_image': 'docker.io/swerebenchv2/0b01001001-spectree@sha256:be06',
        'workdir': '/spectree',
    }


def test_rebench_instance_config_moves_cwd_and_prompt_to_the_task_workdir() -> None:
    mini = build_mini_config(
        load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml'), 1
    )
    own = instance_config(mini, MODAL, {}, _rebench_instance())
    template = own['agent']['instance_template']
    result = {
        'cwd': own['environment']['cwd'],
        'names_workdir': 'files in /spectree (this is the working directory' in template,
        'testbed_left': '/testbed' in template,
        'shared_untouched': mini['agent']['instance_template'].count('/testbed'),
    }
    assert result == {
        'cwd': '/spectree',
        'names_workdir': True,
        'testbed_left': False,
        'shared_untouched': 1,
    }


def test_swebench_instance_config_keeps_agent_and_cwd() -> None:
    mini = build_mini_config(
        load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml'), 1
    )
    own = instance_config(mini, MODAL, {}, {'instance_id': 'django__django-11119'})
    assert (own['agent'], own['environment']['cwd']) == (mini['agent'], '/testbed')


def test_swe_rebench_subset_needs_a_revision() -> None:
    with pytest.raises(ValueError, match='pinned revision'):
        TaskSubset(
            id='x',
            dataset='ibragim-bad/SWE-rebench-V2.1-harbor',
            split='train',
            selection='x',
            instance_ids=['a'],
        )


def test_each_sampling_provider_goes_with_its_model_class_only() -> None:
    config = load_yaml_model(RunConfig, ROOT / 'configs/runs/baseline-l0-paid.yaml').model_dump()
    results = {}
    for name, provider, model_class in [
        ('tinker_text', 'tinker', 'vtc.agent.model.InklingTinkerModel'),
        ('nebius_block', 'nebius', 'vtc.agent.block_model.NebiusBlockModel'),
        ('nebius_text', 'nebius', 'vtc.agent.model.InklingTinkerModel'),
        ('tinker_nebius_class', 'tinker', 'vtc.agent.block_model.NebiusBlockModel'),
        ('vllm_block', 'vllm', 'vtc.agent.block_model.VllmBlockModel'),
        ('vllm_nebius_class', 'vllm', 'vtc.agent.block_model.NebiusBlockModel'),
        ('nebius_vllm_class', 'nebius', 'vtc.agent.block_model.VllmBlockModel'),
        ('tinker_vllm_class', 'tinker', 'vtc.agent.block_model.VllmBlockModel'),
        ('vllm_text', 'vllm', 'vtc.agent.block_model.VllmTextModel'),
        ('tinker_vllm_text_class', 'tinker', 'vtc.agent.block_model.VllmTextModel'),
    ]:
        try:
            RunConfig.model_validate(config | {'provider': provider, 'model_class': model_class})
            results[name] = 'ok'
        except ValueError:
            results[name] = 'refused'
    assert results == {
        'tinker_text': 'ok',
        'nebius_block': 'ok',
        'nebius_text': 'refused',
        'tinker_nebius_class': 'refused',
        'vllm_block': 'ok',
        'vllm_nebius_class': 'refused',
        'nebius_vllm_class': 'refused',
        'tinker_vllm_class': 'refused',
        'vllm_text': 'ok',
        'tinker_vllm_text_class': 'refused',
    }


def _verified_subset(ids: list[str]) -> TaskSubset:
    return TaskSubset(
        id='x',
        dataset='princeton-nlp/SWE-bench_Verified',
        split='test',
        selection='x',
        instance_ids=ids,
    )


def test_instances_start_in_the_task_files_order_not_the_datasets() -> None:
    rows = [{'instance_id': i, 'n': n} for n, i in enumerate(['a', 'b', 'c', 'd'])]
    ordered = in_task_order(rows, ['c', 'a', 'd'], _verified_subset(['c', 'a', 'd']))
    assert [r['instance_id'] for r in ordered] == ['c', 'a', 'd']


def test_an_instance_missing_from_the_dataset_is_an_error() -> None:
    rows = [{'instance_id': 'a'}]
    with pytest.raises(ValueError, match='1 instances not in'):
        in_task_order(rows, ['a', 'z'], _verified_subset(['a', 'z']))
