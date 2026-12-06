from pathlib import Path

import pytest

from vtc.agent.run import (
    RunConfig,
    Sandbox,
    TaskSubset,
    build_mini_config,
    load_yaml_model,
    sandbox_usd,
)

ROOT = Path(__file__).parents[2]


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


def test_sandbox_cost_at_modal_sandbox_rates() -> None:
    # One hour of 1 core + 2 GiB: 3600 * (0.00003942 + 2 * 0.00000667) = 0.189936.
    sandbox = Sandbox(cpu=1.0, memory_mib=2048, runtime_timeout_seconds=3600)
    assert sandbox_usd(sandbox, 3600) == pytest.approx(0.189936)
