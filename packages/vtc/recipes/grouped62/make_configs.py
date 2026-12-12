"""Write configs/*.yaml: Halo's Inkling-2-Mini 1-GPU LoRA recipe (examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml)
with this experiment's data fields and choices.

  uv run python recipes/grouped62/make_configs.py

- probe_attn / probe_full: 4 steps, one row each (the longest training rows), LR 1e-3 constant so the 4-step adapter
  moves log-probs enough for the parity checks; eval (full logits, dumped per token) on the 2 text-only parity rows
  at step 0 (the base: LoRA B starts at 0) and step 4. probe_full adds native expert LoRA (Halo's grouped adapters).
- main: LR 3e-4, 6 warm-up steps then constant, 1 epoch over train.jsonl (991 rows, 8 rows per step), adapter and
  optimizer saved every 13 steps, held-out loss (60 rows) at step 0 and every 13 steps through the fused loss.
"""

from pathlib import Path

import yaml

HERE = Path(__file__).parent
ATTN = (
    r'.*language_model\.layers\.\d+\.self_attn\.'
    r'((q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|o_proj\.gate_proj)'
)
# List form: a regex string drops expert targets (agent-docs/models/inkling2.md#lora). Suffix entries; none matches
# the vision tower, whose attention linears are not `*.linear` and which has no `o_proj.gate_proj`.
FULL = [
    'q_proj.linear', 'k_proj.linear', 'v_proj.linear', 'relative_position_bias.linear', 'o_proj.linear',
    'o_proj.gate_proj', 'gate_up_proj', 'down_proj',
]
VOLUME_RUNS = '/mnt/vtc/runs/261210_sft_mini200'

BASE = {
    'model_name_or_path': 'thinkingmachines/Inkling-2-Mini',
    'model_revision': 'fcd43a4241eb71e9f56f5f4d4bb125438cc613d9',
    'pad_token': '<|endoftext|>',
    'moe_balancing': 'none',
    'use_peft': True,
    'lora_r': 16,
    'lora_alpha': 32,
    'lora_dropout': 0.0,
    'liger_kernel_config': {'fused_linear_cross_entropy': True},
    'conversation_field': 'messages',
    'tools_field': 'tools',
    'reasoning_effort_field': 'effort',
    'assistant_message_template': '<|message_model|>',
    'dataset_num_proc': 1,
    'packing': False,
    'max_length': 52000,
    'per_device_train_batch_size': 1,
    'per_device_eval_batch_size': 1,
    'gradient_checkpointing_kwargs': {'use_reentrant': True},
    'seed': 20261210,
    'logging_steps': 1,
    'report_to': 'wandb',
    'enable_efficiency_metrics': True,
}


def probe(name: str, targets: str | list[str]) -> dict:
    return {
        **BASE,
        'lora_target_modules': targets,
        'dataset': '/tmp/vtc_data/probe',
        'gradient_accumulation_steps': 1,
        'learning_rate': 1.0e-3,
        'lr_scheduler_type': 'constant',
        'max_steps': 4,
        'output_dir': f'{VOLUME_RUNS}/{name}',
        'save_strategy': 'steps',
        'save_steps': 4,
        'save_only_model': False,
        'eval_strategy': 'steps',
        'eval_steps': 4,
        'eval_on_start': True,
        'prediction_loss_only': True,
        'run_name': f'261210_sft_mini200-{name}',
    }


def probe_long() -> dict:
    """Memory and schedule probe for the big run (2026-12-11): 3 steps on the longest row of all training data
    (small22 tortoise-orm-277 block 16, 59,983 tokens) at max_length 60,000, with the planned two-stage schedule
    type (warmup_stable_decay through lr_scheduler_kwargs; 1 warm-up, 1 stable, 1 decay step) so the log shows
    whether Halo accepts it and what LR each step gets. No eval, no save."""
    return {
        **BASE,
        'lora_target_modules': FULL,
        'max_length': 60000,
        'dataset': '/tmp/vtc_data/probe_long',
        'gradient_accumulation_steps': 1,
        'learning_rate': 3.0e-4,
        'lr_scheduler_type': 'warmup_stable_decay',
        'lr_scheduler_kwargs': {'num_stable_steps': 1, 'num_decay_steps': 1, 'decay_type': 'cosine'},
        'warmup_steps': 1,
        'max_steps': 3,
        'output_dir': f'{VOLUME_RUNS}/probe_long',
        'save_strategy': 'no',
        'eval_strategy': 'no',
        'run_name': '261210_sft_mini200-probe_long',
    }


def main_run(targets: str | list[str]) -> dict:
    return {
        **BASE,
        'lora_target_modules': targets,
        'dataset': '/mnt/vtc/data/261210_sft_mini200/split',
        'gradient_accumulation_steps': 8,
        'learning_rate': 3.0e-4,
        'lr_scheduler_type': 'constant_with_warmup',
        'warmup_steps': 6,
        'num_train_epochs': 1.0,
        'output_dir': f'{VOLUME_RUNS}/main',
        'save_strategy': 'steps',
        'save_steps': 13,
        'save_total_limit': None,
        'save_only_model': False,
        'eval_strategy': 'steps',
        'eval_steps': 13,
        'eval_on_start': True,
        'prediction_loss_only': True,
        'run_name': '261210_sft_mini200-main',
        # 1,051 rows of up to 49k tokens through the VLM row map and the over-length filter (about 1.6 s and 0.3 s per
        # large row on one process in the probes): 8 processes on the train function's 8 cores.
        'dataset_num_proc': 8,
    }


def grouped_run(targets: str | list[str]) -> dict:
    """main_run on the trajectory-grouped order (group_rows.py: 16-row windows of whole trajectories, read in file
    order; user decisions 2026-12-10): 16 rows per step, warm-up 10 steps, then constant to the end of the epoch
    (62 steps; no decay, so a checkpoint can be continued), saves and held-out evals at step 31 (50%) and 62; no
    step-0 eval (main's: 0.5010 on the same held-out rows and base)."""
    return {
        **main_run(targets),
        'dataset': '/mnt/vtc/data/261210_sft_mini200/split_grouped',
        'gradient_accumulation_steps': 16,
        'warmup_steps': 10,
        'num_train_epochs': 1.0,
        'save_steps': 31,
        'eval_steps': 31,
        'eval_on_start': False,
        'output_dir': f'{VOLUME_RUNS}/grouped',
        'run_name': '261210_sft_mini200-grouped',
    }


def main() -> None:
    out = HERE / 'configs'
    out.mkdir(exist_ok=True)
    configs = {
        'probe_attn': probe('probe_attn', ATTN),
        'probe_full': probe('probe_full', FULL),
        'main_attn': main_run(ATTN),
        'main_full': main_run(FULL),
        'main_grouped': grouped_run(FULL),
        'probe_long': probe_long(),
    }
    for name, config in configs.items():
        (out / f'{name}.yaml').write_text(
            f'# Written by make_configs.py ({name}); see its docstring.\n' + yaml.safe_dump(config, sort_keys=False)
        )


if __name__ == '__main__':
    main()
