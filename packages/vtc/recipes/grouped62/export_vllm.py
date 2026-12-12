"""The probe adapters as vLLM adapter directories, through Halo's own export code (names, expert layout, scaling),
with its two Mini refusals bypassed for this check only: the family gate of adapter sync (Mini lists no backend) and
the engine's own reasons (which may predate the vLLM build that serves Mini). Run inside the Halo image:

  python /exp/export_vllm.py /mnt/vtc/runs/261210_sft_mini200 [<run>/checkpoint-<N>[=<name>] ...]

Each named checkpoint goes to <runs>/engine/<name>/ (default <run>-<N>; Halo's export). With none named: each probe run's last
checkpoint to <runs>/engine/<run>/, and for probe_full also
<runs>/engine/probe_full_noexpert/ (the same adapter, every expert lora_B zeroed). Prints, per run, the norm of the
trained lora_B per module kind in Halo's checkpoint (a kind at 0 took no gradient) and the exported tensor names,
then one line {"export": ...}.
"""

import json
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

import halo.entrypoints.engine_adapter_export as export_module

REVISION = 'fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'
PROBES = ('probe_attn', 'probe_full')


def main(runs: str, targets: list[str]) -> None:
    """``targets``: checkpoints as <run>/checkpoint-<N>, exported to engine/<run>-<N>; none: the probes' last."""
    export_module.reject_unsyncable_config = lambda *args, **kwargs: None
    export_module._engine_reasons = lambda *args, **kwargs: []
    root = Path(runs)
    summary = {}
    for run, checkpoint, name in _targets(root, targets):
        if checkpoint is None:
            summary[run] = 'no checkpoint'
            continue
        assert (checkpoint / 'trainer_state.json').exists(), f'{checkpoint} is incomplete (no trainer_state.json)'
        out = root / 'engine' / name
        if out.exists():
            shutil.rmtree(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        export_module.export_engine_adapter(
            str(checkpoint), str(out), rollout_backend='vllm', base_revision=REVISION, trust_remote_code=None
        )
        summary[name] = {
            'checkpoint': str(checkpoint),
            'halo_lora_b_norms': _b_norms(checkpoint),
            'engine': _describe(out),
        }
        if name == 'probe_full':
            summary['probe_full_noexpert'] = _zero_expert_b(out, root / 'engine' / 'probe_full_noexpert')
    print(json.dumps({'export': summary}), flush=True)


def _targets(root: Path, targets: list[str]) -> list[tuple[str, Path | None, str]]:
    if targets:
        out = []
        for target in targets:
            path, _, name = target.partition('=')
            run, checkpoint = path.split('/')
            out.append((run, root / run / checkpoint, name or f'{run}-{checkpoint.split("-")[1]}'))
        return out
    out = []
    for run in PROBES:
        checkpoints = sorted((root / run).glob('checkpoint-*'), key=lambda p: int(p.name.split('-')[1]))
        out.append((run, checkpoints[-1] if checkpoints else None, run))
    return out


def _b_norms(checkpoint: Path) -> dict[str, float]:
    weights = next(checkpoint.glob('adapter_model*.safetensors'))
    norms: dict[str, float] = defaultdict(float)
    for key, tensor in load_file(str(weights)).items():
        if 'lora_B' not in key:
            continue
        kind = re.sub(r'\.\d+\.', '.N.', key).split('layers.N.', 1)[-1]
        norms[kind] += float(tensor.float().pow(2).sum())
    return {kind: total ** 0.5 for kind, total in sorted(norms.items())}


def _describe(directory: Path) -> dict:
    config = json.loads((directory / 'adapter_config.json').read_text())
    tensors = load_file(str(next(directory.glob('*.safetensors'))))
    kinds = defaultdict(list)
    for key, tensor in tensors.items():
        kinds[re.sub(r'\.\d+\.', '.N.', key)].append(list(tensor.shape))
    return {
        'files': sorted(p.name for p in directory.iterdir()),
        'config': {k: config.get(k) for k in ('r', 'lora_alpha', 'target_modules', 'use_rslora')},
        'tensors': {kind: {'count': len(shapes), 'shape': shapes[0]} for kind, shapes in sorted(kinds.items())},
    }


def _zero_expert_b(source: Path, target: Path) -> dict:
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    weights = next(target.glob('*.safetensors'))
    tensors = load_file(str(weights))
    zeroed = [key for key in tensors if '.mlp.' in key and 'lora_B' in key]
    assert zeroed, 'probe_full exported no expert lora_B to zero'
    for key in zeroed:
        tensors[key] = torch.zeros_like(tensors[key])
    save_file(tensors, str(weights), metadata={'format': 'pt'})
    return {'zeroed_tensors': len(zeroed)}


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
