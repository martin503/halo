"""SFT of Inkling-2-Mini (LoRA) on the mini200 rows in the Halo image (hopper-1.3.0, this checkout mounted over
/workspace), plus the CPU checks and the adapter export for vLLM.

  uv run python recipes/grouped62/modal_app.py --only check,probe_attn,probe_full --max-runs 3  # dry run
  uv run modal run recipes/grouped62/modal_app.py --only check,probe_attn,probe_full --max-runs 3

Runs (RUNS): check (CPU collator check), probe_attn / probe_full (H200, 4 steps, logprob dump for parity), export
(CPU: vLLM adapter dirs from the probe checkpoints), prep (CPU: the main run's save_to_disk split from the uploaded
JSONLs), main_attn / main_full (H200, the full run). Records: out/modal/<name>.json and .log. Training outputs and
checkpoints live on the vtc-halo volume under /mnt/vtc/runs/261210_sft_mini200/<run>/.
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path

import modal

EXP = Path(__file__).parent
REPO = EXP.parents[3] if modal.is_local() else EXP
UNMOUNTED = (
    '.git', 'packages', 'competition_docs', '.claude', '.agents', '.env.example', '.ruff_cache', '.pytest_cache',
)
MOUNTED = (
    '.devcontainer', '.dockerignore', '.editorconfig', '.github', '.gitignore', '.pre-commit-config.yaml',
    'AGENTS.md', 'APACHE-2.0.txt', 'CITATION.cff', 'CLAUDE.md', 'CODE_OF_CONDUCT.md', 'CONTRIBUTING.md',
    'Dockerfile', 'Dockerfile.sglang', 'Dockerfile.vllm', 'LICENSE', 'Makefile', 'README.md', 'SECURITY.md',
    'agent-docs', 'competition', 'docker', 'docker-compose.sglang.efa.yml', 'docker-compose.sglang.yml',
    'docker-compose.vllm.efa.yml', 'docker-compose.vllm.yml', 'examples', 'halo', 'human-docs', 'jinja-templates',
    'launcher-configs', 'logo.png', 'pyproject.toml', 'scripts', 'skills', 'tests', 'uv.lock',
)
DATA_FILES = (
    'check.jsonl', 'check_index.jsonl', 'probe_train.jsonl', 'parity.jsonl', 'train_index.jsonl',
    'train_grouped_index.jsonl', 'probe_long.jsonl',
)
SCRIPTS = ('launch.py', 'collator_check.py', 'export_vllm.py', 'reorder_rows.py')

# name -> (kind, timeout minutes). GPU runs are 1x H200.
RUNS = {
    'check': ('cpu', 25),
    'probe_attn': ('gpu', 25),
    'probe_full': ('gpu', 25),
    'export': ('cpu', 15),
    'prep': ('cpu', 40),
    'main_attn': ('gpu', 5 * 60),
    'main_full': ('gpu', 5 * 60),
    # The grouped run (group_rows.py): one epoch, 62 steps of 16 rows, expected about 2.5 h; killed at 3 h.
    'prep_grouped': ('cpu', 40),
    'main_grouped': ('gpu', 3 * 60),
    # 3 steps on the 59,983-token row at max_length 60,000, with the warmup_stable_decay schedule (make_configs.py).
    'probe_long': ('gpu', 25),
}
CPU_CORES, CPU_GIB = 8, 32
# The main run's host: dataset_num_proc 8 for the row map, and the collator's image decoding.
TRAIN_CORES, TRAIN_GIB = 8, 64
# The training process is killed after this long without a log line (a hang, not a slow step).
STALL_S = 15 * 60
# Checkpoints become visible to other containers only after a commit.
COMMIT_EVERY_S = 10 * 60

# modal.com/pricing, 2026-12-10: H200 $0.001386/s; CPU and memory at the non-preemptible rate (3x), the higher one.
USD_PER_H200_SECOND = 0.001386
USD_PER_CORE_SECOND = 0.00003942
USD_PER_GIB_SECOND = 0.00000666
HOST_CORES_PER_GPU, HOST_GIB_PER_GPU = 4, 64

VOLUME_PATH = '/mnt/vtc'
RUNS_DIR = f'{VOLUME_PATH}/runs/261210_sft_mini200'
DATA_DIR = f'{VOLUME_PATH}/data/261210_sft_mini200'
ENV = {
    'PYTHONPATH': '/workspace:/exp',
    'HF_HOME': f'{VOLUME_PATH}/hf',
    'HF_DATASETS_CACHE': '/tmp/hf_datasets',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'CUDA_DEVICE_MAX_CONNECTIONS': '1',
    'WANDB_PROJECT': 'vtc-halo',
    'WANDB_DIR': '/tmp/wandb',
}
# Fails unless Python imports the mounted Halo with the fused head (7b08742d) and per-message weights (f5831cec).
VERIFY = (
    'import halo; from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS as S; '
    'from halo.data.vlm_render import resolve_unweighted_ranges; '
    'spec = next(s for s in S if "inkling2_loop" in s.model_types); '
    'assert halo.__file__ == "/workspace/halo/__init__.py", halo.__file__; '
    'assert "Inkling2LoopForConditionalGeneration" in spec.causal_lm, spec; '
    'print("mounted halo:", halo.__file__)'
)
NOTABLE = re.compile(
    r"'loss'|'eval_loss'|grad_norm|num_unmasked_output_tokens_seen|tokens_per_second|\[vtc-dump\]|Traceback|Error"
    r'|OutOfMemory|out of memory|lora|LoRA|expert adapter|trainable|wandb'
)

app = modal.App('vtc-sft-mini200')
volume = modal.Volume.from_name('vtc-halo', create_if_missing=False, version=2)
wandb_secret = modal.Secret.from_name('wandb')


def _image() -> modal.Image:
    image = modal.Image.from_registry('public.ecr.aws/whitecircle/halo:hopper-1.3.0').entrypoint([]).env(ENV)
    for name in MOUNTED:
        local = REPO / name
        if not modal.is_local() or local.is_dir():
            image = image.add_local_dir(local, f'/workspace/{name}', ignore=['**/__pycache__', '**/*.pyc'])
        else:
            image = image.add_local_file(local, f'/workspace/{name}')
    for name in SCRIPTS:
        image = image.add_local_file(EXP / name, f'/exp/{name}')
    for name in DATA_FILES:
        # Recipe change: the probe and check files are optional; prep_grouped needs only the two index files.
        if modal.is_local() and not (EXP / 'out' / name).exists():
            continue
        image = image.add_local_file(EXP / 'out' / name, f'/exp/data/{name}')
    return image.add_local_dir(EXP / 'configs', '/exp/configs')


IMAGE = _image()


@app.function(image=IMAGE, cpu=CPU_CORES, memory=CPU_GIB * 1024, volumes={VOLUME_PATH: volume},
              timeout=RUNS['check'][1] * 60)
def check() -> dict:
    os.environ['HF_HUB_OFFLINE'] = '1'
    cmd = ['python', '/exp/collator_check.py', '/exp/configs/probe_attn.yaml', '/exp/data/check.jsonl',
           '/exp/data/check_index.jsonl']
    code, out, stalled = _run(cmd, stall_s=STALL_S)
    rows = [json.loads(line) for line in out.splitlines() if line.startswith('{"line"')]
    summary = next((json.loads(line)['summary'] for line in out.splitlines() if line.startswith('{"summary"')), None)
    return {'name': 'check', 'returncode': 'stalled' if stalled else code, 'rows': rows, 'summary': summary,
            'log': _verify() + out}


@app.function(image=IMAGE, gpu='H200', volumes={VOLUME_PATH: volume}, secrets=[wandb_secret],
              timeout=RUNS['probe_full'][1] * 60)
def probe(name: str) -> dict:
    os.environ.update({'HF_HUB_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': '0',
                       'VTC_DUMP_LOGPROBS': f'{RUNS_DIR}/{name}/eval_logprobs.jsonl'})
    Path(f'{RUNS_DIR}/{name}').mkdir(parents=True, exist_ok=True)
    Path(os.environ['VTC_DUMP_LOGPROBS']).unlink(missing_ok=True)
    files = ('{"train": "/exp/data/probe_long.jsonl"}' if name == 'probe_long' else
             '{"train": "/exp/data/probe_train.jsonl", "test": "/exp/data/parity.jsonl"}')
    target = '/tmp/vtc_data/probe_long' if name == 'probe_long' else '/tmp/vtc_data/probe'
    code, out, _ = _run(['python', '-c', (
        f'from datasets import load_dataset; ds = load_dataset("json", data_files={files}); '
        f'ds.save_to_disk("{target}"); print(ds)'
    )])
    if code != 0:
        raise RuntimeError(f'building the probe dataset failed:\n{out}')
    result = _train(name, ['python', '/exp/launch.py', f'/exp/configs/{name}.yaml'])
    volume.commit()
    return result


@app.function(image=IMAGE, gpu='H200', cpu=TRAIN_CORES, memory=TRAIN_GIB * 1024, volumes={VOLUME_PATH: volume},
              secrets=[wandb_secret], timeout=RUNS['main_full'][1] * 60)
def train(name: str) -> dict:
    # Per-token log-probs of the held-out rows up to 11k tokens (the 2 parity rows among them) at every eval.
    os.environ.update({'HF_HUB_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': '0', 'VTC_DUMP_MAX_TOKENS': '11000',
                       'VTC_DUMP_LOGPROBS': f'{RUNS_DIR}/{name}/eval_logprobs.jsonl'})
    if name == 'main_grouped':
        os.environ['VTC_SEQUENTIAL_SAMPLER'] = '1'
    Path(f'{RUNS_DIR}/{name}').mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def commit_periodically() -> None:
        while not stop.wait(COMMIT_EVERY_S):
            volume.commit()

    committer = threading.Thread(target=commit_periodically, daemon=True)
    committer.start()
    try:
        # The function's timeout is the longest run's; each run is killed at its own RUNS limit.
        return _train(name, ['python', '/exp/launch.py', f'/exp/configs/{name}.yaml'], wall_s=RUNS[name][1] * 60)
    finally:
        stop.set()
        volume.commit()


@app.function(image=IMAGE, cpu=CPU_CORES, memory=CPU_GIB * 1024, volumes={VOLUME_PATH: volume},
              timeout=RUNS['export'][1] * 60)
def export(targets: str = '') -> dict:
    os.environ['HF_HUB_OFFLINE'] = '1'
    volume.reload()
    cmd = ['python', '/exp/export_vllm.py', RUNS_DIR, *[t for t in targets.split(',') if t]]
    code, out, stalled = _run(cmd, stall_s=STALL_S)
    volume.commit()
    summary = next((json.loads(line) for line in out.splitlines() if line.startswith('{"export"')), None)
    return {'name': 'export', 'returncode': 'stalled' if stalled else code, 'summary': summary,
            'log': _verify() + out}


@app.function(image=IMAGE, cpu=CPU_CORES, memory=CPU_GIB * 1024, volumes={VOLUME_PATH: volume},
              timeout=RUNS['prep'][1] * 60)
def prep(variant: str = 'split', expected_sha256: str = '') -> dict:
    """``split``: train.jsonl + heldout.jsonl as the main run's dataset; ``grouped``: the trajectory-grouped order,
    checked against group_rows.py's sha256."""
    if variant == 'grouped':
        code, out, stalled = _run(['python', '/exp/reorder_rows.py', DATA_DIR, expected_sha256], stall_s=STALL_S)
        volume.commit()
        return {'name': 'prep_grouped', 'returncode': 'stalled' if stalled else code, 'log': out}
    code, out, stalled = _run(['python', '-c', (
        'import json; from datasets import load_dataset; '
        f'ds = load_dataset("json", data_files={{"train": "{DATA_DIR}/train.jsonl", '
        f'"test": "{DATA_DIR}/heldout.jsonl"}}); '
        f'ds.save_to_disk("{DATA_DIR}/split"); print(json.dumps({{k: len(v) for k, v in ds.items()}}))'
    )], stall_s=STALL_S)
    volume.commit()
    return {'name': 'prep', 'returncode': 'stalled' if stalled else code, 'log': out}


def _train(name: str, cmd: list[str], wall_s: float | None = None) -> dict:
    verified = _verify()
    peaks: dict[int, int] = {}
    total = {'mib': 0}
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_gpu_memory, args=(peaks, total, stop), daemon=True)
    sampler.start()
    start = time.monotonic()
    code, log, stalled = _run(cmd, stall_s=STALL_S, wall_s=wall_s)
    stop.set()
    sampler.join()
    return {
        'name': name,
        'command': ' '.join(cmd),
        'returncode': code,
        'killed_after_stall_s': STALL_S if stalled else None,
        'out_of_memory': 'OutOfMemoryError' in log or 'CUDA out of memory' in log,
        'wall_s': round(time.monotonic() - start, 1),
        'nvidia_smi_peak_used_mib': peaks.get(0),
        'nvidia_smi_total_mib': total['mib'],
        'notable_lines': [line for line in log.splitlines() if NOTABLE.search(line)][:600],
        'log': verified + log,
    }


def _run(cmd: list[str], stall_s: float | None = None, wall_s: float | None = None) -> tuple[int, str, bool]:
    """Run in /workspace, streaming the output to the Modal log; returns (code, output, killed by the watchdog). The
    watchdog kills the process group after `stall_s` without a line, or after `wall_s` in all."""
    proc = subprocess.Popen(
        cmd, cwd='/workspace', stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy(),
        start_new_session=True,
    )
    assert proc.stdout is not None, 'Popen was asked for a stdout pipe'
    last = [time.monotonic()]
    stalled = threading.Event()

    started = time.monotonic()

    def watch() -> None:
        while proc.poll() is None:
            now = time.monotonic()
            silent = stall_s is not None and now - last[0] > stall_s
            late = wall_s is not None and now - started > wall_s
            if silent or late:
                why = f'no output for {stall_s:.0f} s' if silent else f'over the {wall_s:.0f} s wall limit'
                print(f'[watchdog] {why}: killing the process group', flush=True)
                stalled.set()
                os.killpg(proc.pid, signal.SIGKILL)
                return
            time.sleep(10)

    if stall_s is not None or wall_s is not None:
        threading.Thread(target=watch, daemon=True).start()
    lines = []
    for line in proc.stdout:
        last[0] = time.monotonic()
        print(line, end='')
        lines.append(line)
    return proc.wait(), ''.join(lines), stalled.is_set()


def _verify() -> str:
    code, out, _ = _run(['python', '-c', VERIFY])
    if code != 0:
        raise RuntimeError(f'the container does not import the mounted Halo:\n{out}')
    return out


def _sample_gpu_memory(peaks: dict[int, int], total: dict, stop: threading.Event) -> None:
    while not stop.is_set():
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True,
        ).stdout
        for line in out.strip().splitlines():
            index, used, gpu_total = (int(v) for v in line.split(','))
            peaks[index] = max(peaks.get(index, 0), used)
            total['mib'] = gpu_total
        stop.wait(0.5)


def _checkout_record() -> dict:
    git = ['git', '-C', str(REPO)]
    head = subprocess.run([*git, 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    diff = subprocess.run([*git, 'diff', 'HEAD', '--', *MOUNTED], capture_output=True, text=True, check=True).stdout
    untracked = subprocess.run(
        [*git, 'ls-files', '--others', '--exclude-standard', '--', *MOUNTED], capture_output=True, text=True, check=True
    ).stdout
    return {
        'git_sha': head,
        'git_dirty': bool(diff or untracked),
        'mounted_diff_sha256': hashlib.sha256((diff + untracked).encode()).hexdigest(),
    }


def _save(result: dict, checkout: dict) -> None:
    out = EXP / 'out' / 'modal'
    out.mkdir(parents=True, exist_ok=True)
    name = result['name']
    (out / f'{name}.log').write_text(result.pop('log', ''))
    record = {**result, **checkout}
    (out / f'{name}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({k: v for k, v in record.items() if k not in ('notable_lines', 'rows')}))


@app.local_entrypoint()
def main(only: str = '', max_runs: int = 0, checkpoints: str = '') -> None:
    """``checkpoints``: for export, comma-separated <run>/checkpoint-<N> (default: the probes)."""
    chosen = plan(only, max_runs)
    checkout = _checkout_record()
    print(f'checkout: {checkout}')
    calls = []
    for name in chosen:
        if name == 'export':
            calls.append((name, export.spawn(checkpoints)))
        elif name in ('check', 'prep'):
            calls.append((name, {'check': check, 'prep': prep}[name].spawn()))
        elif name == 'prep_grouped':
            sha = json.loads((EXP / 'out' / 'train_grouped.json').read_text())['sha256']
            calls.append((name, prep.spawn('grouped', sha)))
        elif name.startswith('probe_'):
            calls.append((name, probe.spawn(name)))
        else:
            calls.append((name, train.spawn(name)))
    for name, call in calls:
        try:
            result = call.get()
        except Exception as exc:  # one run's Modal failure is recorded, the others still report
            result = {'name': name, 'modal_error': repr(exc)}
        _save(result, checkout)


def _cap(name: str) -> float:
    kind, minutes = RUNS[name]
    if kind == 'cpu':
        return minutes * 60 * (CPU_CORES * USD_PER_CORE_SECOND + CPU_GIB * USD_PER_GIB_SECOND)
    cores, gib = (TRAIN_CORES, TRAIN_GIB) if name.startswith('main_') else (HOST_CORES_PER_GPU, HOST_GIB_PER_GPU)
    per_second = USD_PER_H200_SECOND + cores * USD_PER_CORE_SECOND + gib * USD_PER_GIB_SECOND
    return minutes * 60 * per_second


def plan(only: str, max_runs: int) -> list[str]:
    """The runs `only` names, after every check that needs no Modal call; prints each and the cost cap."""
    unlisted = sorted({p.name for p in REPO.iterdir()} - set(MOUNTED) - set(UNMOUNTED))
    if unlisted:
        raise SystemExit(f'top-level entries in neither MOUNTED nor UNMOUNTED: {unlisted}')
    chosen = [n for n in only.split(',') if n]
    if not chosen:
        raise SystemExit(f'name the runs with --only; choose from {list(RUNS)}')
    unknown = [n for n in chosen if n not in RUNS]
    if unknown:
        raise SystemExit(f'unknown runs {unknown}; choose from {list(RUNS)}')
    if len(chosen) > max_runs:
        raise SystemExit(f'{len(chosen)} runs exceed --max-runs {max_runs}')
    missing = [f'out/{n}' for n in DATA_FILES if not (EXP / 'out' / n).exists()]
    missing += [f'configs/{n}.yaml' for n in chosen if RUNS[n][0] == 'gpu' and not (EXP / f'configs/{n}.yaml').exists()]
    if missing:
        raise SystemExit(f'missing {missing}; run split.py / make_configs.py')
    print(f'{len(chosen)} runs in parallel:')
    for name in chosen:
        kind, minutes = RUNS[name]
        hardware = f'{CPU_CORES} cores, {CPU_GIB} GiB' if kind == 'cpu' else '1x H200'
        print(f'  {name}: {hardware}, timeout {minutes} min, cap ${_cap(name):.2f}')
    print(f'  total cap (every run to its timeout, host at the non-preemptible rate): '
          f'${sum(_cap(n) for n in chosen):.2f}')
    return chosen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Dry run: print the plan and cost cap; calls no Modal API.')
    parser.add_argument('--only', required=True)
    parser.add_argument('--max-runs', type=int, required=True)
    args = parser.parse_args()
    plan(args.only, args.max_runs)
