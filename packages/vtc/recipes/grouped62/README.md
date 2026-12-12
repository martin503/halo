# grouped 62: the code that built and trained the released adapter

This directory has the scripts that built the training data of grouped 62 (the `vtc` adapter for `thinkingmachines/Inkling-2-Mini`), trained it with Halo on one H200 on Modal, and exported it for vLLM.
- **Origin:** copied on 2026-12-12 from `experiments/261210_sft_mini200/`, where they ran. That experiment's README is the full record: probes, parity checks, the earlier runs and the reasons for each setting.
- **Lint:** the files are kept as they ran, so ruff/ty skip this directory (`pyproject.toml`). `launch.py` and `export_vllm.py` import `halo` and run only inside the Halo image.

## Pipeline as run

Run everything from `packages/vtc/`.

**1. Teacher trajectories.** Inkling-2-Mini on Tinker, mini-swe-agent, old turns as page text with W = 8, on SWE-rebench V2.1 training tasks. Run each config with `vtc run`, then `vtc grade` and `vtc check`, all with `--seed 1`:

| config (`configs/runs/`) | tier |
|---|---|
| `pilot50-mini-pagetext-w8-free.yaml` | easy |
| `pilot50-mini-pagetext-w8-paid200k.yaml` | medium |
| `batch200-mini-pagetext-w8-free.yaml` | easy |
| `batch200-mini-pagetext-w8-paid150k.yaml` | medium |

- Each paid config reruns only the tasks its free run overflowed.
- The resulting records, trajectories and grades are in the dataset repo under `teacher_runs/`; put them in `runs/` to skip this step.

**2. SFT rows.**
- Run `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1 uv run python recipes/grouped62/build_rows.py mini200`.
- It writes `out/mini200.jsonl`: 1,051 rows from the 200 resolved trajectories, sha256 `dfc7c312…5fe65`.
- Each W = 8 block becomes one row: the image context of the block's last call (old turns as stitch pages, render config `stitch-dejavu-12px-ls125-w60-c40-v0`) plus that call's assistant turn. Turns carried from the previous row have `weight: 0`.

**3. Split.**
- Run `uv run python recipes/grouped62/split.py`.
- It holds out 8 whole trajectories (seed 20261210): `out/train.jsonl` (991 rows) and `out/heldout.jsonl` (60 rows, sha256 `69ba53cf…`).

**4. Order.**
- Run `uv run python recipes/grouped62/group_rows.py`.
- It shuffles the trajectories (seed 20261210), keeps each trajectory's rows contiguous, and packs whole trajectories greedily into 16-row windows: 62 windows, one per optimizer step.
- Outputs: `out/train_grouped_index.jsonl` and `out/train_grouped.json`. The ordered file's sha256 is `c847b708…0ffd`.

**5. Train** (Modal, 1× H200, Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with this checkout mounted over `/workspace`):

```bash
uv run python recipes/grouped62/make_configs.py          # writes configs/*.yaml; main_grouped.yaml is the one used
uv run modal volume put vtc-halo recipes/grouped62/out/{train,heldout}.jsonl data/261210_sft_mini200/
uv run modal run recipes/grouped62/modal_app.py --only prep_grouped --max-runs 1      # ordered dataset, sha checked
uv run modal run --detach recipes/grouped62/modal_app.py --only main_grouped --max-runs 1
```

- The run takes about 2.5 h and saves at steps 31 and 62.
- `launch.py` runs Halo's `scripts/training/sft.py` with `VTC_SEQUENTIAL_SAMPLER=1`, so that step k trains window k. Gradient accumulation (16) must equal the window size.
- `configs/main_grouped.yaml`:
  - LoRA r 16, alpha 32, on q, k, v, relative position bias, o and o gate, plus the experts' `gate_up_proj` and `down_proj` (Halo's native grouped expert LoRA);
  - 10 warm-up steps, then constant 3e-4;
  - 1 epoch, `max_length` 52,000, fused linear cross-entropy;
  - seed 20261210.
- The Halo commit mounted must contain the fused loss (`7b08742d`) and per-message weights (`f5831cec`); `modal_app.py` checks both at start.

**6. Export for vLLM.**
- Run `uv run modal run recipes/grouped62/modal_app.py --only export --max-runs 1 --checkpoints grouped/checkpoint-62=main_grouped-62`.
- It writes `engine/main_grouped-62` on the volume, which is what `vtc eval` serves (`configs/servers/b300-grouped62.yaml`).

## Starting from the published data instead

The dataset repo's `train_grouped.jsonl` is step 4's ordered file (sha256 `c847b708…0ffd`), and `heldout.jsonl` is step 3's. `reorder_rows.py` builds the trainer's dataset from them like this:

```python
from datasets import load_dataset
load_dataset('json', data_files={'train': 'train_grouped.jsonl', 'test': 'heldout.jsonl'}).save_to_disk('split_grouped')
```

Point `dataset:` in `configs/main_grouped.yaml` at that directory, then run step 5's training command.

## What a rerun needs

- A Modal account with:
  - a volume named `vtc-halo`, holding the HF cache under `hf/` (the model at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) and the data under `data/261210_sft_mini200/`;
  - a secret `wandb` (the config logs to W&B; set `report_to: none` to skip it).
- `TINKER_API_KEY`, for step 1 only.

## Changes from the files as they ran

1. Usage lines in docstrings now say `recipes/grouped62/` instead of `experiments/261210_sft_mini200/`.
2. `modal_app.py` skips the probe and check data files when they're absent. The image used to require them all, but `prep_grouped` and `main_grouped` need only the two index files.
3. **Timing:** these are the Dec 11 versions of `make_configs.py` and `modal_app.py`, which were edited after grouped 62 trained (Dec 10) to add later runs such as `probe_long`.
   - `configs/main_grouped.yaml` as written now matches the config recorded as run in the experiment README: same keys and values, plus a header comment, with the target list in block form.
