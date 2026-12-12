# vtc: visual-text compression for coding agents

A coding agent re-sends its whole history on every turn. `vtc` keeps the latest turns as text and renders older turns as page images, which [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) reads with its vision tower. With W = 8, every 7 old turns become stitched pages of their text, with indentation drawn as `[N:K]` line markers.

The package holds the renderer, the agent harness (mini-swe-agent, a bash tool, SWE-bench-style tasks on Daytona sandboxes), the data pipeline, and the eval. Our entry in the White Circle Halo Competition (track `ft-inkling`) is a LoRA adapter for Inkling-2-Mini, post-trained with [Halo](https://github.com/whitecircle/halo) to work in this setting.

- **Model:** [m6rtine/vtc](https://huggingface.co/m6rtine/vtc), with the adapter exported for vLLM in `vllm/` and the Halo checkpoint's adapter in `halo/`.
- **Training data:** [datasets/m6rtine/vtc](https://huggingface.co/datasets/m6rtine/vtc): 991 SFT rows in training order, held-out rows, and the teacher runs they were built from.
- **Training recipe:** [`recipes/grouped62/`](recipes/grouped62/README.md).
- **Writeup:** [huggingface.co/spaces/m6rtine/vtc](https://huggingface.co/spaces/m6rtine/vtc).
- **Plan and decision log:** [`PLAN.md`](PLAN.md). Each experiment's findings are in `experiments/<date>_<name>/README.md`.

## Result

Setup: 50 fresh SWE-bench Verified tasks (40 easy, 10 medium; no repository shared with the training data), vLLM on one B300, 3 eval seeds per model.

| | base Inkling-2-Mini, plain text | ours, images W = 8 |
|---|---|---|
| mean peak prompt tokens per task | 43,743.65 | **24,482.45** |
| tasks resolved of 50 (mean) | 40.67 | 39.0 |
| model calls (mean over seeds) | 2,039.33 | 3,292.67 |
| completion tokens (mean over seeds) | 1,004,221.67 | 1,538,167.67 |

Per-seed numbers and conditions are in [`competition/submission.yaml`](../../competition/submission.yaml).

## Setup

Run everything from `packages/vtc/`:

```bash
cd packages/vtc
uv sync                      # Python 3.12, dependencies from uv.lock
uv run vtc --help
```

Keys come from the environment only (see `.env.example`). Which ones you need depends on what you run:

| for | needs |
|---|---|
| any agent run or grading (sandboxes) | `DAYTONA_API_KEY` (a Daytona org with room for 30 sandboxes × 10 GiB) |
| generating on Tinker (the teacher runs) | `TINKER_API_KEY` |
| `vtc eval` (self-hosted vLLM on Modal) | a Modal login (`uv run modal setup`), B300 access, a Modal secret `vllm-eval` holding `VLLM_API_KEY`, and the same `VLLM_API_KEY` in your shell |
| Inkling-2-Small runs on Nebius | `NEBIUS_TF_API_KEY` |

Every command that spends money has `--dry-run`, which prints the plan and a cost cap, and an explicit `--max-tasks` cap.

## Score a model: `vtc eval`

`vtc eval` scores one model on one seed in a single command, within 2 hours:
1. It serves the model on one Modal B300 behind a tunnel, in an ephemeral app that stops when the command ends.
2. It runs the tasks on 30 Daytona sandboxes.
3. It grades them with the SWE-bench harness and writes `runs/<run>/eval_summary.json`.

```bash
# ours: Inkling-2-Mini + the adapter, old turns as page images
uv run vtc eval configs/runs/final50-mini-images-w8-vllm-grouped62.yaml \
    --server configs/servers/b300-grouped62-hub.yaml --seed 1 --max-tasks 50

# the baseline: base Inkling-2-Mini in plain text mode
uv run vtc eval configs/runs/final50-mini-l0-vllm-base.yaml \
    --server configs/servers/b300-base-hub.yaml --seed 1 --max-tasks 50
```

- **Seeds:** use 1, 2 and 3.
- **Time:** ours took 48–55 min per seed and the base model 18–20 min, both including 4–9 min of server start.
- **Weights:** the `*-hub` server configs download the base model and the adapter (pinned to a commit of `m6rtine/vtc`) from the Hugging Face Hub into a Modal volume `vtc-eval-hub`, created on first use, so they work in any Modal account. The configs without `-hub` read our own Modal volume.
- **Options:**
  - `--dry-run` checks the configs and prints the plan.
  - `--budget-minutes` (default 120) is the whole command's limit.
  - `--grade-reserve-minutes` (default 10) is the part of that kept for grading.

Every run config is a YAML file in `configs/runs/` (model, provider, level, render config, task list, limits, sandbox). Its task list is in `configs/tasks/`. The eval's tasks are `configs/tasks/swebench-verified-final50.yaml`.

## The parts, one at a time

All of them are resumable: each task writes one JSON record under `runs/<config id>-s<seed>/`, and a rerun skips finished tasks.

```bash
uv run vtc run   configs/runs/<id>.yaml --seed 1 --max-tasks 50 [--dry-run]   # run the agent
uv run vtc grade configs/runs/<id>.yaml --seed 1 --max-tasks 50              # SWE-bench harness on Daytona
uv run vtc check configs/runs/<id>.yaml --seed 1 [--rebuild]                 # integrity checks, free
uv run vtc judge configs/runs/<id>.yaml --seed 1 --judge configs/judges/<id>.yaml --max-tasks 20   # LLM judge of resolved tasks
```

- **`run`:** writes per-task records (calls, tokens, peak prompt, patch, exit status) and text trajectories. Trajectories are always stored as text; pages are rendered at load time.
- **`check`:** flags integrity problems: verifier access, reachable newer commits, test edits, fix-hunting. With `--rebuild`, it also rebuilds every call's prompt and compares its token count with the record.
- **`grade`:** writes `grades/<instance>.json`. A task that errored or never finished counts as unresolved.

## Reproduce the training

[`recipes/grouped62/README.md`](recipes/grouped62/README.md) has every step and command, from the teacher runs on Tinker to the export for vLLM:
1. Teacher trajectories: Inkling-2-Mini on page text, through `vtc run`.
2. SFT rows with old turns as page images (`build_rows.py`).
3. A held-out split (`split.py`).
4. Whole trajectories grouped per optimizer step (`group_rows.py`).
5. Halo LoRA SFT on one H200 on Modal (`modal_app.py`, `configs/main_grouped.yaml`).
6. The adapter exported for vLLM (`export_vllm.py`).

To start from the published rows instead, see that README's "Starting from the published data instead".

## Layout

| path | what |
|---|---|
| `src/vtc/render/` | the page renderer (pinned fonts, deterministic) and image token counts |
| `src/vtc/context/` | which turns are packed into pages and which stay text (`whole_turn`) |
| `src/vtc/agent/` | the harness: model adapters (Tinker, Nebius, vLLM), `run`, `grade`, `check`, `judge`, `eval` |
| `src/vtc/serving/` | the Modal vLLM server behind `vtc eval` |
| `src/vtc/providers/` | API clients (Tinker, Nebius, OpenAI-style chat) |
| `src/vtc/tasks/` | SWE-rebench V2.1 task selection (SWE-bench Verified instances load from the Hub in `agent/run.py`) |
| `configs/` | run, task, render, server and judge configs |
| `recipes/grouped62/` | the code that built and trained the released adapter |
| `experiments/` | one directory per experiment; only its README is tracked |
| `blog/` | the writeup's source (`build_blog.py`) |

## Development

```bash
uv run ruff format && uv run ruff check --fix && uv run ty check && uv run pytest
```

The default test run is offline and free. Tests that need the network or a GPU carry the `network` or `gpu` marker and are excluded.
