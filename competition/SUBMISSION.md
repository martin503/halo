# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none
- Team lead: @martin503
- Branch of the public fork that holds the final code: `work` (https://github.com/martin503/halo/tree/work)

## What changed and why

A coding agent re-sends its whole history every turn. We keep the latest turns as text and render older turns as page images (W = 8: every 7 old turns become stitched pages of their text, with indentation drawn as `[N:K]` line markers), which Inkling-2-Mini reads with its vision tower.
- **Training:** Inkling-2-Mini post-trained with Halo (LoRA r 16 on attention, the attention gate and the routed experts; 62 steps on one H200) on its own resolved SWE-rebench V2.1 trajectories. They were generated on text and replayed with old turns as the matching page images, with whole trajectories grouped per optimizer step.
- **Code** (`packages/vtc/`): the eval in `src/vtc/agent/final_eval.py`, the training and data pipeline in `recipes/grouped62/`.
- **Earlier Halo changes:** made on the way to Inkling-2-Mini image SFT (fused loss, memory, per-message weights). They are commits on this branch.

## Result

**Headline:** mean peak prompt tokens per task on 50 fresh SWE-bench Verified tasks: **43,743.65 for base Inkling-2-Mini in text mode, 24,482.45 for ours** (lower is better). These are means of 3 eval seeds each, served by vLLM on 1× B300; the training seed is 20261210.

**Conditions:**
- 40 easy and 10 medium tasks (`packages/vtc/configs/tasks/swebench-verified-final50.yaml`), with no repository shared with the training data.
- mini-swe-agent with a bash tool, temperature 1.0, effort high, a 95k context cap, a 250-call limit and 95 min per task.
- 30 Daytona sandboxes.
- Seed 1 of ours ran before the page-id upload fix. Its 2 tasks stopped by the 95 min cap count as unresolved, with the peak they reached.

| point | base (text) | ours (images W = 8) |
|---|---|---|
| mean peak prompt tokens, seeds 1 / 2 / 3 | 41,880.78 / 44,150.88 / 45,199.28 | 22,345.02 / 24,321.5 / 26,780.82 |
| tasks resolved of 50, mean of 3 seeds | 40.67 | 39.0 |
| tasks resolved of 50, seeds 1 / 2 / 3 | 44 / 40 / 38 | 40 / 37 / 40 |
| easy resolved of 40 / medium of 10, means | 35.33 / 5.33 | 34.67 / 4.33 |
| model calls, seeds 1 / 2 / 3 | 1,979 / 2,067 / 2,072 | 2,898 / 3,397 / 3,583 |
| completion tokens, seeds 1 / 2 / 3 | 936,212 / 1,044,835 / 1,031,618 | 1,302,391 / 1,535,293 / 1,776,819 |
| eval command wall minutes, seeds 1 / 2 / 3 | 18.1 / 20.1 / 19.3 | 102.2 (before the fix) / 48.5 / 55.0 |

## Writeup and post

- Writeup: https://huggingface.co/spaces/m6rtine/vtc
- Post on X: https://x.com/m6rcin53/status/2131762777916072107

## How to reproduce

```bash
cd packages/vtc && uv run vtc eval configs/runs/final50-mini-images-w8-vllm-grouped62.yaml --server configs/servers/b300-grouped62-hub.yaml --seed 1 --max-tasks 50
```

- **The base model:** runs the same command with `configs/runs/final50-mini-l0-vllm-base.yaml` and `configs/servers/b300-base-hub.yaml`.
- **Seeds:** 1, 2 and 3.
- **Hardware and time:** one Modal B300 for the server. Ours took 48.5–55.0 min per seed, the base 18.1–20.1 min, warm-up included.
- **Accounts:** a Modal account with B300 access and a Modal secret `vllm-eval` holding `VLLM_API_KEY`. The shell needs the same `VLLM_API_KEY` and a `DAYTONA_API_KEY`.
- **Training:** `cd packages/vtc && uv run modal run --detach recipes/grouped62/modal_app.py --only main_grouped --max-runs 1` (1× H200). See `packages/vtc/recipes/grouped62/README.md`.
- **Model and data:** the adapter is at https://huggingface.co/m6rtine/vtc and the full training set at https://huggingface.co/datasets/m6rtine/vtc.

## What it builds on

- [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent), the agent harness of every run.
- [SWE-rebench V2.1](https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1) (CC-BY-4.0), the training tasks.
- [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified), the eval tasks and grading harness.
- [Glyph](https://arxiv.org/abs/2510.17800): visual-text compression of long context.
- [TraceLite](https://arxiv.org/abs/2610.28612): recent agent turns as text, older ones as images.
- [CAPS](https://arxiv.org/abs/2608.08960): generate on text, train on rendered images.

## Limits

- **Accuracy:** not better: 39.0 vs 40.67 tasks resolved of 50 (base seeds range 38–44).
- **Cost:** 1.62× the model calls and 1.54× the completion tokens of base text mode.
- **Speed:** image requests are slower to serve. With the page-id fix our eval command takes 48.5–55.0 min against 18.1–20.1 for the base model.
- **Not tested:**
  - other benchmarks or languages (the eval is 50 Python tasks from one benchmark, chosen among instances base Mini finishes in the teacher setting);
  - a general-ability regression check;
  - other harnesses or page renderers.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @martin503, 2026-12-06
