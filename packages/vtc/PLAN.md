# Project plan: Muse Glimmer 30B reading agentic coding context as images

This file is the working brief for this fork. Any agent working here: read `AGENTS.md` and `CLAUDE.md` first, then this file. Keep the "Decision log" at the bottom up to date.

## 1. What we want to achieve

Long agentic coding trajectories are mostly tool output: file views, grep results, test logs. Visual-text compression (Glyph, DeepSeek-OCR, AgentOCR, TraceLite, CAPS) renders text into images that a VLM reads with fewer tokens than the text would take.

The goal: take **Muse Glimmer 30B** (`meta-models/Muse-Glimmer-30B`), render more and more of its agentic coding context as images, and measure:

1. how much context we can compress (the compaction ratio), and
2. how much task success we lose at each rendering level.

If rendering works at some level, we **post-train Glimmer with Halo** so it keeps its text-mode performance at the highest useful compression level.

**The first open question is whether rendering works for Glimmer at all.** Everything after Phase 3 depends on the answer.

### Hypotheses

- H1: Base Glimmer tolerates rendered *old observations* with a small loss, and degrades as recent observations, assistant turns and the issue text are rendered too.
- H2: Most of the loss is a policy gap, not OCR (see CAPS, arXiv 2608.08960). SFT on the model's own successful text-mode trajectories, with the context re-rendered, recovers most of it.
- H3: Code needs a packed layout (line-break glyph plus explicit indentation) to compress above about 1×. Naive line-per-line rendering wastes most of the canvas.

## 2. Competition constraints that shape the work now

White Circle Halo Competition, track `ft-meta`.
- **Training must use Halo.** Glimmer support is only on the `competition` branch, not in the 1.3.0 image's own Halo. Launch from our checkout (`whitehalo launch` from its root, or mount it at `/workspace`). The Modal and HF Jobs pages in `human-docs/` run Halo from the image by default.
- **Training data must not overlap the eval.** The judges check for exact and near duplicates, test on fresh items, and run a general regression check.
- **Partner tracks:** platforms we actually use (Modal, Baseten, Nebius, White Circle, ...) can be claimed later. Keep a note of what ran where.

Submission details are out of scope until rendering is shown to work. See `competition/` and the README when we get there.

## 3. Resources

| What | Where |
|---|---|
| Data generation and baselines (text mode) | Meta Model API ($100, if it serves Glimmer) and Baseten ($100; Glimmer is in its model library as a dedicated deploy). If those run out: Nebius ($100 available) or more Baseten credit. |
| Rendering sweeps and probes | Self-hosted vLLM on Modal. We need exact control of image size and prompt logprobs, and provider APIs may resize images. |
| Task sandboxes (rollouts, grading) | Modal Sandboxes (Halo has a `modal` sandbox backend). Baseten Sandboxes as a second option. |
| Training (Halo) | **Modal and HF Jobs ($200 + $150), on H200.** |
| White Circle ($500) | A control and monitoring API, not compute. Optional. |

**GPU: H200** for training and self-hosted serving. The Halo LoRA SFT recipe peaked at 89.8 GiB on one B300, so H100 is out.

## 4. Model facts that matter here

- Dense, about 29.6B parameters, including a 1.8B ViT-G/14 perception encoder. Text and image input, interleaved. The encoder was frozen during Meta's training.
- Context 131k. Reasoning is set in the system prompt (`Reasoning strength: low|medium|high|xhigh`); use high for agentic work. Recommended sampling: temperature 1.0, top_p 0.95, top_k 64.
- Reported SWE-bench Verified: 74.6 (low), 75.2 (mid), **76.0 (high)**, 75.3 (xhigh), averaged over 4 runs. The scaffold is described only as "a bash tool and a file operation tool for viewing, creating and editing files". We won't reproduce 76.0 exactly. Our own text-mode run with our fixed harness is the baseline.

### Vision token counts (measured, default settings, without start/end markers)

| Input (W×H) | Muse tokens |
|---|---|
| 224×224 | 64 |
| 448×448 | 256 |
| 512×512 | 361 |
| 896×896 | 1024 |
| 1024×1024 | 1369 |
| 1280×720 | 1196 |
| 1920×1080 | 2691 |
| 1240×1754 (A4 at 150 dpi) | 2728 |
| 2048×2048 | 4096 |
| 3840×2160 | 4080 |

Implications:
- Muse spends one token per roughly 28×28 px cell. Our compression has to come from dense layout and the smallest legible font, not from the processor.
- **Every image costs at least 64 tokens** (plus its start/end markers). Text shorter than that is never worth rendering on its own. Small chunks pay off only when several are packed onto one shared page.
- **The 4096-token cap means silent downscaling:** 2048×2048 already sits at the cap, and 3840×2160 gets downscaled. Downscaling shrinks the font. Keep each rendered page under the cap, and use more pages rather than bigger ones.
- Counts don't follow a simple ceil(W/28)·ceil(H/28) everywhere (A4 gives 2728, not 2835). **Always count tokens with the actual Glimmer processor.** Never use a formula. Canvas sizes should be chosen from processor measurements.

### Halo notes (`agent-docs/models/muse-glimmer.md`)

- Chat template `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` with `force_chat_template: true`.
- Completion marker `assistant_message_template: "<|start|>assistant"`.
- LoRA targets the language model by regex. Image rows are validated on the LoRA recipe. A CP2 LoRA variant exists.
- vLLM serving needs `--tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --chat-template <recipe template>`.
- bf16 gradients on single rows are noisy (see "Known limits" there).

## 5. Background reading

Only papers whose methods we reuse. Read the named part when you reach the phase that needs it.

| Paper | Use it for | Phase |
|---|---|---|
| Glyph (arXiv 2510.17800) | How they search rendering parameters (font, size, layout, DPI) | 1 |
| TraceLite (arXiv 2610.28612) | Which SWE-agent observations to render, and the recency window | 3 |
| Rendered code on SWE-bench (arXiv 2608.09268) | Their controlled agent settings and how they measure cost; our closest prior result | 2–3 |
| AgentOCR (arXiv 2601.04786) | Segment optical caching (hash-keyed render reuse) | 1, 3 |
| CAPS (arXiv 2608.08960) | The offline self-distillation recipe (our SFT) and the online variant (Phase 7) | 5–7 |

## 6. Repository layout

Our code is a separate Python project at `packages/vtc/`, with its **own `pyproject.toml` and `uv.lock`**. This follows the precedent of `packages/whitehalo/`. **Do not edit Halo's root `pyproject.toml` or `uv.lock`.** Changes to `halo/` itself stay small and modular (follow `CLAUDE.md`).

Why it's separate:
- Halo runs only inside its Docker image, and the host can't import it. Most of `vtc` (provider clients, Modal and HF Jobs submitters, sandboxes, the agent harness) runs on the host or in Modal functions, not in the image.
- The judges' rerun installs nothing. A change to Halo's `pyproject.toml` or `uv.lock` is not installed there anyway.
- The organizers keep pushing to the `competition` branch. Our own lockfile avoids `uv.lock` merge conflicts when we merge its tip.

Constraint: any `vtc` code that has to run **inside the Halo image** may use only what the image already ships. That covers the rendering path, if SFT data is built or eval is run there. So `vtc.render` stays dependency-light (Pillow plus pinned fonts; check that the image has Pillow), and the project requires Python >=3.12 like Halo. Training itself needs nothing from `vtc`: SFT rows are built beforehand as images plus text.

```
packages/vtc/
  pyproject.toml   # own deps; requires-python >=3.12
  uv.lock
  src/vtc/
    render/          # pure, deterministic text -> page images
      layouts/       #   packed_code, prose, logs (one module each)
      fonts/         #   pinned font files (license noted)
      pages.py       #   page sizing under the token cap, multi-page split
      tokens.py      #   token accounting via the Glimmer processor (cached)
      cache.py       #   content-hash segment cache
    context/         # policy: which parts of a trajectory get rendered
      levels.py      #   L0 (text) ... L5 (everything renderable)
      apply.py       #   messages -> messages with image parts, per level
    providers/       # inference adapters behind ONE interface
      base.py        #   chat(messages, tools, sampling) -> (message, usage, logprobs?)
      openai_compat.py
      meta.py, baseten.py, nebius.py, vllm.py   # mostly config + quirks
    sandboxes/       # task execution: modal.py, baseten.py, local.py
    harness/         # agent loop: tools (bash, file view/create/str_replace), stop rules
    tasks/           # swebench_verified (fixed subset), r2e_gym, swe_rebench (optional)
    traces/          # canonical trajectory schema (text only), filtering, dedup
    sft/             # trace + render config -> Halo SFT rows (image parts)
    jobs/            # compute submitters: modal.py, hf_jobs.py (training and serving)
    cli.py           # vtc probe | run | grade | build-sft | train | report
  configs/
    render/          # versioned render configs; never edit one that has results
    providers/       # base URL, model id, auth env var, limits, image support
    runs/            # experiment configs (provider + tasks + level + render config + seeds)
  tests/
  results/           # per-run summaries; README.md holds the results table
  experiments/       # gitignored scratch: probes, one-off scripts, notebooks
```

`experiments/` is where we try things, for example rendering layouts before we know which one works. Once an experiment's approach is chosen, its code moves into `src/vtc/`, and its conclusion goes into the decision log with the numbers. Nothing under `experiments/` is pushed. So any number we will report must be reproduced from `src/vtc/` code, not from a script in `experiments/`.

Design rules:
- **One CLI with provider adapters, not a CLI per provider.** Meta, Baseten, Nebius, OpenRouter and vLLM-on-Modal are all OpenAI-compatible chat. They differ in base URL, auth, model id, image limits and resizing, reasoning parameter, logprobs, rate limits and batch APIs. Those differences live in `configs/providers/*.yaml` plus a thin adapter. Per-backend *submitters* do make sense for **compute jobs** (`jobs/modal.py`, `jobs/hf_jobs.py`), because those really differ.
- **Trajectories are stored as text, and rendering happens at load time.** Any trace can then be re-rendered at any level and with any render config, without generating it again. The same rendering code serves the agent loop, SFT data building and eval.
- **Rendering is deterministic.** Same input + config gives the same bytes. Pin fonts. Check that the render dependencies (Pillow, fonts) exist in the Halo image.
- **Token counts come from the Glimmer processor,** never a formula.
- **Runs are resumable and idempotent:** one JSON per task, skip finished tasks. Each record holds the git SHA, provider, model or adapter, render config ID, level, seed, resolved, prompt tokens (text / visual / cached), completion tokens, turns and wall-clock.

## 7. Plan

### Phase 1: rendering and the readback probe (does Glimmer read our renders at all?)

Rendering spec v0 (iterate from here):
- Monospace font. Measure the smallest legible size instead of guessing.
- **Packed code layout:**
  - Mark line breaks with a glyph that never appears in source (e.g. `⏎`).
  - Encode indentation explicitly (e.g. `⏎<line_no>│<indent_count>│`).
  - Lay text out in narrow multiple columns to fill the page.
- Prose and logs: reflow densely.
- Pages stay under the 4096-token cap, sized from processor measurements.
- **Per-chunk rule:** render a chunk only if its visual tokens (measured with the processor, at least 64 per image plus markers) < its text tokens × margin. Small chunks stay as text unless they are packed together with others onto one page. Measure the break-even size in the probe.
- **Append-only segments,** rendered once and cached by content hash, so prefix caching keeps working.
- Never render the region the model is about to edit. `str_replace` needs byte-exact strings.

Probe (cheap, run before any agent eval):
- [ ] Render real files and test logs from SWE-bench repos with each layout and font size. Ask Glimmer (self-hosted vLLM on Modal) to reproduce lines X–Y verbatim. Measure exact-match and character accuracy, plus text tokens per visual token.
- [ ] Ask questions that need understanding rather than copying (e.g. "which function calls X", "which test failed and why"), to test reasoning over rendered text, not just OCR.
- [ ] Pick 2–3 configurations on the accuracy vs. compression frontier. **Go/no-go:** if no configuration gets usable readback above about 1.5× compression, stop and rethink before spending on agent evals.

### Phase 2: text-mode baseline

- [ ] Fix the harness: bash tool plus file view/create/str_replace tool, Glimmer native tool calls, reasoning strength high, temperature 1.0 / top_p 0.95 / top_k 64, fixed max turns and context budget. Never change it after this point.
- [ ] Fix a **subset of 100–150 SWE-bench Verified instances** and commit their IDs. At p≈0.75 the standard error is about 4.3pp for 100 tasks.
- [ ] Run text mode, at least 2 seeds. Grade with the SWE-bench harness (it supports Modal).

### Phase 3: the rendering ladder (ablation)

Same subset, same harness, the Phase 1 configurations:

1. L1: observations older than the last k turns (try k = 2 or 3)
2. L2: all observations except the latest
3. L3: L2 plus past assistant turns (reasoning and tool calls)
4. L4: L3 plus the system prompt and tool schemas
5. L5: L4 plus the issue text (everything renderable)

Report for each level:
- **Compaction ratio** = text-mode context tokens / rendered-mode context tokens, at matched states.
- Resolved rate.
- Prompt tokens per task.
- Completion tokens per task (watch for longer thinking).

Also check whether the chat template renders image parts inside tool-role messages. If it doesn't, decide how rendered observations enter the conversation and log the decision.

Pick the **target level** for training: the highest level with a meaningful but recoverable drop.

### Phase 4: training data

**Default: R2E-Gym-Subset** (4,578 problems, 10 repos, built by removing every repo that overlaps the SWE-bench test set).
- [ ] Get the task list and per-task Docker images and run them as Modal Sandboxes. Hold out a validation split by repo.

**Optional, if time allows: SWE-rebench v2.1-rl** (Harbor `ibragim-badertdinov/swe-rebench-v2.1-rl`, 21,272 tasks, pre-built images). Verify before using:
- [ ] Python only.
- [ ] Drop every repo in SWE-bench Verified (12 repos) and in whatever eval we end up using.
- [ ] Near-duplicate check of issue texts and patches against those evals.
- [ ] License per task.
- [ ] A smoke run of about 10 tasks: images build, run and grade.

**Not using:** UltraTerminal. Its 871 baseline coding tasks are marked `quarantine_only` / `training_admissible=false`, and the rest is off-domain.

### Phase 5: trace generation (text mode, self-generated)

- [ ] Run base Glimmer in **text mode** with **our exact harness** on R2E-Gym-Subset (Meta API / Baseten, falling back to Nebius). Several samples per task.
- [ ] Keep only resolved trajectories. Record the model, endpoint, settings and seed.
- [ ] Build SFT rows by re-rendering each kept trajectory at the target level (plus a mix of nearby levels). The student sees rendered context; the targets are the model's own text-mode turns. This is the CAPS offline stage.
- [ ] Add text-only rows against regressions.

### Phase 6: Halo LoRA SFT

- [ ] Start from `examples/sft/muse_glimmer/muse-glimmer-30b-ultrachat-lora.yaml`. Switch to our image dataset. Keep the pinned revision, template and LoRA regex. Use the CP2 variant if rows are too long.
- [ ] Run on H200 via Modal or HF Jobs, launching from our checkout.
- [ ] Smoke run first (about 20 steps), then the full run. Check the adapter loads in transformers+PEFT and serves on vLLM (`--enable-lora`).

### Phase 7 (optional): CAPS-style self-distillation in Halo

Halo's `DistributedSelfDistillationTrainer` computes `L_sft + beta·L_OPD`, but its teacher is the same model with a *hint appended*. We need the teacher to see the **text** conversation while the student sees the **rendered** one, on the same response tokens.
- [ ] Implement this as a small, modular change (a teacher-side conversation column). CP and PP are rejected for this trainer.
- [ ] Compare it with plain SFT at equal steps.

Online RL is out of scope.

### Phase 8: evaluation

- [ ] Base text, base rendered at the target level, ours rendered at the target level, and ours text (to check for regressions). Same subset and harness, at least 2 seeds.
- [ ] A general regression check.
- [ ] Dedup check: training data vs. eval items.

## 8. Risks and open questions

- Glimmer may not read packed renders well enough at any useful compression (the Phase 1 go/no-go).
- Whether the Meta Model API serves Glimmer with image input.
- Whether the chat template supports images in tool-role messages.
- Silent downscaling past 4096 tokens per image.
- Rendered context may increase thinking length. Track completion tokens.
- Small eval subsets are noisy. Don't claim differences smaller than about 2 SE.
- bf16 gradient noise on Glimmer (Halo Known limits).

## 9. Decision log

| Date | Decision | Why |
|---|---|---|
| 2026-12-05 | Research eval: SWE-bench Verified, fixed subset | Used by the rendered-code and TraceLite papers. Glimmer reports 76.0. |
| 2026-12-05 | Default training data: R2E-Gym-Subset. SWE-rebench v2.1-rl only after verification. | R2E-Gym is decontaminated against SWE-bench by repo. SWE-rebench's Harbor page states no decontamination or license. |
| 2026-12-05 | No online RL. SFT (CAPS offline stage), optional self-distillation. | Budget and time. |
| 2026-12-05 | GPU: H200. Training on Modal and HF Jobs. | The LoRA recipe peaks near 90 GiB. |
| 2026-12-05 | One CLI with provider adapters; per-backend submitters only for compute jobs. | Inference providers are all OpenAI-compatible. Compute backends really differ. |
| 2026-12-05 | Trajectories stored as text, rendered at load time. | Re-render any trace at any level or config without generating it again. |
| 2026-12-05 | Our code in `packages/vtc/` with its own pyproject and uv.lock; Halo's root pyproject untouched. | Different runtime (host vs. Halo image), reruns install nothing, no lockfile conflicts with organizer pushes. |
| 2026-12-05 | Gitignored `experiments/` for exploration; chosen approaches move into `src/vtc/`. | Keeps the package clean; reported numbers come only from committed code. |