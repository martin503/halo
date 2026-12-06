# Project plan: Inkling-2-Mini reading agentic coding context as images

This file is the working brief for this fork. Any agent working here: read `AGENTS.md` and `CLAUDE.md` first, then this file. Keep the "Decision log" at the bottom up to date.

## 1. What we want to achieve

Long agentic coding trajectories are mostly tool output: file views, grep results, test logs. Visual-text compression (Glyph, DeepSeek-OCR, AgentOCR, TraceLite, CAPS) renders text into images that a VLM reads with fewer tokens than the text would take.

The goal: take **Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini`), render more and more of its agentic coding context as images, and measure:

1. how much context we can compress (the compaction ratio), and
2. how much task success we lose at each rendering level.

If rendering works at some level, we **post-train Inkling-2-Mini with Halo** so it keeps its text-mode performance at the highest useful compression level.

We started with Muse Glimmer 30B. The Phase 1 probe showed it can't read renders at a useful compression, while Inkling-2-Mini reads plain code with explicit indentation at about 2.3×, so we switched on 2026-12-06 (decision log, `experiments/261205_readback_probe/README.md`). **The open question now is whether reading carries over to understanding and to agentic work** (Phase 1 stage C, then Phase 3).

### Hypotheses

- H1: The base model tolerates rendered *old observations* with a small loss, and degrades as recent observations, assistant turns and the issue text are rendered too.
- H2: Most of the loss is a policy gap, not OCR (see CAPS, arXiv 2608.08960). SFT on the model's own successful text-mode trajectories, with the context re-rendered, recovers most of it.
- ~~H3: Code needs a packed layout (line-break glyph plus explicit indentation) to compress above about 1×.~~ Rejected in Phase 1. On Inkling's 40 px patches, line-per-line code with explicit indentation reaches 2.3–2.9×. Flowing packed code is unreadable zero-shot on both models, whatever the marker.

## 2. Competition constraints that shape the work now

White Circle Halo Competition, track **`ft-inkling`** (Thinking Machines; was `ft-meta` until 2026-12-06). The manifest's `track` and `extra.model` (`thinkingmachines/Inkling-2-Mini`) must say so at submission. Participant guide (credits, rules, support): https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d. The binding rules are the Competition Terms linked from the branch README.
- **Training must use Halo.** Halo trains Inkling-2-Mini LoRA at EP1 on one H200 (`examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml`; `agent-docs/models/inkling2.md#inkling-2-mini`). Check that the image we launch has the `inkling2_loop` model (transformers ≥ 5.24.0), or launch from our checkout (`whitehalo launch` from its root, or mount it at `/workspace`).
- **Training data must not overlap the eval.** The judges check for exact and near duplicates, test on fresh items, and run a general regression check.
- **Partner tracks:** platforms we actually use (Modal, Baseten, Nebius, White Circle, ...) can be claimed later. Keep a note of what ran where.

Submission details are out of scope until rendering is shown to work. See `competition/` and the README when we get there.

## 3. Resources

| What | Where |
|---|---|
| Data generation and baselines (text mode) | Tinker sampling for Inkling-2-Mini: the free variant `thinkingmachines/Inkling-2-Mini:peft:65536:free`, plus about $10 on the paid one. To decide: whether Tinker's rate and context limits carry agent runs, or we self-host vLLM (`halo:vllm-0.1.dev25249`, the Inkling 2 build) on Modal. |
| Rendering sweeps and probes | Tinker, token-level prompts (`ModelInput` with `ImageChunk`s); each prompt's length is asserted equal to the local processor's count. (Glimmer probes ran on OpenRouter pinned to DeepInfra bf16.) |
| Task sandboxes (rollouts, grading) | Modal Sandboxes (Halo has a `modal` sandbox backend). Baseten Sandboxes as a second option. |
| Training (Halo) | **Modal and HF Jobs ($200 + $150), on H200.** |
| White Circle ($500) | A control and monitoring API, not compute. Optional. |

**GPU: H200** for training and self-hosted serving. The Halo LoRA SFT recipe peaked at 89.8 GiB on one B300, so H100 is out.

## 4. Model facts that matter here

### Inkling-2-Mini (current)

- MoE: hidden 2304, 24 layers, 128 routed experts (top-8). Layers 6–17 are looped three times per forward. The release ships NVFP4/MXFP8 experts; `from_pretrained` dequantizes them to bf16 (52.8 GB) (`agent-docs/models/inkling2.md`).
- **Images (measured, HF revision `fcd43a4`):** the processor does not resize. It pads to 40×40 px patches, one token per patch, and wraps each image in `<|content_image|>…<|end_message|>`. So a page sized in multiples of 40 reaches the model as drawn. At equal font size it costs about 2.6× fewer tokens than Glimmer's 28 px cells.
- **Chat:** the template has no generation prompt; the model writes its own `<|message_model|><|content_thinking|>…` header. Thinking effort is the template kwarg `reasoning_effort` (`low` → "Thinking effort level: 0.2"). Sampling: temperature 1.0 (`generation_config.json`).
- **Reasoning length:** at effort low it often spends 4k+ tokens reasoning on hard pages. Probes use an 8,192-token cap (16,384 for transcription); 4,096 truncated many replies.
- Reported SWE-bench Verified: unknown to us. Our text-mode run with our fixed harness is the baseline.
- **Always count tokens with Inkling's processor** (`experiments/261205_readback_probe/inkling.py` for now), never a formula.

### Muse Glimmer 30B (dropped 2026-12-06; kept for reference)

- Dense, about 29.6B parameters, including a 1.8B ViT-G/14 perception encoder. Text and image input, interleaved. The encoder was frozen during Meta's training.
- Context 131k. Reasoning is set in the system prompt (`Reasoning strength: low|medium|high|xhigh`); use high for agentic work. Recommended sampling: temperature 1.0, top_p 0.95, top_k 64.
- Reported SWE-bench Verified: 74.6 (low), 75.2 (mid), **76.0 (high)**, 75.3 (xhigh), averaged over 4 runs. The scaffold is described only as "a bash tool and a file operation tool for viewing, creating and editing files". We won't reproduce 76.0 exactly. Our own text-mode run with our fixed harness is the baseline.

#### Glimmer vision token counts (measured, default settings, without start/end markers)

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

Implications (corrected 2026-12-05 from measurements with the real processor, transformers 5.26.0, HF revision `1297fd7`; see `experiments/261205_readback_probe/README.md`):
- Muse spends one token per 28×28 px cell, plus 2 marker tokens per image (`<|image_start|>`, `<|image_end|>`). Our compression has to come from dense layout and the smallest legible font, not from the processor.
- **No minimum per image:** a 28×28 image costs 3 tokens, 224×224 costs 66. (The earlier "at least 64 tokens" was a misreading of the 224×224 row.) Small chunks are still not free: each image pays 2 marker tokens, and a partly filled 28 px row or column is paid in full.
- **Only canvases whose width and height are multiples of 28 reach the model unresized.** Any other size is resampled (LANCZOS) to the nearest aspect-preserving 28 px grid: 512×512 is upscaled to 532×532, A4 at 150 dpi becomes 1232×1736. Resampling blurs glyphs, so every rendered page is sized in multiples of 28.
- **The 4096-cell cap:** the largest unresized square is 1792×1792 (4096 cells, 4098 tokens). 2048×2048 is downscaled to 1792×1792 and 3840×2160 to 2380×1344. Downscaling shrinks the font. Keep each page at or under the cap, and use more pages rather than bigger ones.
- **Always count tokens with the actual Glimmer processor.** Never use a formula. Canvas sizes should be chosen from processor measurements.
- Images are allowed in tool-role messages: the chat template renders image parts inside `<tool_output>`.

#### Glimmer Halo notes (`agent-docs/models/muse-glimmer.md`)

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
      tokens.py      #   token accounting via the target model's processor (cached; Glimmer only so far)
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
  results/           # committed per-run summaries; README.md holds the results table
  runs/              # gitignored: raw per-task records and trajectories (to HF Hub)
  data/              # gitignored: built datasets, e.g. SFT rows (to HF Hub)
  experiments/       # gitignored except experiments/*/README.md (findings)
```

`experiments/YYMMDD_name/` is where we try things, for example rendering layouts before we know which one works. Only each experiment's `README.md` (the question, what was run, results and conclusion) is tracked. Once an experiment's approach is chosen, its code moves into `src/vtc/`, and its conclusion goes into the decision log with the numbers. So any number we will report must be reproduced from `src/vtc/` code, not from a script in `experiments/`.

Design rules:
- **One CLI with provider adapters, not a CLI per provider.** Meta, Baseten, Nebius, OpenRouter and vLLM-on-Modal are all OpenAI-compatible chat. They differ in base URL, auth, model id, image limits and resizing, reasoning parameter, logprobs, rate limits and batch APIs. Those differences live in `configs/providers/*.yaml` plus a thin adapter. Per-backend *submitters* do make sense for **compute jobs** (`jobs/modal.py`, `jobs/hf_jobs.py`), because those really differ.
- **Trajectories are stored as text, and rendering happens at load time.** Any trace can then be re-rendered at any level and with any render config, without generating it again. The same rendering code serves the agent loop, SFT data building and eval.
- **Rendering is deterministic.** Same input + config gives the same bytes. Pin fonts. Check that the render dependencies (Pillow, fonts) exist in the Halo image.
- **Token counts come from the target model's processor** (Inkling-2-Mini's), never a formula.
- **Runs are resumable and idempotent:** one JSON per task, skip finished tasks. Each record holds the git SHA, provider, model or adapter, render config ID, level, seed, resolved, prompt tokens (text / visual / cached), completion tokens, turns and wall-clock.

## 7. Plan

### Phase 1: rendering and the readback probe (does the model read our renders at all?)

Rendering spec v0 (iterate from here):
- Monospace font. Measure the smallest legible size instead of guessing.
- **Packed code layout:**
  - Mark line breaks with a glyph that never appears in source (e.g. `⏎`).
  - Encode indentation explicitly (e.g. `⏎<line_no>│<indent_count>│`).
  - Lay text out in narrow multiple columns to fill the page.
- Prose and logs: reflow densely.
- Pages stay under the 4096-token cap, sized from processor measurements.
- **Per-chunk rule:** render a chunk only if its visual tokens (measured with the processor, including the 2 markers per image) < its text tokens × margin. Small chunks stay as text unless they are packed together with others onto one page. Measure the break-even size in the probe.
- **Append-only segments,** rendered once and cached by content hash, so prefix caching keeps working.
- Never render the region the model is about to edit. `str_replace` needs byte-exact strings.

Probe (cheap, run before any agent eval):
- [x] Render code (our private repo) with each layout and font size, and ask the model to reproduce lines X–Y verbatim. Done in `experiments/261205_readback_probe/` (stages A, B, B2, B3) on Glimmer and Inkling-2-Mini. Test logs not yet covered.
- [x] Ask questions that need understanding rather than copying (stage C, Inkling, target config). 134 AST-graded questions on 40 whole files (1–4 pages): rendered 0.910 exact vs text 1.000. Without line-number questions it is 0.960. All 8 line-number misses are off by one; 2 structure errors put top-level functions inside the class above them. Rendered reading costs 5.6× the completion tokens (2.18× fewer prompt tokens). Not yet covered: test-log questions ("which test failed and why"), and questions hard enough to separate text from rendered more finely.
- [x] Pick configurations on the accuracy vs. compression frontier. **Go/no-go passed for Inkling-2-Mini:**
  - **Target:** plain + indent, DejaVu Sans Mono 12 px on 40 px cells (`N│K│text` per row, K = leading spaces). 2.54× (2.26× with the format spec paid per request); content 0.856, indentation 0.951, character accuracy 0.953 at an 8k cap.
  - **Stretch:** half-packed `[N:K]` at 12 px, width 40 (2.49×; content 0.680, indentation 0.916, character accuracy 0.892).
  - Glimmer failed the gate: nothing at ≥ 1.5× with content above 0.75.

### Phase 2: text-mode baseline

- [ ] Fix the harness: bash tool plus file view/create/str_replace tool, Inkling native tool calls, a fixed thinking effort (to choose), temperature 1.0, fixed max turns and context budget. Never change it after this point.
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

- [ ] Run base Inkling-2-Mini in **text mode** with **our exact harness** on R2E-Gym-Subset (Tinker, or self-hosted vLLM). Several samples per task.
- [ ] Keep only resolved trajectories. Record the model, endpoint, settings and seed.
- [ ] Build SFT rows by re-rendering each kept trajectory at the target level (plus a mix of nearby levels). The student sees rendered context; the targets are the model's own text-mode turns. This is the CAPS offline stage.
- [ ] Add text-only rows against regressions.

### Phase 6: Halo LoRA SFT

- [ ] Start from `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` (LoRA r16 on the text tower's attention, one H200). Switch to our image dataset. Rows up to about 9.8k tokens fit (91.5 GiB); 12.8k ran out of memory, and Inkling 2 takes no CP. Rendering shortens the rows, but long trajectories must be cut to fit.
- [ ] First check that Halo's VLM data path takes Inkling 2 image rows. The docs verify image SFT for Inkling v1 (`processing_inkling`), not for Inkling 2.
- [ ] Run on H200 via Modal or HF Jobs.
- [ ] Smoke run first (about 20 steps), then the full run. Check the adapter loads in transformers+PEFT and serves (Mini's adapters have no verified serving path yet: Halo refuses adapter sync for Mini; `export_engine_adapter.py` covers Inkling 2).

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

- Line numbers read from pages are off by one about a quarter of the time (stage C). An agent that addresses code by line number (view ranges) may need a wider margin or larger line spacing.
- Completion tokens: reading pages costs about 5.6× the completion tokens of reading text (stage C, effort low). Phase 3 must compare total cost, not just context size.
- Inkling-2-Mini image-row SFT in Halo is not documented as verified; LoRA rows are capped near 9.8k tokens on one H200.
- Serving a trained Mini adapter for eval: no verified path yet.
- Inkling spends many reasoning tokens on hard pages (truncation at 4k was common). Rendering may raise completion tokens more than it saves in context. Track completion tokens.
- ~~Whether the chat template supports images in tool-role messages.~~ It does (2026-12-05).
- Silent resampling (Glimmer only: past 4096 cells, or sides not multiples of 28). Inkling pads to 40 px instead; pages are sized in multiples of 40 so nothing is padded.
- Provider-side image resizing on OpenRouter/DeepInfra (checked per request against the local processor count).
- Rendered context may increase thinking length. Track completion tokens.
- Small eval subsets are noisy. Don't claim differences smaller than about 2 SE.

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
| 2026-12-05 | `experiments/` gitignored except `experiments/*/README.md`; chosen approaches move into `src/vtc/`. | Keeps the package clean; reported numbers come only from committed code. |
| 2026-12-05 | Phase 1 probe runs on OpenRouter (`meta/muse-glimmer-30b`), not self-hosted vLLM on Modal. Provider pinned to DeepInfra (bf16, matches the precision we train and evaluate in; no logprobs, 16k max output), fallbacks off. Together was considered (Meta's recommendation, has logprobs) but is believed to serve fp8; check per request that reported prompt tokens match the local processor count (detects provider-side image resizing). | Neither Meta Model API nor Baseten serves Glimmer. Modal GPU budget is kept for training. |
| 2026-12-05 | Phase 1 probe data: a private recent repo of ours instead of SWE-bench repos. | Post-dates Glimmer's training data, so readback can't come from memorization. |
| 2026-12-06 | **Switch the model to Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`), track `ft-inkling`.** Glimmer is dropped. | Phase 1 probe (exploratory numbers, 30 snippets). On equal fonts Inkling's 40 px patches give about 2.6× more compression than Glimmer's 28 px cells, and it reads at least as well. Inkling plain + indent 12 px: 2.26× (with spec), content 0.856, indentation 0.951, character accuracy 0.953. Glimmer has nothing at ≥ 1.5× with content above 0.75; its best readable plain + indent 12 px is at 0.93×. Higher reasoning on Glimmer reads better only when it finishes (27/30 packed pages truncated at 8k). |
| 2026-12-06 | **Target render config: plain + indent, DejaVu Sans Mono 12 px, 40 px cells** (one source line per row, `N│K│text`). Stretch: half-packed `[N:K]` 12 px, width 40. Flowing packed code dropped. | Packed code stays at content ≤ 0.38 on both models with any marker (`⏎N│K│`, `<N,K>`, `[N:K]`, `«N\|K»`). Half-packed `[N:K]` on Inkling: 2.49×, content 0.680, below plain + indent 10 px (2.93×, content 0.767). |
| 2026-12-06 | If a packed layout is used, the line marker is `[N:K]`, not `⏎N│K│`. | Verbatim marker recall in transcription: `[N:K]` 0.782 (Glimmer) / 0.566 (Inkling) vs `⏎N│K│` 0.025 / 0.024. Caveat: it resembles Python slices; a line containing a full `[N:K]` is rejected by the renderer. |
| 2026-12-06 | Inkling probes run on Tinker's free variant (`:peft:65536:free`), thinking effort low, 8,192-token cap (16,384 for transcription). | 4,096 truncated many replies. At 8k, plain + indent truncation went to 0 of 30. |
