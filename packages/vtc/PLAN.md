# Project plan: Inkling-2-Mini reading agentic coding context as images

This file is the working brief for this fork. Any agent working here: read `AGENTS.md` and `CLAUDE.md` first, then this file. Keep the "Decision log" at the bottom up to date.

## 1. What we want to achieve

Long agentic coding trajectories are mostly tool output: file views, grep results, test logs. Visual-text compression (Glyph, DeepSeek-OCR, AgentOCR, TraceLite, CAPS) renders text into images that a VLM reads with fewer tokens than the text would take.

The goal: take **Inkling-2-Mini** (`thinkingmachines/Inkling-2-Mini`), render more and more of its agentic coding context as images, and measure:

1. how much context we can compress (the compaction ratio), and
2. how much task success we lose at each rendering level.

If rendering works at some level, we **post-train Inkling-2-Mini with Halo** so it keeps its text-mode performance at the highest useful compression level.

We started with Muse Glimmer 30B. The Phase 1 probe showed it can't read renders at a useful compression, while Inkling-2-Mini reads plain code with explicit indentation at about 2.3×, so we switched on 2026-12-06 (decision log, `experiments/261205_readback_probe/README.md`). Stage C showed reading carries over to code understanding at the target config (1.84×). **The open question now is whether it carries over to agentic work** (Phase 2 baseline, then Phase 3).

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
| Data generation and baselines (text mode) | Tinker sampling for Inkling-2-Mini: the free variant `thinkingmachines/Inkling-2-Mini:peft:65536:free`, plus about $10 on the paid one. Phase 2 starts on the free variant (decision log); the pilot shows whether its rate and context limits carry agent runs, else the paid variant or self-hosted vLLM (`halo:vllm-0.1.dev25249`, the Inkling 2 build) on Modal. |
| Rendering sweeps and probes | Tinker, token-level prompts (`ModelInput` with `ImageChunk`s); each prompt's length is asserted equal to the local processor's count. (Glimmer probes ran on OpenRouter pinned to DeepInfra bf16.) |
| Task sandboxes (rollouts, grading) | Modal Sandboxes (Halo has a `modal` sandbox backend). Baseten Sandboxes as a second option. |
| Training (Halo) | **Modal and HF Jobs ($200 + $150), on H200.** |
| White Circle ($500) | A control and monitoring API, not compute. Optional. |

**GPU: H200** for training and self-hosted serving. The Halo LoRA SFT recipe peaked at 89.8 GiB on one B300, so H100 is out.

## 4. Model facts that matter here

### Inkling-2-Mini (current)

- MoE: hidden 2304, 24 layers, 128 routed experts (top-8). Layers 6–17 are looped three times per forward. The release ships NVFP4/MXFP8 experts; `from_pretrained` dequantizes them to bf16 (52.8 GB) (`agent-docs/models/inkling2.md`).
- **Images (measured, HF revision `fcd43a4`):** the processor does not resize. It pads to 40×40 px patches, one token per patch, and wraps each image in `<|content_image|>…<|end_message|>`. So a page sized in multiples of 40 reaches the model as drawn. At equal font size it costs about 2.6× fewer tokens than Glimmer's 28 px cells.
- **Chat:** the template has no generation prompt; the model writes its own `<|message_model|><|content_thinking|>…` header. Thinking effort is the template kwarg `reasoning_effort`: none 0.0, minimal 0.1, low 0.2, medium 0.7, high 0.9 (the template's default), xhigh/max 0.99, or a number in [0, 0.99]. The Phase 1 probes used low. Sampling: temperature 1.0 (`generation_config.json`).
- **Reasoning length:** at effort low it often spends 4k+ tokens reasoning on hard pages. Probes use an 8,192-token cap (16,384 for transcription); 4,096 truncated many replies.
- **Reported SWE-bench Verified: 79.2%, "bash only"** (model card; DeepSWE and SWE-bench Pro rows name mini-swe-agent v2.4.6). The card, the announcement, the vLLM recipe and the tinker-cookbook eval README give no reasoning effort, temperature, token or turn limits, or number of runs for it. We assume the template default, effort high (0.9); to be confirmed with Thinking Machines. Our own text-mode run with our fixed harness is the baseline, not 79.2%.
- The model card warns of repetitive reasoning loops, especially when debugging, and recommends limits on output tokens and agent turns.
- **Always count tokens with Inkling's processor** (`vtc.render.tokens`), never a formula. Each image adds its patches plus 3 tokens for its own message segment (`<|message_user|><|content_image|>…<|end_message|>`). `image_cost` counts both. The Phase 1 experiment counted patches only, so its compression figures are slightly higher than `src` will report.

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
      layouts/       #   plain.py (plain, plainindent: the target), packed.py
      fonts/         #   pinned font files (license noted)
      pages.py       #   page sizing under the token cap, multi-page split
      tokens.py      #   token accounting via Inkling-2-Mini's processor (cached)
      cache.py       #   content-hash segment cache
    context/         # policy: which parts of a trajectory get rendered
      levels.py      #   L0 (text) ... L5 (everything renderable)
      apply.py       #   messages -> messages with image parts, per level
    providers/       # inference adapters behind ONE interface
      base.py        #   ChatProvider: chat(messages, sampling) -> Completion (no tools yet)
      tinker.py      #   Inkling-2-Mini on Tinker: token-level prompts with image chunks (done)
      vllm.py        #   only if Tinker falls short (self-hosted Inkling 2 build)
    agent/           # mini-swe-agent glue: our Model class (Tinker), rendering of past observations
                     #   at query time (Phase 3). Sandboxes and the agent loop come from mini-swe-agent.
                     #   run.py (`vtc run`), records.py, grade.py (`vtc grade`, swebench 5 grading in Modal sandboxes)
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
- [x] Ask questions that need understanding rather than copying (stage C, Inkling, target config). 134 AST-graded questions on 40 whole files (1–4 pages): rendered 0.910 exact vs text 1.000. Without line-number questions it is 0.960. All 8 line-number misses are off by one; 2 structure errors put top-level functions inside the class above them. Rendered reading costs 5.6× the completion tokens (2.18× fewer prompt tokens). Harder questions (C3, 86 on 35 files) at the 1.84× target: rendered 0.930 vs text 0.977. Block nesting and return lines by line number are 1.000 in both. Whole-file `unused` scans fall to 0.842 rendered. Leading underscores are sometimes read as absent. Prompt plus completion tokens are about equal to text. **Phase 1 closed 2026-12-06.** Test logs and prose tool output were not probed; Phase 3 measures them on real trajectories.
- [x] Pick configurations on the accuracy vs. compression frontier. **Go/no-go passed for Inkling-2-Mini:**
  - **Target (`plainindent-dejavu-12px-ls125-c40-v0`):** plain + indent, DejaVu Sans Mono 12 px, line spacing 1.25 (18 px rows), on 40 px cells. One source line per row as `N│K│text`, K = leading spaces. Whole-file compression 1.84× (with the format spec paid per request). Stage C: 0.963 exact on 134 whole-file questions (text 1.000), line-number questions 0.939.
  - At line spacing 1.0 the same config compresses 2.29× but reads line numbers off by one (0.758). Readback at 1.0: content 0.856, indentation 0.951, character accuracy 0.953.
  - **Later, after SFT shows the target works:** denser configs such as half-packed `[N:K]` 12 px (2.49×; content 0.680, indentation 0.916, character accuracy 0.892) or plain + indent 10 px (2.93×). These need fine-tuning to read well. A first SFT step on pure OCR (page → text) may be needed to teach the format.
  - Glimmer failed the gate: nothing at ≥ 1.5× with content above 0.75.

### Phase 1.5: training feasibility (before any Phase 2 spending)

Halo's only measured Inkling-2-Mini SFT setup is LoRA at EP1 on one H200 with the allocator capped at 94 GiB: rows of 9,843 tokens peak at 91.5 GiB, 12.8k runs out of memory, about 4.4 GiB per 1,000 tokens past 49 GiB of weights (`agent-docs/models/inkling2.md#inkling-2-mini`). Halo refuses CP, TP and PP for Mini, so one row must fit on one GPU. Image rows for Inkling 2 are not verified in Halo. If long image rows can't be trained, the project doesn't work on Inkling.

- [x] Image rows: an Inkling-2-Mini SFT row with rendered pages (target config) goes through Halo's VLM data path and trains for a few steps. **Passed** on one H200 (`experiments/261206_inkling_image_sft/`): images in user turns and in tool messages beside native tool calls; Halo's token counts equal our processor's.
- [x] Length sweep: peak memory and step time against row length on larger GPUs (B200, B300 if available), until out of memory. **Done** (`experiments/261206_inkling_sft_context/`): H200 trains 19,155-token image rows (about 10 s per step), 26,272 runs out of memory; B300 trains 50,048 (about 22 s per step), 64,723 runs out of memory. The limit is the full-vocabulary fp32 logits built at every position (19.58 GiB at 26k, 48.24 GiB at 64k), because Halo refuses Liger's fused linear cross-entropy for Inkling 2 (logit softcap, vocabulary cut, multimodal wrapper).
- [ ] If one GPU tops out too low: EP ≥ 2 over frozen quantized experts (supported for Mini, not measured).
- [ ] Decide: the row length we can train, and whether Inkling stays.

### Phase 2: text-mode baseline

**Status: done 2026-12-06 with one seed** (seed 2 deferred, see the decision log). Base Inkling-2-Mini, text mode, high effort, 100 SWE-bench Verified instances: **resolved 84 of 100** (`baseline-l0-paid-s1`; table in `results/README.md`).

- [x] Fix the harness. Never change it after this point. Frozen as run for seed 1 (`d57e54e0`); grading at `b8f5d85c`.
  - **Harness:** [mini-swe-agent](https://github.com/swe-agent/mini-swe-agent) **v2.4.6** (pinned; MIT). It is bash only, with a linear message history, and is the version Thinking Machines used for their DeepSWE/SWE-bench Pro rows.
  - **Run:** its SWE-bench runner with `swebench.yaml` + `swebench_modal.yaml`. Each instance runs in a Modal sandbox (SWE-ReX) on the official SWE-bench image. Config defaults: step limit 250, 60 s command timeout.
  - **Model:** Inkling through a `vtc` model class implementing mini-swe-agent's `Model` protocol on top of `TinkerProvider`. It renders the bash tool through Inkling's template and parses Inkling's tool calls.
  - **Sampling:** effort **high (0.9)**, temperature 1.0.
  - **Format:** native tool calls (the default `swebench.yaml`), in Inkling's own format (`<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{...}}`). `TinkerProvider` gets tools, the tool role and tool-call parsing.
  - **Output cap:** 16,384 tokens per step, fixed (not lowered as the context fills).
  - **Context overflow** ends the instance with status `ContextOverflow`: unresolved, and reported as its own count. Tinker free limits prompt + reply to 65,536 tokens and refuses prompts over 65,530; a reply cut at the context end also counts as overflow.
  - **Past thinking: kept** (decided by the pilot, see the decision log).
- [x] Pilot of about 10 instances on the free variant first, as an experiment (`experiments/YYMMDD_swebench_pilot/`), past thinking kept and dropped: context use against its 65,536 tokens, wall time per instance, truncations, reasoning loops, sandbox cost. Subset selection is part of it. Then the harness goes to `src/` and runs the full subset. **Done** (`experiments/261206_swebench_pilot/`): keep 8/10 submitted, 2 out of context; drop 6/10, 4 out of context, 3× the completion tokens. Instances take about 3–10 minutes; no Tinker errors at 10 concurrent instances. Not graded yet.
- [x] Fix a **subset of 100 SWE-bench Verified instances** and commit their IDs (`configs/tasks/swebench-verified-100.yaml`). At p≈0.75 the standard error is about 4.3pp for 100 tasks. Picked in the pilot (`experiments/261206_swebench_pilot/subset.json`: 100 instances, proportional to repo size, seed 20261206); to be committed under `configs/` when the harness moves to `src/`.
- [x] Run text mode, ~~at least 2 seeds~~ 1 seed for now. Grade with the SWE-bench harness (it supports Modal). Seed 1 (`vtc run configs/runs/baseline-l0-paid.yaml --seed 1 --max-tasks 100`) started 2026-12-06 at `a055e622`, clean tree.
- [x] Grade with `vtc grade <run config> --seed N --max-tasks K [--dry-run] [--allow-dirty]`: swebench 5.0.2's grading steps in Modal sandboxes (see the grading decisions), one `GradeRecord` per instance in `runs/<run>/grades/`. Smoke it on a few instances before grading a whole seed.
  - Seed 1 finished 2026-12-06 at `d57e54e0`, clean tree: 100 of 100 `Submitted`, 0 infrastructure errors, 0 empty patches, each instance terminated exactly 1 sandbox. Grading smoke (3 instances, dirty tree, exploratory; records deleted so they regrade clean): it worked end to end, 343 sandbox-seconds in total.
  - **Seed 1 graded** 2026-12-06 at `b8f5d85c`, clean tree (`vtc grade configs/runs/baseline-l0-paid.yaml --seed 1 --max-tasks 100`): **resolved 84 of 100**, 16 unresolved, 0 errors, 0 empty patches. Every patch applied and no report flagged an infrastructure failure. Of the 16 unresolved: 11 fail only FAIL_TO_PASS tests, 4 only PASS_TO_PASS, 1 both. Grading took 14 min 24 s and 6,779 sandbox-seconds, estimated $1.25 (wall time, not from a bill).
  - **Billed cost of seed 1** (from the Tinker and Modal bills, reported by the user): Tinker $7.90 (our estimate $7.80), agent sandboxes $2.80 (estimate $2.37), grading $0.36 (estimate $1.25). The grading estimate prices 4 CPU + 4 GiB for each sandbox's whole wall time and overstates the bill about 3.5×; the agent-sandbox estimate understates it. Budget from the bills, not the estimates.
  - **Context use (seed 1 records):** 44 of 100 instances had a peak prompt over 65,530 tokens, the free variant's limit; the largest was 224,880. Median per instance: 64 model calls, peak prompt 56,086.5 tokens, 23,788 completion tokens, 377.85 s wall time. 1 reply hit the 16,384 cap, 1 format error.
- [ ] Seed 2 (deferred 2026-12-06): `vtc run configs/runs/baseline-l0-paid.yaml --seed 2 --max-tasks 100`, then `vtc grade` with `--seed 2`. Seed 1's bills total $11.06.
  - Seed 1 was stopped after 16 instances (2026-12-06): every finished instance's sandbox was still running (24 live at 8 workers), see the leak-fix decision. The 24 were terminated by ID. **All 16 records were infrastructure errors, not finished instances:** `Runtime did not start within ~540 s`, 0 model calls. SWE-ReX reaches each sandbox's runtime through a tunnel on `*.modal.host`, and the Claude Code sandbox allowed only `api.modal.com`/`api.modal2.com`. Allowing `*.modal.host` was not enough: SWE-ReX's aiohttp sessions ignore the sandbox's proxy, see the proxy-routing decision. The 16 rerun on resume (records with an error are not finished).

### Phase 3: the rendering ladder (ablation)

**Status (2026-12-07):** exploratory pilot in `experiments/261207_render_ladder/` (L1, k = 3, on a 15-instance easy subset on Tinker free, against an L0 rerun of the same 15). The ladder code stays in the experiment until we know which level we stop at; what `src/` gained is generic (images in the agent's prompts, text-mode token counts per call, levels and model class in run configs, a runs folder for `run`/`grade`).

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

Rendering hooks into our mini-swe-agent `Model` class. `query()` receives the text history (which mini-swe-agent also saves as the trajectory) and renders the chosen observations into images before calling Tinker. Inkling's template (revision `fcd43a4`) accepts images in user and tool messages only; system and assistant messages raise "Image content is only supported for user and tool messages". So L1/L2 fit as image parts in tool messages, but L3 (past assistant turns) and L4 (system prompt, and the tool declaration, which the template writes as JSON in its own system segment) need a different placement, to be decided and logged before Phase 3.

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
- [ ] (For denser configs later) consider a first SFT stage on pure OCR, page to text, so the model learns the format before trajectories. Mix in trajectory rows so instruction following doesn't regress.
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

- **Context on the free variant (65,536 tokens).** tinker-cookbook's SWE-bench eval reports 0% for Qwen3.5-35B-A3B because "65K context too small — all ctx overflow". Effort high plus 250 steps may overflow too. The pilot measures it. The fallback is the paid `:peft:262144` variant (decision log, 2026-12-06).
- mini-swe-agent runs instances in threads and calls `Model.query` synchronously. Our async `TinkerProvider` gets a sync bridge in the model class. That's a deliberate exception to the anyio-only rule, confined to that adapter.

- Line numbers read off pages: off by one on 8/33 questions at line spacing 1.0. Line spacing 1.25 (the target) cuts that to 2/33. Zebra row shading didn't help.
- Completion tokens: reading pages costs about 5.6× the completion tokens of reading text (stage C, effort low). Phase 3 must compare total cost, not just context size.
- Leading underscores (`_name`) are sometimes read as absent at 12 px (2 cases in stage C3). That matters for exact identifiers in tool calls; check it in readback data and target it in SFT.
- Inkling-2-Mini image-row SFT in Halo is not documented as verified; LoRA rows are capped near 9.8k tokens on one H200.
- Serving a trained Mini adapter for eval: no verified path yet.
- Inkling spends many reasoning tokens on hard pages (truncation at 4k was common). Rendering may raise completion tokens more than it saves in context. Track completion tokens.
- ~~Whether the chat template supports images in tool-role messages.~~ Glimmer's does (2026-12-05), and so does Inkling's (2026-12-06). Inkling's rejects images in system and assistant messages (see Phase 3).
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
| 2026-12-06 | **Target render config: plain + indent, DejaVu 12 px, line spacing 1.25, 40 px cells (`plainindent-dejavu-12px-ls125-c40-v0`), 1.84×.** It supersedes line spacing 1.0 (2.29×). Denser configs (half-packed `[N:K]`, 10 px) wait until SFT works on this one, possibly with an OCR-first SFT stage. | Stage C2 (134 whole-file questions, Inkling): line-number questions 0.758 → 0.939, all questions 0.910 → 0.963, completion tokens 145,741 → 94,594. Prompt plus completion is about equal (343,020 vs 335,926). Zebra shading didn't help. |
| 2026-12-06 | **Phase 1 closed.** The target config `plainindent-dejavu-12px-ls125-c40-v0` (1.84×) goes on to Phase 2/3. Test logs and prose tool output were not probed separately. | Stage C3 harder questions: rendered 0.930 vs text 0.977 exact, with equal total tokens. Line-number and nesting questions are at 1.000. Remaining gaps are whole-file scans and leading underscores. |
| 2026-12-06 | **Phase 2 (text-mode baseline) runs on Tinker's free variant** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`). Fall back to the paid variant or self-hosted vLLM only if it turns out too slow, its 65,536-token context is too small for our trajectories, or it is rate-limited. | It's free, already works end to end from the probe, and serves the exact model we train. The risks are throughput and context length; both are measured in the first Phase 2 runs. |
| 2026-12-06 | **Phase 1 code promoted to `src/`:** the `plainindent` layout with a page-height cap (`render_plainindent`, target config in `configs/render/plainindent-dejavu-12px-ls125-c40-v0.yaml`, PyYAML added); `vtc.render.tokens` switched from Glimmer to Inkling-2-Mini (Glimmer token code and tests deleted); `vtc.providers` (a `ChatProvider` protocol and `TinkerProvider`, async). The Tinker sandbox TLS workaround is in `src`, active only when `SSL_CERT_FILE` is set. Readback and QA scoring stay in the experiment. | The renderer reproduces all 40 stage C2/C3 target pages byte for byte. The provider's prompt length is asserted equal to the processor's count on every call. A real free-variant call passes as a network test. |
| 2026-12-06 | **Reasoning effort high (0.9) for all agent runs** (baseline, rendered, eval). | The template's default, and our best guess for the published 79.2%: no source states the effort used. To be confirmed with Thinking Machines; if they name another level, switch before the full baseline. |
| 2026-12-06 | **Harness: mini-swe-agent v2.4.6 (bash only), SWE-bench runner on Modal sandboxes.** It replaces our own planned harness (bash + file view/create/str_replace). | Matches the published bash-only setup and the version Thinking Machines used for their mini-swe-agent rows. Less code of our own. Its linear text history fits "trajectories stored as text, rendered at load time". |
| 2026-12-06 | **Phase 2 harness settings:** native tool calls; 16,384 output tokens per step, fixed; context overflow ends an instance as `context_overflow` (unresolved, counted separately); past thinking kept vs dropped decided by the pilot; subset of 100. Pilot and subset selection run as an experiment first; the harness moves to `src/` after. | Native calls are mini-swe-agent's default and Inkling's trained format, and put observations in tool messages, where Inkling accepts images. Free-variant context is the main unknown; the pilot measures it before anything is frozen. |
| 2026-12-06 | **Training feasibility check (Phase 1.5) before spending on Phase 2.** | Halo trains Mini only on one GPU per row (no CP/TP/PP); the one measured setup fits rows up to about 9.8k tokens, and Inkling 2 image rows are unverified in Halo. Agent trajectories will be longer than that, so this decides whether Inkling works for us at all. |
| 2026-12-06 | **Phase 1.5 results: Halo trains Inkling-2-Mini image rows**, up to at least 19,155 tokens per row on one H200 and 50,048 on one B300 (Modal, $8.99/h). Not yet decided: which GPU, and whether to cut logit memory in Halo. | Smoke test and length sweep (exploratory, `experiments/261206_inkling_image_sft/`, `experiments/261206_inkling_sft_context/`). Both out-of-memory failures are the full fp32 logits, not activations. |
| 2026-12-06 | **Keep past thinking in the agent's context** (`keep_past_thinking: true`). | Pilot, 10 instances × 2 modes (exploratory): keep submitted 8/10 vs 6/10, 2 vs 4 out of context, 195,095 vs 602,511 completion tokens, 461 vs 709 model calls. Dropping it made Inkling re-derive and loop (one instance: 12 replies at the 16,384 cap, 54 minutes). It also lets SFT train a trajectory as one row. |
| 2026-12-06 | **Agent runs use Tinker's paid variant** (`thinkingmachines/Inkling-2-Mini:peft:262144`) for every task, baseline and Phase 3 alike, not paid only for tasks known to be long. Per-call seeds are fixed (run seed × 1,000,000 + call index) and per-task tokens (prompt, cache hits, completion) are recorded, so tasks that stayed under 65,530 can later be rerun on the free variant. | Free is the same model: the same seed gave replies of identical length on both (speed test, `experiments/261206_swebench_pilot/`). Paid is 1.69× faster (2× on long replies) and removes 65k overflows (2/10 in the pilot), for about $3.50 per 100-instance seed (third-party prices, prefix cache confirmed). Paid only for tasks known to be long would be a retry-on-failure policy that inflates the baseline, and rendering changes which tasks overflow. A free rerun only reproduces a paid trajectory if the sandbox outputs are deterministic too: check before relying on it. |
| 2026-12-06 | **Agent harness in `src/vtc/agent/`, run as `vtc run <configs/runs/*.yaml> --seed --max-tasks [--dry-run] [--allow-dirty]`.** It drives mini-swe-agent 2.4.6's agent, SWE-bench config and Modal environment per instance, stops each sandbox when its instance ends (it didn't: see the leak-fix row below), and writes one `TaskRecord` per instance (`runs/<config>-s<seed>/records/`). Modal sandboxes: 1 CPU + 2 GiB. | mini-swe-agent's runner never stops its sandboxes: each pilot sandbox idled to its 1-hour limit at Modal's sandbox rate (3× function rates), about $8 for 20 instances that used about 3 sandbox-hours. Our own loop also gives resumable records with git SHA and dirty flag. |
| 2026-12-06 | **Grading: `vtc grade` runs the official SWE-bench harness (`swebench==5.0.2`) on Modal** as a subprocess inside `runs/<run>/grading/`, and writes one `GradeRecord` per instance (status resolved / unresolved / empty_patch / error). A harness-flagged environment fault (`infra_failure`) is an **error to regrade, not unresolved**; empty patches are unresolved without a sandbox; run records with an infrastructure error are not graded (rerun first). The resolved rate is reported over the graded instances, with the subset size and error count beside it. | The official harness is what published numbers use. Running it in the run's folder keeps its relative `logs/` and report there without patching it. Counting harness infrastructure faults as unresolved would silently lower the baseline. Grading sandboxes are sized by the harness (4 CPU). |
| 2026-12-06 | **Grading runs swebench 5's grading in our own Modal sandboxes, not the official harness's Modal mode** (replaces the subprocess design in the row above). For each instance, `vtc grade` does the steps of swebench 5.0.2's Docker `run_instance` in a Modal sandbox (app `vtc-grade`, 4 CPUs, 4 GiB requested, tagged and terminated like `vtc run`). It starts the instance's prebuilt image (`swebench/sweb.eval.x86_64.*`, the image the agent ran on), applies the patch with swebench's `GIT_APPLY_CMDS` from a clean tree each time, runs swebench's eval script under `timeout 1800`, and grades with swebench's `get_eval_report`. It grades against `SWE-bench/SWE-bench_Verified`, the agent ran on `princeton-nlp/SWE-bench_Verified`. **A patch that doesn't apply and tests that time out are `unresolved` with a note**, where swebench writes no report (an error); harness-flagged environment faults stay `error`. `GradeRecord.sandbox_seconds` records each instance's sandbox time. Checked by a network test: `django__django-11119`'s reference patch grades resolved, an unappliable patch unresolved. | swebench 5.0.2's `--modal` path is broken: it builds images from `setup_env_script`/`install_repo_script`, which v5's `TestSpec` no longer has (a TODO in the package), so every instance errors. v5 also needs datasets with `image`/`eval_script`/`log_parser` columns; on the 100-instance subset the new dataset matches the old on problem statement, base commit, repo, version, patch, test patch and parsed FAIL_TO_PASS/PASS_TO_PASS. Rejected: swebench 4.x (its Modal mode builds environments from scratch instead of the official images, and lacks v5's grading fixes), sb-cli (patches go to an external service), local Docker (x86 emulation on this Mac). Baseten would need the same runner. An `error` grade is retried on every `vtc grade`, so a deterministic patch failure or a hanging test must not be one; the leaderboard counts both as not resolved. |
| 2026-12-06 | **Phase 2 closes with one seed; seed 2 is deferred**, to be run before the baseline is compared with rendered or trained runs in a way where ±4pp matters. | User decision. Seed 1 resolved 84/100 (standard error about 3.7pp at p=0.84, n=100); seed 1's bills total $11.06. Phase 3 rungs run on the same subset and can be compared against seed 1 now, with that noise in mind. |
| 2026-12-06 | **Sandbox leak fix: tag and terminate.** Each instance's Modal sandbox is created with tags `vtc_run`/`vtc_instance`. When the instance ends, `vtc run` terminates every running sandbox of the `swe-rex` app with its tags, waiting until each has stopped (`terminate(wait=True)`; without it `poll()` still reports it running), and raises if one survives. Checked against real Modal by a network test (`tests/agent/test_run.py`). `vtc run` also sweeps its run tag at start and end, catching sandboxes left by a killed process. `TaskRecord.sandboxes_terminated` records how many it stopped (normally 1). `env.stop()` is no longer used. | Seed 1 leaked every sandbox: SWE-ReX 1.4.0's `ModalDeployment.stop()` terminates a sandbox only if `poll()` shows it has already exited (an inverted check), and its runtime close failed with a DNS error first. mini-swe-agent's `env.stop()` swallows all exceptions under a 10 s timeout, so it failed silently. Each leaked sandbox would idle for its 3,600 s timeout. Tags also cover a sandbox whose start fails midway, before we hold a handle. |
| 2026-12-06 | **SWE-ReX runtime traffic goes through the configured proxy** (`vtc.agent.proxy.route_swerex_through_proxy`, called by `vtc run`). When a proxy variable (HTTPS_PROXY, ALL_PROXY, …) is set, `swerex.runtime.remote` alone gets a copy of the aiohttp namespace whose `ClientSession` defaults to `trust_env=True`; exception classes stay the real ones. Unset, nothing changes. Runs from inside the Claude Code sandbox also allow `*.modal.host`. Chosen over running `vtc run` outside the sandbox, so runs can be launched and monitored from here. | Inside the Claude Code sandbox, egress only goes through a proxy. The Modal SDK uses it, so sandboxes were created and terminated fine. SWE-ReX 1.4.0 creates its aiohttp sessions without `trust_env` and connected directly, so every runtime request failed at DNS: all 16 seed-1 records and the first smoke ended `Runtime did not start` with 0 model calls. Checked directly: aiohttp without `trust_env` fails with `ClientConnectorDNSError`, with it the request reaches Modal. It patches a third-party module attribute (written against swe-rex 1.4.0), like the Tinker TLS workaround, and may break on an upgrade. |
| 2026-12-07 | **Phase 3 starts as an experiment (`experiments/261207_render_ladder/`), simplest level first.** L1 with k = 3 on 15 easy instances on Tinker free (L0 rerun on the same 15 as reference, seed 2), then a full 100-instance rung on paid only if the pilot works. After L2, try what raises compression (half-packed `[N:K]`, past assistant turns rendered into a user turn), keeping enough performance that training doesn't start from 0%. | User decision. Easy subset (`select_subset.py`): instances whose seed-1 calls would still fit 65,536 tokens with completion tokens ×3, since rendered reading may think longer; 15 of 100, 14 resolved in seed 1. It is biased towards short trajectories and towards seed-1 successes, so the L0 rerun is the comparison, not seed 1. |
| 2026-12-07 | **Observations render with `plainindent` (rows numbered from 1 within each output), and rendered levels add a note to the system prompt** saying that N counts rows of that output and is not a file line number. Absolute file line numbers (from `sed -n a,bp`, `cat`, `nl`) only if the pilot shows numbering errors. | User decision: measure whether relative numbers confuse the model before fixing it. The note is part of the rendering, so L0's prompt is unchanged. |
| 2026-12-07 | **What renders:** only the bodies of `<output>`, `<output_head>` and `<output_tail>` blocks; tags, return code, exceptions and warnings stay text. A block stays text if the renderer refuses it (line over 1,800 px, tab, missing glyph) or its pages cost at least its text tokens. Each observation is rendered once per instance (content-hash cache). | Unrenderable lines: about 5.7% of seed-1 observations have one; changing whitespace would mislead `sed` edits. Rendering once keeps pages byte-identical, so the prefix cache keeps working. |
| 2026-12-07 | **Tinker's prefix cache works across image chunks.** | `cache_check.py` (free, $0): each L1 call's cache hit equals the prefix shared with the previous call, rounded down to 128-token blocks (8,336 → 8,320, 8,816 → 8,704, 10,228 → 10,112); the same prompt again hits all 11,520 tokens. At L1 each call re-sends about 2k uncached tokens (the observation that ages past k becomes an image), against a few hundred in text mode. |
| 2026-12-07 | **Tinker budget raised to $20** (+$10); spend tracked in `results/README.md` (spend ledger). | User decision. About $12 left after seed 1 (estimate). |
| 2026-12-07 | **L1 pilot result (exploratory): L1 k = 3 works zero-shot but saves little.** Proposed next (pending the user's decision): measure denser options offline before any further agent run, rather than a full paid L1 rung. | easy15 on Tinker free, seed 2: L0 resolved 14/15, L1 13/15 (the one loss ran out of context while setting up a repro script; no visible misreading). Compaction 1.209 at matched states (offline on all 100: L1 1.21×, L2 1.22×), but 19% more completion tokens and 11% more calls, so L1 sent more prompt tokens in total (10.69M vs 9.93M). |
| 2026-12-07 | **k = 0 (every observation rendered, the latest included) is parked as a training-experiment option, not the default.** Rendered runs keep the latest observations as text (k ≥ 1). | easy15, free, seed 2 (exploratory): k = 0 resolved 13/15 like k = 3, but 6 edits failed with "pattern not found" (0 at L0 and k = 3), calls 921 vs 534 at L0, completion tokens 298k vs 158k, prompt tokens sent 2.16× L0, 2 context overflows. Exact strings copied from an image of the latest output don't match the file (Phase 1's "never render what the model is about to edit"). It would allow one SFT row per trajectory, if training made reading exact strings reliable; user decision to keep it for later. |
| 2026-12-07 | **Denser layouts next, at k = 3:** plainindent 10 px line spacing 1.0 (`plainindent-dejavu-10px-ls100-c40-v0`) and half-packed `[N:K]` 10 px, 30 characters per column (`halfpacked-dejavu-10px-w30-bracket-c40-v0`), on easy15 on free. Page width and height fitted to each output (adaptive), and turning observations into images in blocks of k turns (one SFT row per k turns), come later. | Offline at k = 0 (easy15): full packed 10 px reaches 1.80× but read at content ≤ 0.38 zero-shot in Phase 1; half-packed 10 px w30 1.675×; plainindent 10 px ls 1.0 1.507×; target 1.250×. At k = 3: 1.543× and 1.417× vs 1.210×. Line spacing 1.25 was chosen for line-number questions, and row numbers in observations don't refer to file lines. User decision. |
| 2026-12-07 | **Denser layouts work zero-shot at k = 3 (exploratory): half-packed `[N:K]` 10 px w30 1.606×, plainindent 10 px ls 1.0 1.441×, both 14/15 like L0, no failed edits.** | easy15, free, seed 2. Half-packed: 710 calls vs 534 at L0, completion 212k vs 158k, prompt tokens sent 1.13× L0. Plainindent 10 px: 636 calls, 199k completion, 1.07× L0. Phase 1's readback scores (half-packed content 0.680) understated what the agent manages; it re-reads more (`sed -n` 179 vs 82). |
| 2026-12-07 | **Full packed `[N:K]` 10 px w60 works zero-shot at k = 3 (exploratory): 1.785×, 13/15, no failed edits, and the first config to send fewer prompt tokens in total than L0 (0.92×).** | easy15, free, seed 2. Misses: `django__django-11848` (L0 misses it too) and `django__django-13925` (missed by all 5 rendered runs, resolved at L0 and in seed 1). Completion tokens 179k vs 158k at L0, calls 689 vs 534. Phase 1's readback (packed content ≤ 0.38) badly understated agent performance. |
| 2026-12-07 | **Rendering observations alone tops out near 1.9× at k = 3; going past that needs L3 (past thinking and tool calls). Proposed (pending the user's decision): no agent run below 10 px for now.** `django__django-13925`, missed by all 5 rendered runs, is a failed recall of the memorized upstream patch, not a misread. | Offline (easy15, every 5th call), full packed k = 3: 10 px 1.632, 9 px 1.698, 8 px 1.730; observations made nearly free (4 px): 1.855 (k = 3), 2.117 (k = 0). 13925: both text runs wrote the upstream fix from memory; all rendered runs tried to recall it and couldn't. |
| 2026-12-07 | **L3 (old turns, thinking included, rendered into user messages) zero-shot: 3.29× at matched states, 12/15 (all 12 submissions resolve, 3 context overflows), but the agent re-reads and re-plans: 1,392 calls vs 534 at L0, prompt tokens sent 3.3× L0.** | easy15, free, seed 2, full packed 10 px, k = 3 (exploratory). `sed -n` 708 vs 82; e.g. `scikit-learn__scikit-learn-14710` 232 commands with the same file range read 6 times, 54 at L1. No failed edits. Like the Phase 2 pilot with past thinking dropped. A behaviour gap that SFT on re-rendered text-mode trajectories targets (H2). |
| 2026-12-07 | **L1 full packed 10 px w60 at k = 0 collapses zero-shot (exploratory): 5/15 (8 context overflows, 2 at the step limit), 2,710 calls vs 534 at L0, compaction 1.467×.** Full packed is usable only when the latest output stays text (k ≥ 1). | easy15, free, seed 2. Rows wrap mid-line at 60 characters; the model takes the wraps for truncation (351 turns' reasoning in all 15 instances says truncated, cut off or garbled, vs 10 at k = 3 with the same layout) and re-reads line by line (`sed -n` 762 vs 82). No failed edits. Plainindent 12 px at k = 0 (no wrapping) got 13/15. |
| 2026-12-07 | **Half-packed 10 px w30 at k = 0 collapses too (exploratory): 2/15, 13 context overflows, 2,039 calls (14/15 at k = 3).** At k = 0, zero-shot, wrapped rows read as truncated output whether or not each line starts a row; only a layout that never wraps (plainindent) held at k = 0. | easy15, free, seed 2. Reasoning says truncated, cut off or garbled in 335 turns, in all 15 instances (5 at k = 3). Offline at k = 0, half-packed 10 px beats plainindent 10 px (1.507×) clearly only at widths where most lines wrap: w30 1.675× (57.9% of lines wrap), w80 1.530× (8.1%), w120 1.374× (1.0%). |
| 2026-12-07 | **L1 plainindent 10 px ls 1.0 at k = 0 (no wrapping): 10/15, 5 context overflows, 1,409 calls (14/15 at k = 3). Zero-shot, k = 0 (one SFT row per trajectory) holds only at plainindent 12 px (13/15, 1.235×).** | easy15, free, seed 2 (exploratory). All 10 submissions resolve; reasoning says truncated or garbled in 126 turns (14 instances) even without wrapping. Compaction 1.476×; prompt tokens sent 3.9× L0. |
| 2026-12-07 | **Inkling-2-Small at L3 k = 3 (full packed 10 px) with a note to rely on the images and not re-read: 13/15, no context overflows, 676 calls, `sed -n` 223 (Mini L3 without the note: 12/15, 1,392 calls, 708; Mini L0: 14/15, 534, 82).** Small is a candidate teacher for L3 SFT targets (user decision to test it; Small is allowed in the competition per the user). | easy15, Tinker paid (`thinkingmachines/Inkling-2-Small`, context capped at 65,536 to match free Mini), seed 2 (exploratory). Small shares Mini's tokenizer, chat template and processor values, so token counts carry over. Prompt tokens sent 7.35M (0.74× Mini L0), completion 223k. Tinker $0.92 estimated from tokens. Confounded: model and note changed together; Mini + note and Small L0 not run yet. |
| 2026-12-07 | **Inkling-2-Small at L1 k = 0 with a note that each image is the complete output: plainindent 10 px 13/15 (Mini without note 10/15), full packed 10 px w60 12/15 (Mini 5/15).** Small can produce k = 0 trajectories (one SFT row each) at 1.49× and 1.74×. | easy15, Tinker paid, seed 2 (exploratory). Calls 946 and 1,523 vs 534 at Mini L0; prompt tokens sent 2.06× and 3.48× Mini L0; Tinker $1.00 and $1.53 estimated from tokens. Both resolve `django__django-13925` (missed by every Mini rendered run). Confounded: model and note changed together. |
| 2026-12-07 | **Inkling-2-Small at L3 k = 1 (full packed 10 px, with the note): 14/15, no overflows, 2.63× at matched states; per-instance peak context 1.63× below Mini L0 (median; range 1.04–4.05), vs 2.35× at k = 3 (13/15).** | easy15, Tinker paid, seed 2 (exploratory). 852 calls (k = 3: 676; Mini L0: 534), `sed -n` 299 (223; 82), prompt tokens sent 9.53M (0.96× Mini L0). Rendering compresses more per prompt than at k = 3 (peak 2.48× vs 2.37×) but trajectories get longer. Tinker $0.81 estimated from tokens. |
| 2026-12-07 | **New experiment `experiments/261207_graphic_markers/`: mark packed lines with colour or shape instead of characters, and render every character (escapes for tabs, control characters and missing glyphs), so no piece is refused.** User decision; it comes before rendering each old turn as one image and before content colouring (arXiv 2602.01785). | At Small L3 k = 3, 6.4% of prompt tokens stayed text because the renderer refused them: 6.1% contain a literal `[N:K]` (Small copies markers into its reasoning; Python slices), 0.3% tabs, control characters or missing glyphs. Markers are also 12.5% of the cells on that run's pages; a badge marker (N and K on coloured backgrounds) cuts cells to 0.938×. |
| 2026-12-08 | **Copy-back readback cannot rank marker styles, the red row fill or note versions for Inkling-2-Mini: every condition is at the floor (content accuracy 0.02–0.11, no exact copy) on full packed 10 px pages.** Proposed (pending the user's decision): a probe of short exact-answer questions per rule (line lookup, indentation, single-line copy across row breaks, black brackets, escapes) at effort high. | `experiments/261207_graphic_markers/`, 1,593 requests on the free variant, 0 errors, $0 (exploratory): 9 marker styles (rounds 1–2), red fill on and off, 7 note versions (round 3). `bracket-black` there is pixel-identical to the L3 runs' pages, which the agent used successfully at L1 k = 3 (13/15): readback understates agent use, as in Phase 1. |
| 2026-12-08 | **Run both: a question probe on Mini (effort high) and an Inkling-2-Small L3 k = 3 agent run with stitch pages (every character drawable, blue `[N:K]`, red short-row fill).** User decision. | Question probe: 4 exact-answer questions per snippet (line lookup, indentation, copy a line across a row break, copy a line with brackets or escapes), 8 conditions × 79 snippets, free variant. Agent run: as `ladder-l3k3-pk10w60-reuse-small` with only the drawing changed; offline on the same histories its prompts are 0.964× (compaction 2.484× → 2.577×). |
| 2026-12-08 | **Small L3 k = 3 with stitch pages (every character drawable, blue `[N:K]`, red short-row fill): 15/15 resolved (old pages 13/15, Mini L0 14/15), compaction at matched states 2.79× (old pages 2.49×), but longer trajectories (880 calls vs 676), so per-instance peak context 1.83× below Mini L0 (old pages 2.35×).** | easy15, Tinker paid, seed 2 (exploratory), `experiments/261207_graphic_markers/`. Prompt tokens sent 11.58M (1.17× Mini L0), completion 338k; Tinker $1.33 estimated from tokens. Per-instance calls swing both ways between the runs, so one seed can't put the longer trajectories on the pages. |
| 2026-12-08 | **Agent sandboxes have internet access and the agent uses it to fetch the upstream project: 38 of 100 instances in `baseline-l0-paid-s1` fetched their own project (later Django/pytest releases, GitHub issue and PR searches), 34 of them resolved (others: 50 of 62).** Every run so far may be inflated by this, the reported baseline (84/100) included. Proposed (pending the user's decision): block sandbox network for runs and grading-independent steps, rerun the baseline, and drop or flag trajectories that fetched upstream code before using them as training data. | Found while checking why Small L3 with stitch pages ran longer (+193 commands: +82 upstream research, +30 re-reads of ranges now in images, the rest post-fix polishing). `django__django-13925` resolved there after reading Django 4.2.16's `_check_default_pk` (the fixed code). Count: `pip download`/`install` of the package by name (not `-e`) or `git clone`/`curl`/`wget` of its GitHub or PyPI files, with a success line in the output. |
| 2026-12-08 | **`vtc run` can block the agent sandbox's outbound network: `sandbox.block_network: true` uses `vtc.agent.sandbox.OfflineModalEnvironment` (SWE-ReX 1.4.0 baked into the image, `outbound_domain_allowlist=[]`). Default off, so earlier configs keep meaning what they ran with; new runs should set it.** User decision to block, measure and flag. Prepared, not run: `configs/runs/baseline-l0-paid-offline.yaml` on the 38 instances (`configs/tasks/swebench-verified-100-fetched38.yaml`), paid variant, seed 1; about $3.94 at list prices (their baseline cost). | Modal refuses `block_network=True` with open ports and SWE-ReX reaches its runtime through one; an empty outbound allowlist blocks egress but keeps the tunnel. `pipx run swe-rex` downloads at start, so the image installs it at build time. Network test (`tests/agent/test_sandbox.py`, real sandbox): commands run; `pip download django==4.2.16` finds "versions: none"; `curl api.github.com` gets "Failed to connect". 23 of the 38 peaked above the free variant's 65,536 tokens in the baseline, so the rerun needs the paid variant to compare. |
| 2026-12-08 | **First rerun with the network blocked: Mini L0 and Small L3 k = 3 (old pages, reuse note, the 2.35× run) on easy15, seed 2; the 38-instance baseline rerun waits.** User decision. | The stitch-pages Small run's two extra resolves over the old-pages run (`django__django-11848`, `django__django-13925`) are both instances where it fetched its own project, as are its two biggest growers (`pytest-dev__pytest-7982` 61 → 154 calls, `scikit-learn__scikit-learn-14141` 32 → 113); the old-pages run fetched nothing. A first attempt failed every instance before any call: mini-swe-agent sets the task image only for environment classes it knows by name; `instance_config` now sets it for the offline class (tested). |
| 2026-12-08 | **Mini L0 on easy15 with the network blocked: 14/15, the same instances as with network (513 calls vs 534).** The easy15 Mini baseline stands. | `offline-l0-free-s2`, free variant, seed 2 (exploratory). 10 network attempts, all failed; no instance fetched its own project (2 did with network, both resolved either way). |
| 2026-12-08 | **Small L3 k = 3 (old pages, reuse note) with the network blocked: 14/15 (with network 13/15), compaction 2.91×, per-instance peak 2.15× below Mini L0 offline; 878 calls vs 676 with network.** Small at L3 holds without the network. Run-to-run length varies a lot (same config and seed: 676 vs 878 calls), so the stitch run's 880 calls don't show the new pages lengthen trajectories. | `offline-l3k3-pk10w60-reuse-small-s2`, easy15, Tinker paid, seed 2 (exploratory); Tinker $1.29 estimated from tokens. No instance fetched its own project; growth sits in `django__django-13363` (90 → 176) and `django__django-13925` (53 → 116); instances that never used the network repeated exactly. |
| 2026-12-08 | **A no-internet note in the system prompt (user decision) cuts Mini L0's network attempts from 10 to 1; 13/15 vs 14/15 without it (the extra miss, `django__django-13925`, flips both ways between runs).** Proposed: offline runs carry the note from now on, L3 notes included. | `offline-l0-note-free-s2`, easy15, free variant, seed 2 (exploratory); 546 calls vs 513. Note text in `experiments/261207_graphic_markers/notes_model.py`. |
| 2026-12-08 | **At 12 px, line spacing 1.25 (blue `[N:K]`, red fill) Mini reads full packed pages: on the replies that finish, line lookup 1.00, indentation 1.00, exact copy of a row-crossing line 0.60 (character accuracy 0.99) and of a bracket/escape line 0.53 (0.89); at 10 px 0.29–0.60 and 0–0.20. But only 15 of 79 replies finish within 16,384 tokens (10 px: 5–7), and compaction at L3 drops from 2.57× to 2.07×.** | `experiments/261207_graphic_markers/qprobe.py`, free variant, effort high, 79 requests (exploratory); finished replies may be the easier snippets. Offline compaction on the Small L3 histories, every 3rd call. User decision to try 12 px / 1.25. |
| 2026-12-08 | **Small reads 12 px / spacing 1.0 pages far better than Mini (35/79 replies finish vs 6; line lookup 0.43 vs 0.08 over all replies), and Mini and Small share a near-identical vision backbone (cosine 0.9993–0.9999) with separately trained projectors.** Mini's limit is on the projector/language side, which SFT can reach; for Mini zero-shot, spacing 1.25 reads better than 1.0 (15 vs 6 finished). | `experiments/261207_graphic_markers/`, question probe, 79 snippets, effort high (exploratory). Small: Tinker $1.03 estimated from tokens. Encoder: safetensors headers and range-fetched tensors from the Hub. |
| 2026-12-08 | **Alternate-line shading doesn't help Mini read 12 px pages (finished replies 15 → 10 at spacing 1.25, 6 → 2 at 1.0); spacing 1.25 stays the best zero-shot layout for Mini.** Proposed: no shading. Mini probes run at 16 workers from now on (11.7 s per request vs 24 s at 6, no rate limiting on the free variant). | `experiments/261207_graphic_markers/qprobe.py`, 79 snippets per condition, effort high, $0 (exploratory). Which snippets finish is largely random (3 of 22 finish in both runs at 1.25), so only the consistent 1.25 vs 1.0 gap is trusted. |
| 2026-12-08 | **Mini's working layout: blue `[N:K]`, red short-row fill, every character drawable, 12 px, spacing 1.25 (user decision, pending the 12 px marker and fill probe). Each old turn drawn as one image with section headers (`turn_model.py`): offline on the network-blocked Small L3 histories, compaction 2.69× at 12 px / 1.25 (per piece: 2.30×; old pages 10 px per piece: 2.90×) and 3.64× at 10 px / 1.0.** | `experiments/261207_graphic_markers/compare_compaction.py`, every 2nd call, k = 3, $0. Old turns remain 60–75% of the prompt as images; issue 10–14%, last 3 turns 13–20%. Marker and fill probe at 12 px / 1.25 running (Mini, free, 395 requests). |
| 2026-12-08 | **One image per whole turn is the right page shape: splitting long turns into one-column or shorter pages saves nothing (0–1.8% more tokens), choosing the column count saves nothing, and choosing the column width per turn (40–120 characters) saves 3% of image tokens.** Adaptive width is worth about 2% of the prompt; not built yet. | `experiments/261207_graphic_markers/page_shapes.py`, 818 distinct old turns of the network-blocked Small L3 run weighted by appearances, 12 px / 1.25, $0. Multi-column pages split rows evenly across columns, so the last column isn't left mostly empty. |
| 2026-12-08 | **Agent test of whole-turn pages (12 px / 1.25, Mini's layout) with Small on easy15, network blocked, no-internet note, seeds 2 and 3, all 15 instances at once (user decision).** Multi-column pages now put the cell-rounding slack into the column gaps (`spread_gutter`). | `experiments/261207_graphic_markers/configs/offline-l3k3-whole12-reuse-small.yaml`; about $1.3–1.6 of Tinker per seed (estimate), of about $4.13 left. |
| 2026-12-08 | **Whole-turn pages at Mini's layout (12 px / 1.25) work for Small: 13/15 and 14/15 (seeds 2, 3), 571 and 478 calls (Mini L0 513; old pages 878), prompt tokens sent 0.55× and 0.43× Mini's text run, per-instance peak 2.20× and 2.65× below Mini L0's, every instance below it.** The best L3 configuration so far, and readable by Mini; the candidate for teacher data. | easy15, network blocked, reuse and no-internet notes, `experiments/261207_graphic_markers/` (exploratory). Tinker $0.71 + $0.60 estimated from tokens. Matched-state compaction 2.10–2.17× (short trajectories). Confounded: drawing and the no-internet note changed together. |
| 2026-12-08 | **At 12 px / 1.25, `[N:K]` brackets are the markers Mini reads (15–19 of 79 replies finish, blue or black) and dots or badges are not (2–3); the red fill has no measurable effect (19 without, 15 with).** Mini's layout stays blue `[N:K]`, 12 px / 1.25; whether to keep the fill is open (neutral here; the whole-turn Small runs used it). | `experiments/261207_graphic_markers/qprobe.py`, 395 requests, free variant, 24 workers (9.35 s per request, no rate limiting), $0 (exploratory). |
| 2026-12-08 | **Keep the red fill (user decision): Mini's layout is the one the whole-turn Small runs validated (blue `[N:K]`, red fill, 12 px / 1.25, whole turns). Not worth it: replacing runs of 2+ spaces with a number saves 1.0–1.4% of image tokens (about 0.5–0.7% of the prompt).** | Spaces inside lines are 11.0% of drawn characters but runs of 2+ only 1.9%; leading spaces (as many again) are already folded into K. `experiments/261207_graphic_markers/spaces.py`, $0. |
| 2026-12-08 | **Measure the chosen layout on harder instances: Small, whole-turn pages 12 px / 1.25, network blocked, on 20 random instances of swebench-verified-100 outside easy15, seeds 2 and 3, all 20 at once (user decision; $10 added to the Tinker budget, now $30).** | `experiments/261207_graphic_markers/swebench-verified-100-rest20.yaml` (`random.Random(20261208)`, 8 django, 5 sphinx, 2 requests, 1 each of matplotlib, xarray, pytest, scikit-learn, sympy); estimated $2.98–3.61 per seed from each instance's tokens in Mini's paid baseline at Small's prices, scaled by the easy15 whole-turn ratios. 9 of the 20 peaked above 65,536 tokens as text in Mini's baseline; the 65,536 cap may end some unresolved. |
| 2026-12-08 | **Whole-turn Small on 20 harder instances: 12/20 and 8/20 resolved, but 7 and 11 instances hit the 55-minute wall-time limit; where it submitted it resolved 20 of 22. Compaction about 2.35× and peak context about 2.4× below Mini's text baseline on the same instances (which resolved 18/20 with network).** Per-call latency grows with the trajectory (3 s early, 40–50 s late; median 33.5 s vs 8 s on easy15). Proposed (pending the user's decision): rerun the timed-out instances with a 2-hour limit. | `experiments/261207_graphic_markers/`, seeds 2 and 3 (exploratory). Tinker $2.52 + $2.27 estimated from tokens; Modal sandboxes $2.53 + $2.88 (wall time). 14 of 20 peak above H200's 19,155-token row limit, none above B300's 50,048. |
| 2026-12-08 | **Training-data sources checked (facts; choices pending the user): R2E-Gym-Subset has 4,578 tasks from 10 repos (pandas 1,444, numpy 781, pillow 620, orange3 482, aiohttp 299, tornado 261, scrapy 215, pyramid 189, datalad 179, coveragepy 108), none of SWE-bench Verified's 12, issues written from commits. SWE-rebench v2.1-rl (21,272 tasks, 20 languages, 11,925 Python, real issues, Harbor format, audited pinned images) mixes SWE-rebench V2 tasks (V2: 32,079 tasks, 3,617 repos, none of Verified's repos) with 7,935 Python tasks from SWE-rebench V1, which does contain Verified repos (sympy 732, sphinx 162, xarray 277, matplotlib 159, astropy 114, seaborn 47, scikit-learn 1, issues 2014–2025).** No V1 instance has a Verified instance id, but 16 share a Verified instance's base commit; dropping all 12 Verified repos removes them. | R2E repo counts: Hugging Face dataset-viewer statistics. SWE-rebench: `repo`, `instance_id`, `base_commit`, `created_at` columns of `nebius/SWE-rebench` (test + filtered) and `nebius/SWE-rebench-V2` read from their Parquet files; Verified ids and commits from `princeton-nlp/SWE-bench_Verified`. The Harbor v2.1-rl task list itself (and how its tasks map back to V1/V2 ids) is not yet downloaded. |
| 2026-12-08 | **Training data: SWE-rebench v2.1-rl, Python only, keeping each task's source tag (V1/V2); permissive licences only; all 12 SWE-bench Verified repos dropped; a set of repos held out entirely for validation (performance on repos unseen in training).** Two kinds of samples: (1) Inkling-2-Small traces at our layout (whole-turn pages, 12 px / 1.25); (2) Inkling-2-Mini text traces, kept in their original form, rendered into reading tasks. Reading tasks must not reward transcribing whole pages; their task types and how much thinking their targets carry are open and need a literature search and experiments. User decisions. | Small's traces stop at the Tinker budget; the user has $100 on Baseten model inference and $100 on Nebius for running Inkling-2-Small there, and $100 each on Baseten and Daytona sandboxes. |
| 2026-12-08 | **Proposed (pending the user's decision): Daytona as a second sandbox back-end (blocks outbound network: `network_block_all` / allow lists; runs images as snapshots; SWE-ReX has a Daytona deployment, needs the `daytona_sdk` package), not Baseten Sandboxes (outbound blocking not documented; each image needs Baseten's sandbox server added). Inkling-2-Small via Nebius Token Factory (`thinkingmachines/Inkling-2-Small`, image input, $0.30 / $1.00 / $0.06 cached per 1M).** Needs a provider adapter for OpenAI-style chat and a small probe: provider-reported prompt tokens against our processor's count (image resizing), the chat template and tool calls as on Tinker, reasoning returned. | Smoke tests first: about 10 SWE-rebench tasks on Daytona with the network blocked; a few Nebius requests. Baseten model inference: slug and per-token pricing not confirmed. |
| 2026-12-08 | **The short-question probe (Mini, effort high) cannot rank markers, fill or notes either: 380 of 412 replies ran out of 16,384 tokens transcribing the page in their reasoning; stopped at 412 of 632.** Readback on Mini is not a usable signal for 10 px full packed pages; choose by agent runs with the network blocked, or probe with Small. | `experiments/261207_graphic_markers/qprobe.py`, free variant, $0 (exploratory). Scores 0–0.1 everywhere = no answer, not wrong answers. |
