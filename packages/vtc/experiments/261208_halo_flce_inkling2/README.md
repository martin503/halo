# 261208 Halo: fused linear cross-entropy for Inkling 2 (handoff plan)

**Status (2026-12-09): done (H200 only).** Halo change written and checked in the image (CPU tests, GPU kernel test), H200 sweep and a same-Halo CE baseline run; results under [Results](#results-h200-fused-loss-on-exploratory) and [Conclusion](#conclusion). B300 not run (the user's call). The Halo change is uncommitted. Written 2026-12-08 as a handoff for a Claude session started from the repo root (`/Users/marcin.mazur/repos/whitecircle/halo-private`). Update this README as you go: it is the only tracked file in this folder.

## Question

Can Halo train Inkling-2-Mini SFT rows without building the full-vocabulary fp32 logits at every position, so the trainable row length on one GPU goes up? Today the logits are what runs out of memory (H200: 19,155 tokens trains, 26,272 OOM; B300: 50,048 trains, 64,723 OOM; `../261206_inkling_sft_context/README.md`). Our SFT rows (block schedule, window 5, `../261208_block_rows/README.md`) reach 34,447 tokens on resolved trajectories (41,422 on all), so H200 can't take 27% of the harder rows today; B300 can take all of them.

## Before you start (rules for the executing session)

1. **Read, in full:** the repo-root `AGENTS.md` (competition rules), the repo-root `CLAUDE.md` (Halo's code rulebook), and `packages/vtc/CLAUDE.md` (the user's own rules for this project: money, git, experiments). `packages/vtc/PLAN.md`'s decision log has the project context.
2. **Git:** never run a git command that changes repository state (no commit, checkout, fetch, stash, apply). The user handles git. Read-only commands are fine.
3. **Money:** every Modal run needs the user's explicit go-ahead first, stating scope (runs × GPU × timeout), and a cost cap. Write each script with a dry-run mode that prints the plan and cap without calling Modal (as `../261206_inkling_sft_context/modal_app.py` does).
4. **Halo's rules for this change:** fix the root cause, small diff, fail loud, hold the whole family/parallelism matrix in mind, a test that fails when the behaviour breaks, update the owning doc page (`skills/docs/docs-ownership.md`), run ruff + the convention tests + the touched CPU tests **in the image**. None of the files below is in `.github/sensitive-paths`; `halo/kernels/logprobs.py` and `halo/kernels/head_logprobs.py` are, so don't touch them without the user's explicit, informed approval.
5. **Competition tip:** the private copy's `base_commit` is `bbf5821241d16218737b36fe9dba915892a99ee0`; `whitecircle/halo`'s `competition` tip was `d18283633f241412d888c2d9a3c3858698be38bd` on 2026-12-08. Ask the user to run `git fetch halo competition`, then check `git diff bbf5821 FETCH_HEAD -- halo/model_loading/liger halo/models/head_transform.py tests/cpu/model_loading agent-docs/optimization/liger-kernels.md agent-docs/models/inkling2.md AGENTS.md`: if the tip already changed these files, build on the tip's version (tell the user). The deadline in `AGENTS.md` (Dec 10) is outdated: the organizers extended it, don't plan around it.

## The mechanism (read against `bbf5821`)

- Image rows load Inkling-2-Mini as `Inkling2LoopForConditionalGeneration` (transformers 5.24.1 in the image; `modeling_inkling2_loop.py`). Its `forward` runs `self.model(input_ids, pixel_values, image_grid_thw, …, **kwargs)`, then `logits = self.lm_head(hidden).float()`, `logits = self.logit_softcap(logits)` (`tanh(x/30)·30`), then `self.loss_function(...)`. `lm_head` is already `nn.Linear(hidden, unpadded_vocab_size)`, so no vocabulary cut happens in the forward. `accepts_loss_kwargs = False`. The text-only `Inkling2LoopForCausalLM` and Inkling 2's `Inkling2ForCausalLM` / `Inkling2ForConditionalGeneration` (`modeling_inkling2.py`) have the same head. (transformers 5.26.0 has the same code.)
- The OOM allocation is that softcap over a `[tokens, 199,998]` fp32 tensor (`261206_inkling_sft_context`).
- Halo's fused-loss forward is `build_lce_forward` in `halo/model_loading/liger/cross_entropy.py`. It is installed only on classes a `LigerFamilySpec` lists in `causal_lm` (`halo/model_loading/liger/fused_modules.py`, `apply_fused_modules` / `apply_fused_modules_to_model`). **Inkling 2's two specs (`model_types=("inkling2_text", "inkling2")` and `("inkling2_loop_text", "inkling2_loop")` in `halo/model_loading/liger/family_specs.py`) list no `causal_lm`**, so the fused loss is never offered; the run falls back to Liger's plain CE over materialized logits.
- Even if it were listed, `_resolve_fused_scoring` (`cross_entropy.py`) **raises on any head transform with a softcap or a vocabulary cut**, and `_fused_causal_lm_loss` passes `model.lm_head.weight` uncut and no softcap to `LigerForCausalLMLoss`.
- But the kernel supports it: Liger 0.8.4 (Halo's pin, `uv.lock`) has `LigerForCausalLMLoss(..., final_logit_softcapping=None, ...)` → `fixed_fused_linear_cross_entropy` → `F.liger_fused_linear_cross_entropy(..., softcap=...)`. Halo already uses exactly this for Inkling 2 elsewhere: `fused_head_ce_sum` in the same file passes `softcap=transform.softcap` and the cut weight `transform.kept_rows(head.weight, head.bias)` (used by CP's Ulysses wrapper and `head_token_ce_sum`). The SFT forward's refusal is simply older than that support.
- The head transform is declared: `Inkling2HeadTransform` in `halo/models/head_transform.py` (`HF_MODULE_NAMES` lists all four classes; `softcap=text.final_logit_softcapping`, `vocab_size=text.unpadded_vocab_size`).
- The "fused loss forced off under a multimodal wrapper" rule (`dispatch.py`, `_build_liger_config`, `wrapper_head`) applies only when the applier resolved through the **text** sub-config's `model_type`. Inkling 2's specs list the wrapper types (`inkling2`, `inkling2_loop`) themselves, so `wrapper_head` is False and listing the wrapper class in `causal_lm` is reached. `build_lce_forward` hands its extra kwargs (`pixel_values`, `image_grid_thw`, `mm_encoder_outputs`) to `self.model`, and reads `hidden_size` off `lm_head.weight` (already written for composite wrappers).

## The change

### 1. `halo/model_loading/liger/cross_entropy.py`

- `_resolve_fused_scoring`: drop the softcap / vocabulary-cut refusal; keep the `skip_logits` logic and return `(skip_logits, transform)`.
- `_fused_causal_lm_loss`: pass the cut weight and the softcap:
  ```python
  weight, _ = transform.kept_rows(model.lm_head.weight, None)  # bias already refused above
  result = LigerForCausalLMLoss(
      hidden_states=fused_hidden_states,
      lm_head_weight=weight,
      labels=labels,
      shift_labels=shift_labels,
      hidden_size=weight.shape[-1],
      final_logit_softcapping=transform.softcap,
      **kwargs,
  )
  ```
  Check `kwargs` can't already carry `final_logit_softcapping` (it would raise a duplicate keyword).
- **The unfused branch's order** (`build_lce_forward`, the `else:` branch used for eval / `skip_logits=False`): today it does `logits = transform.project(self.lm_head, hidden)` then `.float()` if `fp32_logits`. `project` applies the softcap **before** the cast, while Inkling's own head casts to fp32 first and softcaps in fp32. In bf16 that differs from the native head. Make it cast between the projection and `scale_logits` (e.g. `logits = self.lm_head(transform.scale_hidden(h))`, cut to `vocab_size`, `.float()` if `fp32_logits`, then `transform.scale_logits(logits)`), or give `HeadTransform` a way to do that without duplicating `project`. Nemotron-H (the other `fp32_logits` family) has no softcap or logit scale, so its result is unchanged; Cohere's logit scale has no cast. Keep the existing bit-for-bit test passing.
- Update `build_lce_forward`'s docstring ("a softcap or vocabulary cut is refused" → the softcap runs in the kernel, the cut slices the weight).

### 2. `halo/model_loading/liger/family_specs.py`

Both Inkling 2 specs gain `causal_lm=(...ForCausalLM, ...ForConditionalGeneration)` and `fp32_logits=True` (the heads cast with `.float()`; `test_a_head_casting_its_logits_declares_it` enforces it). Leave `flce_default=False`: the fused loss is opt-in per run (it changes which metrics exist, see below), as for most families. Check `test_every_declared_class_exists` and `test_the_applier_offers_only_the_roles_the_spec_fills` still hold.

Inkling v1 (`inkling_text`, `inkling_mm_model`) is out of scope: its head divides the hidden state by `logits_mup_width_multiplier` (a `hidden_scale`, which `_fused_causal_lm_loss` already folds) and has a different head shape; `test_the_head_check_rejects_inklings_rescaled_head` pins that it declares no `causal_lm`. Don't change it here.

### 3. Tests (CPU, `tests/cpu/model_loading/`)

- `test_liger_head_transform.py`: `test_fused_loss_refuses_a_softcapped_head` and `test_fused_loss_refuses_a_vocabulary_cut` assert the old refusal. Replace them (say so to the user) with tests that the fused loss **equals the family head's own loss** with a softcap (`glm4_moe_lite` with `final_logit_softcapping=30.0`, or Inkling 2) and with a vocabulary cut (the file's monkeypatched `HeadTransform(vocab_size=...)`). The file's `_torch_fused_loss` stand-in (Liger's kernel is Triton-only) must then take `final_logit_softcapping` and apply `tanh(x/c)·c` after the contraction, as the kernel does.
- Add an Inkling-2-Mini case: a tiny `Inkling2LoopForCausalLM` from `tests.common.inkling2.TINY_INKLING2_LOOP_TEXT` (see how `tests/cpu/models/test_inkling2_loop.py` builds it via `tests.common.tiny_models`, incl. `TINY_MOE_VLM_FAMILIES["inkling2_loop"]` for the composite), fused loss vs its native forward's loss, text rows. If a tiny composite with image inputs builds cheaply, cover `Inkling2LoopForConditionalGeneration` with `pixel_values` too; otherwise at least text rows through the wrapper.
- `test_liger_family_coverage.py`: `_declared_head_attributes` allows only `logit_scale` between `lm_head` and the loss, so Inkling 2's `self.logit_softcap` will fail `test_declared_heads_do_nothing_the_fused_loss_would_drop`. Extend the allowed set from the declared transform (a declared softcap allows the head's softcap attribute), without letting an undeclared softcap through. Add `inkling2_loop_text` (and `inkling2_text` if a tiny config exists) to `test_the_fused_head_reproduces_the_family_head_bit_for_bit` (fp32, `skip_logits=False`), which pins the cast-then-softcap order only in bf16: consider a bf16 variant for the softcapped family, comparing `skip_logits=False` logits with the native head's exactly.
- GPU: `tests/gpu/kernels/test_liger_family_kernels.py` has `FUSED_HEAD_FAMILIES` (real Liger kernel vs torch, loss atol 2e-2, gradient cosine > 0.99). Add `inkling2_loop_text` there (registered in `tests/gpu/manifest.py`, 1 GPU, 900 s timeout).

### 4. Docs

- `agent-docs/optimization/liger-kernels.md`: the paragraph "One fused head serves the roster…" says the fused head "refuses … a softcap or a vocabulary cut": rewrite to say the softcap runs in Liger's kernel and the cut slices the weight. The Inkling 2 row of the family table: fused loss opt-in. The "Fused loss under a multimodal wrapper" section lists wrappers resolved through the text config; Inkling 2's wrapper is patched directly, mention only if it reads wrong otherwise.
- `agent-docs/models/inkling2.md` "## LoRA": "The MLP and head stay eager … the head's softcap and vocab cut are the family's declared head transform" → the head can run fused (`liger_kernel_config: {fused_linear_cross_entropy: true}`), with what it saves (the measured numbers from the sweep below). Its Mini memory paragraph ("Past the 49 GiB of weights a row costs about 4.4 GiB per 1,000 tokens…") should gain the fused numbers.
- Run `./scripts/docs/check_links.sh` (bash; may run on the host).

### Metrics note

With the fused loss on, no logits exist, so TRL's `entropy` / `mean_token_accuracy` come from Liger's `token_accuracy` (Halo already handles that for other FLCE families). On this model they were already meaningless under CE (`entropy` 12.21 = ln(199,998) on every step, `mean_token_accuracy` 0; `../261206_inkling_image_sft/README.md`). Report what the logs show; don't fix metrics here unless it is the same root cause.

## Verification

The host is an arm64 Mac; Halo's images are x86 only (local Docker would emulate, too slow), and the host can't import Halo. So everything runs in the image on **Modal**.

### Modal setup (from the earlier experiments)

- Images: `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (H100/H200, also fine for CPU-only jobs) and `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (B200/B300). Our checkout's `base_commit` is Halo 1.3.0 + `competition/`.
- **The image's `/workspace` holds Halo 1.3.0, not our change.** Mount our checkout over it, e.g. `.add_local_dir(REPO / 'halo', '/workspace/halo')`, the same for `tests/`, `scripts/`, `examples/`, `agent-docs/` (as needed), and **first verify** in the container that `python -c "import halo; print(halo.__file__)"` prints `/workspace/halo/__init__.py` (if the image installed Halo non-editable into site-packages, set `PYTHONPATH=/workspace` or install the mounted tree; find out, don't assume). Don't mount `packages/` or `.git`.
- Model weights: Modal Volume **`vtc-halo`** (`modal.Volume.from_name('vtc-halo', create_if_missing=False, version=2)`), mounted at `/mnt/vtc`, with `HF_HOME=/mnt/vtc/hf`, `HF_HUB_OFFLINE=1`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. Filled by `../261206_inkling_image_sft/modal_app.py --prefetch-only`.
- Env used before: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `CUDA_VISIBLE_DEVICES=0`, `HF_DATASETS_CACHE=/tmp/hf_datasets`. Launch: `python scripts/training/sft.py <config>` with `cwd=/workspace`; `.entrypoint([])` on the image.
- Template to copy: `../261206_inkling_sft_context/modal_app.py` (one function per GPU type, spawns in parallel, a GPU-memory sampler thread via `nvidia-smi`, writes `out/<config>.json` + `.log`, dry run via `python modal_app.py`). Run with `uv run --with modal python modal_app.py` (dry run) and `uv run --with modal modal run modal_app.py` from this folder.
- Prices used before (modal.com/pricing, 2026-12-06): H200 $4.99/h, B300 $8.99/h. Re-check before quoting. The 2026-12-06 sweep (6 runs) cost about $2 of GPU time plus start-up.
- **Modal from the Claude Code sandbox:** needs `modal[api-proxy-support]` and read access to certifi's `cacert.pem`; a "Could not connect" error hides the real cause (see the user's memory notes). The earlier GPU apps were launched by the user from their own terminal; ask whether they want to launch, or allow it from the session.

### Steps

1. **CPU job in the image (cents):** one Modal CPU function (hopper image, checkout mounted) that runs, from `/workspace`: `ruff check` and `ruff format --check` on the changed files, `pytest -m cpu tests/cpu/conventions`, `pytest -m cpu tests/cpu/model_loading/test_liger_head_transform.py tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_effective_config.py tests/cpu/models/test_inkling2_loop.py tests/cpu/parallelism/test_cp_fused_head_loss.py`, plus anything else that imports `cross_entropy` / `family_specs` (`grep -rl` them). Return the output.
2. **GPU kernel test (H200, ~15 min cap):** `python tests/gpu/kernels/test_liger_family_kernels.py` with the Inkling 2 entry added.
3. **Length sweep with the fused loss** (the real question). Reuse `../261206_inkling_sft_context/` rows (`data/len*.jsonl`, `data/stats.json`; regenerate with its `build_rows.py` if missing) and configs, adding `liger_kernel_config: {fused_linear_cross_entropy: true}` (cross_entropy then defaults off; see `examples/sft/qwen4_exp/qwen3.8-flash-next-ep8-lora.yaml` for the syntax). Proposed: `len26k` and `len33k` on H200 (26k OOMed before), `len50k`, `len64k` on B300 (64k OOMed before), and longer rows (e.g. 80k, 100k, built by `build_rows.py` targets) on both until OOM. Record peak memory, step time, OOM point.
4. **Loss parity on a real row:** `len19k` on H200 with the fused loss vs the 2026-12-06 CE run of the same config (train loss per step 0.7352, 0.7233, 0.6926; `../261206_inkling_sft_context/out/len19k.log`). Same seed and data, so step-1 loss should agree to bf16 noise (~1e-2); `grad_norm` similar.

Before 2–4: state the runs, GPUs, timeouts and the cost cap to the user and wait for the go-ahead.

## After

- Results table here (row length, GPU, OOM or not, peak MiB, step time, loss), the commands, the checkout's git SHA and dirty flag.
- A decision-log row in `packages/vtc/PLAN.md` (Phase 1.5: the trainable row length per GPU with the fused loss), and the doc numbers in `agent-docs/models/inkling2.md`.
- Tell the user which Halo files changed, for their commit. Training runs on Modal/HF Jobs must mount the checkout (the 1.3.0 image doesn't have the change).

## Progress

### Competition tip (checked 2026-12-09)

`git fetch halo competition` was not run (no local copy of `d182836`). Instead, GitHub's compare API (`/repos/whitecircle/halo/compare/bbf5821...competition`, read-only) showed the tip 55 commits ahead, with none of `halo/model_loading/liger/`, `halo/models/head_transform.py`, the Liger tests or `liger-kernels.md` changed. `agent-docs/models/inkling2.md` changed on the tip only in its vLLM and expert-LoRA sections (server tag `halo:vllm-0.34.0rc1.dev1133`), not the paragraph edited here. Rule changes on the tip: the cutoff moved to Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC); SFT image maps store each image as its source file (no JPEG/WebP re-compression; README "Dec 5, 00:23").

### Halo change (uncommitted, on `work` at `7df814f`)

- `halo/model_loading/liger/cross_entropy.py`: the softcap / vocabulary-cut refusal is gone; `_fused_causal_lm_loss` passes `transform.kept_rows(lm_head.weight)` and `final_logit_softcapping=transform.softcap` to `LigerForCausalLMLoss`. The unfused branch calls `transform.project(lm_head, h, torch.float32 if fp32_logits else None)`.
- `halo/models/head_transform.py`: `HeadTransform.project(head, hidden, dtype=None)` casts the head's output before the logit scale and softcap (chosen over duplicating `project` in the forward). Nemotron-H (`fp32_logits`, no transform) gets the same cast as before; Cohere passes no dtype.
- `halo/model_loading/liger/family_specs.py`: both Inkling 2 specs list `causal_lm=(*ForCausalLM, *ForConditionalGeneration)` and `fp32_logits=True`; `flce_default` stays False (opt-in). Comment above the roster updated (Inkling v1 still excluded).
- Checked while reading (Liger 0.8.4 wheel, transformers 5.26 in the `vtc` venv): `LigerForCausalLMLoss` filters `**kwargs` to `liger_fused_linear_cross_entropy`'s parameters, so the wrapper's `pixel_values` / `image_grid_thw` never reach the kernel; the kernel runs the GEMM in bf16, loads each logit chunk as fp32 and softcaps it (with the tanh chain rule in the backward), as Inkling's head does (`lm_head(h).float()`, then `tanh(x/30)·30`). Halo's own Inkling 2 patches replace no head forward, so the fused forward on the wrapper drops nothing. CP, TP and PP stay refused for Inkling 2 by name; the MTP head path already used `fused_head_ce_sum`.
- Not changed, noted: PP's stage loss (`stage_losses.py`) and `head_token_ce_sum`'s CPU fallback also softcap before their fp32 cast (PP is refused for Inkling 2); the SFT fused forward, like every family's, has no guard against a PEFT tuner on `lm_head` (our LoRA targets attention only).

- `tests/common/goldens/registry_order.json`: the two Inkling 2 entries of `liger family specs` (`causal_lm`, `fp32_logits`), which the golden records as `dataclasses.asdict` (found by CPU run 3).

### Tests

- `tests/cpu/model_loading/test_liger_head_transform.py`: `test_fused_loss_refuses_a_softcapped_head` and `test_fused_loss_refuses_a_vocabulary_cut` replaced. `test_fused_loss_scores_only_the_kept_vocabulary` (glm4_moe_lite with a monkeypatched cut to half the vocabulary: fused and unfused loss equal CE over the native logits' first half, which differs from CE over all of them). `test_minis_fused_loss_is_its_softcapped_heads_loss` (Mini's text class on a text row, its wrapper on a text row and on an image row from `tests.common.composite_rows`): fused loss equals the native forward's loss, and the loss without the softcap differs by more than 10%. `test_minis_unfused_logits_are_its_heads_in_bf16`: the unfused logits equal the native head's bit for bit in bf16, and softcapping before the cast would not. The torch stand-in for Liger's kernel takes `final_logit_softcapping` and caps the fp32 logits.
- The tiny head's init (std 0.02) keeps logits about 0.22 std against a softcap of 30, where a dropped cap barely moves the loss. `tests.common.inkling2.spread_logits_to_the_softcap` redraws `lm_head` at std `softcap/√hidden`. Probe (host, transformers 5.26, tiny Mini in fp32): logits std 30.3, loss 32.50 capped vs 90.37 uncapped; in a bf16 head, capping before the cast moves logits by up to 0.122.
- `tests/cpu/model_loading/test_liger_family_coverage.py`: `HEAD_TRANSFORM_ATTRIBUTES = {"logit_scale": "logit_scale", "softcap": "logit_softcap"}` admits a head attribute only when its transform field is declared; `test_the_head_check_sees_inkling2s_softcap` (anti-vacuity); `inkling2_text` and `inkling2_loop_text` added to the fp32 bit-for-bit subprocess test (with `unpadded_vocab_size = vocab_size`, as labels span the vocabulary).
- `tests/gpu/kernels/test_liger_family_kernels.py`: `inkling2_loop_text` in `FUSED_HEAD_FAMILIES`; `_check_fused_head` builds each family after `apply_family_patches(config, "eager")` (as a Halo load does; Mini's bf16 cast needs its patches) and, for a softcapped family, spreads the head and asserts the uncapped loss is more than `LOSS_ATOL` away. Already registered in `tests/gpu/manifest.py` (1 GPU, 900 s).

### Docs

`agent-docs/optimization/liger-kernels.md` (Inkling 2 row: FLCE on text and image rows; the one-fused-head paragraph; one sentence in "Fused loss under a multimodal wrapper"; Inkling 2 named in "Known issue: metrics on fp32 logits", which is the mechanism behind `entropy` 12.21 / `mean_token_accuracy` 0 in `261206_inkling_image_sft`: Liger's CE writes the gradient into the fp32 logits the metrics then read). `agent-docs/models/inkling2.md` "## LoRA" paragraph. The Mini memory paragraph waits for the sweep's numbers. `./scripts/docs/check_links.sh` passes; the voice scanner's remaining hits on `liger-kernels.md` predate this change.

### Experiment files (this folder, untracked)

- `data/`: `len19k`–`len64k` copied byte for byte from `261206_inkling_sft_context/data` (`len19k.jsonl` sha256 `3abcead8…`, equal to the original); `len79k` (79,991 tokens, 91 images, 30 turns), `len102k` (102,874, 116, 35), `len131k` (131,817, 149, 43) built by `build_rows.py` (copy of 261206's, default targets `80000,100000,128000`, merges into `stats.json`; its source files are this checkout's `halo/**/*.py`, so these rows include the changed files). Command: `cd packages/vtc && HF_HUB_OFFLINE=1 uv run python experiments/261208_halo_flce_inkling2/build_rows.py`.
- `configs/<row>.yaml` from `make_configs.py`: 261206's config plus `liger_kernel_config: {fused_linear_cross_entropy: true}` and `max_length: 140000` (was 70000). Diffed against 261206's `len19k.yaml`: those two changes only.
- `modal_app.py`: modes `cpu` (ruff on the 7 changed Python files, `pytest -m cpu` with xdist on `tests/cpu/conventions`, `tests/cpu/model_loading` and the 30 CPU test files that import a changed module or `tests.common.inkling2`; hopper image, 8 cores, 32 GiB, 45 min), `kernel` (`python tests/gpu/kernels/test_liger_family_kernels.py`, 1× H200, 20 min), `sweep` (9 runs: H200 at 19k, 26k, 33k, 50k, 64k; B300 at 64k, 79k, 102k, 131k; 30 min each). Mounts `halo/`, `tests/`, `agent-docs/` over the image's `/workspace`, sets `PYTHONPATH=/workspace`, and every function first asserts `halo.__file__ == /workspace/halo/__init__.py` and that the mounted Mini spec lists `Inkling2LoopForConditionalGeneration`. Records `git_sha`, `git_dirty`, and a sha256 of the mounted trees' diff in each `out/<name>.json`. Run from `packages/vtc` with the `vtc` venv's Modal (proxy extra): `uv run modal run experiments/261208_halo_flce_inkling2/modal_app.py --mode <mode>`.
- Caps from the dry run (modal.com/pricing 2026-12-09: H200 $0.001386/s, B300 $0.002497/s, CPU $0.00003942/core/s and memory $0.00000666/GiB/s at the non-preemptible rate; GPU runs assume 4 cores and 64 GiB of host): cpu $1.43, kernel $2.36, sweep $39.91 (GPU $30.45).

### Runs approved (2026-12-09)

The user approved CPU checks, then the kernel test, then the sweep, each gated on the previous one passing, and **no B300 runs**: the sweep runs the five H200 rows only (`--only len19k@H200,len26k@H200,len33k@H200,len50k@H200,len64k@H200 --max-runs 5`, cap $17.73). Total cap $21.52. The B300 rows and configs stay in this folder unrun.

### Run log

- 2026-12-09 00:16: `--mode cpu` failed before any Modal call ("Token missing": the sandbox had no Modal credentials). Nothing ran.
- 2026-12-09 00:19, app `ap-Jxg1Kw2I38oFo1goHBcQNC`: every container failed at import (`REPO = EXP.parents[3]` raised `IndexError` in the container, where the module is `/root/modal_app.py`), and Modal retried startup about 13 times. Stopped by hand (`modal app stop --yes`); no test ran, no GPU. The app also registered `train_b300`, whose Blackwell image was built though never called. Fixed: `REPO` is read only when `modal.is_local()`; the B300 function, its sweep entries and price are removed; the sweep image mounts only the five H200 rows and configs.
- 2026-12-09, CPU run 2 (app `ap-m0pLHv3VqDPVUZv6WmsJNw`, only `halo/`, `tests/`, `agent-docs/` mounted): ruff check passed, ruff format flagged two over-long lines in my test files (fixed); pytest 108 failed, 57 errors, 2,685 passed. None in a path the change touches; my tests passed. Causes: Modal's `net.ipv4.ip_local_port_range` starts at 16000, below `tests/common/ports.py`'s pool floor (20000), so every multi-rank gloo test raised before starting (77); the image's `/workspace` is a trimmed tree without `human-docs/`, `jinja-templates/`, `.github/`, `docker/` and some `examples/`. Fixed in `modal_app.py`: every top-level entry of the checkout is mounted except `.git`, `packages`, `competition_docs`, `.claude`, `.agents`, `.env.example` and caches (the dry run fails on an unlisted entry), and the CPU job runs `sysctl -w net.ipv4.ip_local_port_range="32768 60999"` before pytest, with `ports_shim.py` (a pytest plugin setting the helper's floor to 32768) as the fallback.
- 2026-12-09, CPU run 3 (whole checkout mounted; `out/cpu.run2.log`): `sysctl` worked (floor 32768, shim not loaded). ruff check and format passed on the 7 files. pytest **9 failed, 2,828 passed, 93 skipped** in 14:03. Mine: `test_registry_order` (the golden `tests/common/goldens/registry_order.json` records `dataclasses.asdict` of every Liger spec, so the two Inkling 2 specs' `causal_lm` / `fp32_logits` changed it); updated those two entries, checked that the file round-trips through the regenerator's `json.dumps(indent=1)`. Environmental: `test_references_resolve` (expects `.env.example`, not mounted), `test_host_peak_rss` (`/proc/self/clear_refs` not writable in Modal's sandbox), 5× `test_gloo_harness` (expect torchrun's 1 OMP thread per rank, see 8). Unrelated to the change: `test_ep_grad_scoring[gpt_oss]` asserts a gradient cosine `> 0.9999` and got 0.9999 (GptOss EP routing; no Liger or head path).
- 2026-12-09, CPU run 4 (final code, golden updated; `out/cpu.json`, `out/cpu.log`; `git_sha` 7df814f, dirty, mounted-diff sha256 `4d1f30da068e…`): ruff check and format pass; pytest **8 failed, 2,831 passed, 91 skipped** in 20:01. `test_registry_order` passes. The 8: the 7 environmental ones above, and `test_ep_grad_scoring[gpt_oss]` again at cosine 0.9999 (`self_attn.k_proj.bias`), so deterministic here. By reading the code (no baseline run): that test applies no Liger kernel, and the one changed function it can reach, `HeadTransform.project` through the PP-equivalence helper, runs the same operations with `dtype=None`. CPU spend over runs 2–4: about 41 container-minutes at 8 cores and 32 GiB, about $1.3 at the non-preemptible rates (estimate from wall times, not Modal's bill).
- 2026-12-09, kernel test (`out/kernel.json`, `out/kernel.log`; 1× H200, hopper-1.3.0, checkout mounted): `python tests/gpu/kernels/test_liger_family_kernels.py` passed all 36 checks (`"status": "pass"`). `fused_head[inkling2_loop_text]` (bf16, real Liger kernel vs the native head): loss 30.0827 under the softcap vs 89.2848 without (the cap binds), fused 30.082666 vs native 30.082668 (Δ 1.91e-06, tolerance 2e-2), worst gradient cosine 0.99997 over 225 tensors (`model.layers.5.self_attn.sink_proj.weight`; threshold 0.99). The other fused heads, built after `apply_family_patches` now: cohere2_moe Δ 4.77e-07, glm4_moe_lite Δ 4.77e-07, nemotron_h Δ 0, worst cosines 0.99999.
- 2026-12-09, sweep (`out/<row>@H200.json|log`; 5× H200, hopper-1.3.0, checkout mounted, configs from `make_configs.py`; command `uv run modal run experiments/261208_halo_flce_inkling2/modal_app.py --mode sweep --only len19k@H200,len26k@H200,len33k@H200,len50k@H200,len64k@H200 --max-runs 5`). In every run the applier logged `FusedLinearCrossEntropy(Inkling2LoopForCausalLM, Inkling2LoopForConditionalGeneration)` and no `entropy` metric appeared.

## Results (H200, fused loss on, exploratory)

| Row | Tokens | Result | nvidia-smi peak (MiB of 143,771) | Step 1 / steps 2–3 | Train loss per step | `mean_token_accuracy` | Trained tokens per step |
|---|---|---|---|---|---|---|---|
| `len19k` | 19,155 | 3/3 steps | 107,578 | 45.6 s / about 10 s, 9 s | 0.6591, 0.6558, 0.6367 | 0.8947, 0.8968, 0.8989 | 475 |
| `len26k` | 26,272 | 3/3 steps | 128,548 | 78.5 s / about 14 s, 13 s | 0.4916, 0.4935, 0.4809 | 0.9226 ×3 | 646 |
| `len33k` | 33,352 | **out of memory** in step 1 | 142,746 | — | — | — | — |
| `len50k` | 50,048 | **out of memory** in step 1 | 142,962 | — | — | — | — |
| `len64k` | 64,723 | **out of memory** in step 1 | 142,470 | — | — | — | — |

- Step times from the tqdm lines (step 1 includes warm-up). Wall per container 107–169 s; sum 632.8 s of H200 (about $0.88 GPU at $0.001386/s, not Modal's bill).
- **H200 limit moved from 19,155–26,272 (CE, `261206_inkling_sft_context`) to 26,272–33,352 tokens.** The OOMs are no longer the logits: at 33k the failing allocation is 1.15 GiB in `Inkling2LoopSoftcap.forward` (`modeling_inkling2_loop.py` line 757) called from Halo's EP layer `_glu_combine` (`halo/distributed/expert_parallel/moe_layer/compute.py`), the experts' softcapped SwiGLU in fp32 (about 37 KB per token = 8 experts × 1,152 fp32); 1.72 GiB at 50k, 2.22 GiB at 64k, same site. PyTorch held 138.44 GiB of 139.81 at the 33k failure.
- At 19k the peak is 107,578 MiB against 135,918 MiB in the 2026-12-06 CE run (28,340 MiB lower), but see the next point: the two runs are not the same Halo.
- **The loss check against the 2026-12-06 CE run is confounded.** That run used the image's Halo 1.3.0; this one mounts the checkout (`bbf5821` + this change), which carries commit `1d8cb56b` (fix for #355: a VLM row's string content stays a string up to the chat template, where 1.3.0 wrapped it in a text part). The same `len19k` row trains 199 tokens per step under 1.3.0 and 475 here (`num_unmasked_output_tokens_seen`); the logged first row shows the system message as a parts list under 1.3.0 and as a string here, the assistant turns identical. 475 is about six turns of reasoning plus tool call; 199 about the tool calls alone (an inference from the row's shape, not checked token by token). So the loss values (0.7352 vs 0.6591 at step 1) are over different tokens. A same-code CE run of `len19k` is needed for the loss and memory comparison.
- `mean_token_accuracy` is meaningful under the fused loss (0.89–0.92 here), where the CE runs logged 0 (Liger's CE writes into Inkling's fp32 logits before the metric reads them).

### Same-Halo CE baseline (`out/len19k_ce@H200.json|log`)

`len19k` with the fused loss off (`configs/len19k_ce.yaml`: `len19k.yaml` minus the `liger_kernel_config` block), same checkout, same H200 image; command `... --mode sweep --only len19k_ce@H200 --max-runs 1`. Wall 122.3 s.

| `len19k`, H200 | CE (this checkout) | Fused (this checkout) |
|---|---|---|
| Train loss per step | 0.6591, 0.655, 0.6258 | 0.6591, 0.6558, 0.6367 |
| grad_norm per step | 1.289, 0.5928, 0.4886 | 1.308, 4.309, 0.5918 |
| Trained tokens per step | 475 | 475 |
| nvidia-smi peak (MiB of 143,771) | 135,878 | 107,578 |
| Step 1 / steps 2–3 | 45.0 s / about 9 s, 10 s | 45.6 s / about 10 s, 9 s |
| `entropy`, `mean_token_accuracy` | 12.21, 0 (every step) | not logged, 0.8947–0.8989 |

- Step 1 starts from the same weights and tokens: the loss agrees to four digits and `grad_norm` within 1.5%. From step 2 the runs train different weights; step 2's `grad_norm` differs 7× (4.309 vs 0.5928) while its loss agrees to 0.0008. Three steps cannot tell a gradient difference from Adam's first step (about `lr·sign(g)` per element) amplifying bf16 differences on near-zero LoRA gradients; the GPU kernel test's whole-model gradient cosine 0.99997 on tiny Mini favours the second, but that is not shown here. A longer A/B (tens of steps, both losses over the same rows) would settle it.
- Same code, same row: the fused loss lowers the 19k peak by 28,300 MiB and leaves step time unchanged.
- CE on this checkout logs `entropy` 12.21 and `mean_token_accuracy` 0 too, so the metric problem is not the 1.3.0 image's.

## Conclusion

On one H200, Halo with the fused loss trains Inkling-2-Mini LoRA image rows of at least 26,272 tokens (33,352 runs out of memory), where CE stops between 19,155 and 26,272; at 19k it holds 28,300 MiB less at the same step time. The next limit is the experts' fp32 softcapped SwiGLU activations, not the head. Our SFT rows reach 34,447 tokens (resolved trajectories), so H200 still can't take the longest ones; B300 was not measured with the fused loss (the user's call), and took 50,048-token rows under CE already. Separately: the 1.3.0 image's Halo trains 199 tokens per step on the `len19k` row where this checkout's (with fix #355) trains 475, so SFT runs should use the checkout's Halo (mounted), and which tokens each trains should be checked before Phase 6.
