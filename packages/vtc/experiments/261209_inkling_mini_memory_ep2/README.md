# 261209 Inkling-2-Mini SFT: where the per-token memory goes, and EP2 over frozen experts (handoff plan)

**Status (2026-12-09): done (H200 only); follow-up done, see [Follow-up results](#follow-up-results-batch-e-the-ep2-run-gpu-and-cpu-tests).** Steps 1 and 2 ran; a Halo change (the message read recomputed in the backward, uncommitted) moves the one-H200 limit from 26,272–33,352 to 41,726–50,048 tokens at unchanged speed; a compiled-GLU prototype adds 6–7% speed and 0.24 MiB/token but needs the user's approval for sensitive paths. See [Conclusion](#conclusion). Written 2026-12-09 as a handoff for a Claude session started from the repo root (`/Users/marcin.mazur/repos/whitecircle/halo-private`). Update this README as you go: it is the only tracked file in this folder.

## Question

`../261208_halo_flce_inkling2/` made Halo's fused linear cross-entropy work for Inkling 2. One H200 now trains Inkling-2-Mini LoRA image rows of 26,272 tokens, and 33,352 runs out of memory. Our SFT rows are longer: 34,447 tokens on resolved trajectories, 41,422 on all of them, and up to 64k in the W = 8 rest20 set (`PLAN.md`, 2026-12-09 rows). Two questions:

1. **What fills the per-token memory?** A CUDA memory snapshot at two row lengths answers it. It decides whether any one-GPU lever is worth trying at all.
2. **Does EP2 over frozen quantized experts raise the per-GPU limit?** This runs on 2× H200 and is already supported by Halo for Mini, but has never been measured. If so, by how much, and at what step time?

## Decisions the user already made (2026-12-09)

- **No B300 runs for now.** No B300 Modal function may even exist in the app: `modal run` registers every function and builds its image.
- **Speed matters as much as memory.** The budget is limited, so a lever that buys context with a large slowdown is out. Activation offloading was rejected on this ground. Report step time and tokens/s/GPU next to every memory number.
- **Context parallelism is overkill for now.** Don't start it.
- **Money:** every Modal run needs the user's explicit go-ahead first, stating its scope (runs × GPUs × timeout) and a cost cap. Write the app with a dry-run mode that prints the plan and the cap without calling Modal.

## Before you start

1. Read in full the repo-root `AGENTS.md`, the repo-root `CLAUDE.md` and `packages/vtc/CLAUDE.md`. Git stays read-only: the user handles commits.
2. **The Halo fused-loss change from 261208 is uncommitted on `work`** (10 files, listed in 261208's README, section "Halo change"). Check `git status`. Every run here needs it, so mount the checkout. If the user has committed it by now, note the SHA.
3. Read `../261208_halo_flce_inkling2/README.md`, at least Progress, Run log, Results and Conclusion. Its run log holds the Modal lessons this plan relies on.
4. Competition: the tip's cutoff is Dec 13, 11:59 PM PT (`AGENTS.md` on the `competition` tip). Nothing here is a submission.

## What 261208 measured (H200, Halo checkout mounted, exploratory)

| Row (tokens) | Loss | Result | nvidia-smi peak (MiB of 143,771) | Steps 2–3 |
|---|---|---|---|---|
| 19,155 | CE | trains | 135,878 | about 9–10 s |
| 19,155 | fused | trains | 107,578 | about 10 s, 9 s |
| 26,272 | fused | trains | 128,548 | about 14 s, 13 s |
| 33,352 | fused | out of memory: 1.15 GiB in `Inkling2LoopSoftcap.forward` (the experts' fp32 softcapped SwiGLU), via Halo's EP layer `_glu_combine` | — | — |

**Computed from the two fused points, not measured:**
- Memory is about 51,100 MiB fixed plus 2.95 MiB per token, which runs out at about 31.4k tokens on an H200.
- Mini's config (`text_config`): hidden 2304, 24 layers, 128 routed experts, top-8, expert width 1152, 24 query and 8 KV heads, head_dim 128, blocks of 6 layers, vocabulary 201,024. Look up the loop's span and passes in the release config yourself.
- Routed experts come to 3 × 2304 × 1152 × 128 × 24 ≈ 24.5B parameters, about 46,600 MiB in bf16. That is nearly all of the fixed part.
- As frozen banks (NVFP4 at about 4.5 bits on layers 0–19, MXFP8 at about 8.25 bits on 20–23) they take about 15.7 GB, so about 7,500 MiB per rank at EP2.
- **EP2 should therefore free about 39,000 MiB per rank, about 13k more tokens: roughly 44k per H200**, if the per-token cost stays at 2.95 MiB. DeepEP's buffers and the banks' per-GEMM dequantization take some of that back.
- A hypothesis for the snapshot to confirm or refute (unchecked): the saved per-layer inputs (Mini's fp32 residual stream and block states across about 48 layer calls with the loop) explain under a third of the 2.95 MiB. The rest would be one layer's recompute and backward (fp32 expert GLU over 8 experts, relative-attention logits).

## Step 1: memory snapshot (1× H200 per run)

**Runs:** 261208's fused `len19k` and `len26k` configs (from its `make_configs.py`), plus:

```yaml
enable_torch_profiler: true
profiler_record_memory_snapshot: true
profiler_wait: 0
profiler_warmup: 0
profiler_active: 1
profiler_output_dir: /mnt/vtc/profiling/261209/<row>
enable_efficiency_metrics: true
```

- **Why `0/0/1`:** `TorchProfilerCallback.on_step_end` (`halo/callbacks/torch_profiler.py`) starts the CUDA memory history at the end of step `wait + warmup` (0-based) and dumps it at the end of step `wait + warmup + active`. So it records step 2 of 3, a steady-state step on the same row. The `profiler_*` keys are refused off their defaults unless `enable_torch_profiler` is on.
- **No timings from these runs:** the history records a stack per allocation, so step time here doesn't count. The torch.profiler Chrome trace for the active step comes along and may be large; don't commit it.
- **Check the buffer:** Halo's history keeps 100,000 events (`_MEMORY_HISTORY_MAX_ENTRIES`, `halo/diagnostics/profiling.py`). If `len(snapshot['device_traces'][0])` is 100,000, the step overflowed and its earliest events are gone. The fallback is an experiment-side launcher: replace `halo.callbacks.torch_profiler.start_memory_history` with one that passes a larger `max_entries`, then run `scripts/training/sft.py` through `runpy`. That needs no Halo change.
- **Getting the files out:** the profiler writes to the `vtc-halo` volume (v2). Call `volume.commit()` in the function after training, then `uv run modal volume get vtc-halo profiling/261209 experiments/261209_inkling_mini_memory_ep2/out/profiling` from `packages/vtc`.
- **Analysis:**
  - The user can drag a `.pickle` onto <https://pytorch.org/memory_viz>.
  - For the README, write the attribution with the `vtc` venv's torch (2.15). Its `python -m torch.cuda._memory_viz --help` lists the CLI. Or replay `device_traces[0]` (alloc/free events, each with size and frames) to find the peak, then group the live bytes by their first frame in `transformers` or `halo`.
  - Deliverable, one table: category × MiB at 19k × MiB at 26k × MiB per token. Categories: weights, LoRA and optimizer state, saved layer inputs, the recomputed layer's transients (expert GLU, attention), vision tower, head (should be about 0 now), and reserved minus allocated.
- **Cap:** 2 runs × 1 H200 × 30 min, about $7.09 at 261208's rates with its host assumption (4 cores, 64 GiB). 261208's runs of these rows took about 2–3 minutes each.

## Step 2: EP2 over frozen quantized experts (2× H200 per run)

**Config:** 261208's fused config plus `expert_parallel_size: 2`, `frozen_quantized_experts: true` and `enable_efficiency_metrics: true`. Launch with `torchrun --nproc_per_node=2 scripts/training/sft.py <config>` in `/workspace`, on Modal with `gpu='H200:2'` and the hopper image.

**Requirements** ([Frozen expert banks](../../../../agent-docs/optimization/low-precision-moe-kernels.md#frozen-expert-banks)) and how this config meets them:
- `expert_parallel_size` ≥ 2 and `expert_tensor_parallel_size: 1`: set and default.
- `ep_lazy_loading: true` and `merge_expert_lora_on_save: false`: both defaults.
- `use_peft` with a target outside the routed experts: our targets are attention.
- `lowp_precision` bf16 or unset: unset.
- The single-domain EP rule allows `ep_size == 2`.
- `examples/grpo/environmental/inkling2/vllm/inkling2-small-exam-qa-attention-lora-ep2.yaml` is the nearest existing recipe (Small, GRPO).

**Each GPU still trains its own row.** Two ranks form one data-parallel EP group, so a step trains 2 rows. The rows are identical copies, so the expert load splits evenly. The files hold 3 copies and `max_steps: 3` takes 6 rows, so check the loader repeats and doesn't stop early.

**Not verified anywhere (the reason for a gate run):**
- Frozen banks on Hopper. The dequantization is Triton, and the docs show measurements on B300 only.
- Image rows under EP for Inkling 2. They aren't refused (only Muse Spark refuses them) but have never run.
- Mini's packed-expert lazy load at release size. Only the tiny layouts are tested (`tests/cpu/parallelism/test_lazy_load_inkling2_frozen.py`).
- DeepEP between two GPUs inside a Modal container.

**Runs:**
- **2a (gate):** `len26k` at EP2. Check that it loads, trains 3 steps, and logs `FusedLinearCrossEntropy(` and `frozen`/bank lines.
  - Step-1 loss: compare with EP1 fused 0.4916. EP1's bf16 experts are the dequantized banks, so it should agree to about bf16 noise.
  - Per-rank `peak_allocated_gb`.
  - Speed: step time and `tokens_per_second` per GPU against EP1 fused at 26k (steps 2–3 about 14 s and 13 s per row on one GPU).
- **2b (only if 2a passes):** `len33k`, a row of about 41k (build it with 261208's `build_rows.py`, target 40000), and `len50k`, in parallel.
- **Cap:** each run is 2 GPUs × 30 min, about $7.09. 2a alone is $7.09; 2b's three runs come to $21.27.
- **Speed is part of the result:** EP2 adds dispatch and combine traffic plus a dequantization per expert GEMM. If its tokens/s/GPU is clearly below EP1's at the same row, put that next to the memory gain for the user to weigh. Don't call it a win on memory alone.

## Modal app

Copy `../261208_halo_flce_inkling2/modal_app.py` and `ports_shim.py`. They're untracked, so check they're still on disk; if not, rebuild them from 261208's README. Keep their lessons:
- Mount every top-level entry of the checkout except `UNMOUNTED`. The image's `/workspace` is a trimmed 1.3.0 tree.
- Compute `REPO` only under `modal.is_local()`, since the container imports the app from `/root`.
- Each function first checks that Python imports `/workspace/halo`.
- Record `git_sha`, `git_dirty` and a hash of the mounted diff.
- `sysctl` the port range before CPU tests. Mount only the rows a run uses.

Changes for this experiment:
- One `gpu='H200'` function for step 1, which commits the volume after training.
- One `gpu='H200:2'` function that runs `torchrun --nproc_per_node=2` for step 2.
- No B300 function.
- `nvidia-smi` sampling must take the max per GPU across both GPUs.

Launch from `packages/vtc` with the `vtc` venv's Modal (1.7.0, with the proxy extra): `uv run modal run experiments/261209_inkling_mini_memory_ep2/modal_app.py ...`. Commands need `allowed_domains: ["api.modal.com", "api.modal2.com"]`; the session can read the Modal credentials (the user set that up on 2026-12-09). The model comes from the Modal Volume `vtc-halo` (`HF_HOME=/mnt/vtc/hf`, `HF_HUB_OFFLINE=1`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`). Prices on modal.com/pricing, 2026-12-09:
- H200: $0.001386/s.
- CPU: $0.00003942 per core-second at the non-preemptible rate.
- Memory: $0.00000666 per GiB-second at the non-preemptible rate.

Copy the rows from `../261208_halo_flce_inkling2/data/` (`len19k`, `len26k`, `len33k`, `len50k` and `stats.json`); they're untracked too.

## Progress

### Setup (2026-12-09)

- **Halo:** the 261208 fused-loss change is committed: `7b08742d` ("fused lce for inkling mini 2", the 10 files plus 261208's README), which is `HEAD` on `work`. The mounted trees are clean against it (`git status` lists changes only under `packages/`, which isn't mounted).
- **Files (this folder, untracked):**
  - `data/len19k`, `len26k`, `len33k`, `len50k`: copied from 261208 (`len26k.jsonl` sha256 `5b826ca7…`, equal to the original).
  - `data/len41k.jsonl`: 41,726 tokens, 48 images, 16 assistant turns. Built by `build_rows.py` (261208's, `--targets` default changed to `40000`): `cd packages/vtc && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run python experiments/261209_inkling_mini_memory_ep2/build_rows.py`. Its source pages come from the checkout's `halo/**/*.py` at `7b08742d`.
  - `make_configs.py`: writes `configs/<run>.yaml` from 261208's fused template (copied into the script unchanged) plus one block per run kind. Diffed against 261208's `len26k.yaml`, the only changes are `output_dir`, the added block and, for `ep1_`/`ep2_`, `max_steps: 5`.
  - `launch.py`: runs `scripts/training/sft.py` through `runpy` with four experiment-side patches (see Deviations).
  - `modal_app.py`: functions `train_h200` (1× H200, commits the volume, then reads the snapshot's event count) and `train_h200x2` (`gpu='H200:2'`, `torchrun --nproc_per_node=2`), hopper-1.3.0 image, the checkout mounted as in 261208, `nvidia-smi` peak per GPU index, `nvidia-smi topo -m` in each log. No B300 function. No `ports_shim.py`: there's no CPU test job here.
- **Modal from the session:** `modal volume ls vtc-halo` works (cacert readable, credentials present); `hf/hub/models--thinkingmachines--Inkling-2-Mini` is on the volume.

### Deviations from the plan above, and why

- **The launcher runs from the start**, not only as the fallback. Two reasons:
  - With `0/0/1`, `TorchProfilerCallback`'s torch.profiler window is the **warm-up step** (step 1). Halo builds it with CPU ops, shapes, stacks and memory profiling on, and `export_profiler_artifacts` then writes a Chrome trace, stack files and an HTML memory timeline. That happens synchronously between step 1 and the recorded step 2, and the timeline export is slow on large traces.
  - 100,000 events may not hold one step.

  So `launch.py` patches (experiment-side only): (1) the history keeps 1,000,000 events (the same `start_memory_history` call, larger `max_entries`); (2) the callback is built with `cpu_activity`, `record_shapes`, `profile_memory`, `with_stack` and `export_memory_timeline` off, which leaves the memory history untouched; (3) where the history starts, rank 0 writes `inventory-rank00.json`, the resident bytes by parameter/buffer/optimizer-state name pattern plus allocator and driver counters, because allocations made before the history carry no stack in the snapshot; (4) each rank prints `[vtc-mem] rankNN step=S max_allocated_mib=… max_reserved_mib=… device_used_mib=…` at every step end, since `EfficiencyCallback` resets the peak at step begin and logs from rank 0 only.
- **Speed baseline.** `EfficiencyCallback` skips 2 warm-up steps, so at `max_steps: 3` it times step 3 alone. In the snapshot runs, step 3's time also contains the snapshot dump (the profiler's `on_step_end` runs after the efficiency mark). 261208's EP1 times are tqdm's whole seconds. So the `ep2_` runs take `max_steps: 5` (3 timed steps), and `ep1_len26k` (1× H200, same config without EP, 5 steps, no profiler) is the like-for-like EP1 baseline.
- **The expert load need not split evenly at EP2.** Identical rows make both ranks send the same tokens, but how many go to rank 0's experts (0–63) vs rank 1's (64–127) is the router's choice. So the two ranks' peaks can differ; both are recorded.
- **Expected speed cost to look for:** Mini's down-projection banks have input width 1152, not a multiple of `FUSED_DEQUANT_BLOCK` (256, `halo/kernels/lowp/dequant_triton.py`), so they take the eager dequantization (one warning per format and `K`). Gate/up (`K` = 2304 = 9 × 256) takes the fused Triton kernel. The docs' B300 figure for a 16-expert `[4608, 4608]` NVFP4 bank is 0.69 ms fused vs 11.2 ms eager, and Mini runs 48 layer calls, each dequantizing in the forward, the recompute and the backward.

### Runs approved (2026-12-09)

- **Batch A:** `snap_len19k`, `snap_len26k`, `ep1_len26k` (1× H200 each) and `ep2_len26k` (the gate, 2× H200), in parallel.
- **Batch B, pre-approved if the gate trains** (5 steps, fused loss and frozen banks in the log), run even if EP2 is slower per GPU: `ep2_len33k`, `ep2_len41k`, `ep2_len50k`.
- **Up to $20 more** for validating an optimization found here (prototype runs, an in-image CPU test job). Changes under `.github/sensitive-paths` (`halo/distributed/**`, `halo/kernels/fused_glu.py`, `halo/models/moe/**`, …) still need the user's informed approval: there I prototype experiment-side only.
- The user asked to keep the caps low and to watch the jobs. Timeouts went from 30 min to 15 (1-GPU function) and 20 (2-GPU function), and the container kills the training process after 8 min without a log line. Caps from the dry run: batch A $10.05 (GPU $7.07), batch B $14.18 (GPU $9.98).

### Run log

All runs: hopper-1.3.0 image, the checkout mounted, records in `out/<run>.json|log`. Records say `git_sha` `a1fdd1a7` (the user's newer commit, which changed only `packages/` and `competition_docs/`, neither mounted), so the mounted Halo is `7b08742d`'s; `git_dirty: false`, mounted-diff sha256 `e3b0c442…` (empty) for batches A and B.

- **Batch A** (app `ap-pGbsBVaPkJZoXhygatDdLm`): `uv run modal run experiments/261209_inkling_mini_memory_ep2/modal_app.py --only snap_len19k,snap_len26k,ep1_len26k,ep2_len26k --max-runs 4`. All 4 returned 0. Wall: 145.2, 158.9, 164.0 s (1 GPU) and 191.2 s (2 GPUs).
- **Batch B** (pre-approved once the gate trained): `--only ep2_len33k,ep2_len41k,ep2_len50k --max-runs 3`. 33k trained (229.4 s). 41k and 50k ran out of memory in step 1 on both ranks (160.3 s, 144.8 s).
- Snapshots: `uv run modal volume get vtc-halo profiling/261209 experiments/261209_inkling_mini_memory_ep2/out/profiling`, then `analyze_snapshot.py out/profiling/261209/<run>`. `nvidia-smi topo -m` fails inside Modal's containers ("Unknown Error"), which is harmless.
- Spend for batches A and B from the wall times: about 1,920 GPU-seconds, about $2.7 of GPU at $0.001386/s plus host and start-up (an estimate, not Modal's bill).
- **CPU job** (`--only cpu`, 8 cores, 32 GiB): the message-read change in the image; results under "CPU tests in the image". It ran with `HF_HUB_OFFLINE=1` (image-wide then), fixed afterwards; rerun of the affected files as `--only cpurerun`.
- **Batch C** (`--only msg_len26k,msg_len33k,msg_len41k,msg_len50k,msgsnap_len26k --max-runs 5`): the message-read change, 1× H200 each. Wall 158.6, 185.3, 219.2, 138.1 (out of memory), 169.7 s.
- **Batch D** (`--only glu_len26k,glu_len41k,glu_len50k --max-runs 3`): the compiled-GLU prototype on top. Wall 188.5, 236.5, 144.5 s (out of memory).
- **GLU check** (`--only glucheck`): `glu_check.py`, 1× H200.
- Approved budget: batches A + B (caps $10.05 + $14.18) and up to $20 for optimization work, of which the caps of the CPU job, batch C, batch D, the GLU check and the CPU rerun come to $18.32. **Spend from the wall times: about 3,450 H200-seconds (about $4.8) plus start-up and the CPU jobs, about $6–7 in all (an estimate, not Modal's bill).**

## Results: step 1, where the memory goes (EP1, one H200)

The history held 133,130 events at 19k and 136,997 at 26k. **Halo's 100,000-event default would have dropped the start of the step.** The peak falls in a layer's recompute, inside the expert GLU's softcap (`Inkling2LoopSoftcap.forward` ← `_glu_combine` ← `CheckpointFunction.backward`). `analyze_snapshot.py` replays `device_traces[0]` from the dump's live blocks back to the window's start, then forward to the peak, and groups what is live there by phase and allocation site. `test_analyze_snapshot.py` checks the replay on a hand-built trace (run as `uv run --project ../.. python -c "import test_analyze_snapshot as t; t.test_peak_live_set_by_phase()"` from this folder: pytest's collection walks into directories the sandbox denies).

| Live at the peak of step 2 | MiB at 19,155 | MiB at 26,272 | MiB per token |
|---|---|---|---|
| Resident before the step (weights, LoRA, Adam state; no stack) | 50,442 | 50,442 | 0 |
| — of which, per the inventory: parameters other than below | 47,958 | 47,958 | |
| — embedding and head | 1,767 | 1,767 | |
| — vision tower | 607 | 607 | |
| — LoRA parameters / Adam state | 15 / 29 | 15 / 29 | |
| **Forward allocations kept for the backward** | **37,142** | **50,942** | **1.94** |
| — message read, `_message_attention_residual_forward` (24 calls) | 24,258 | 33,271 | 1.27 |
| — message read's norm (transformers `Inkling2LoopUnweightedRMSNorm`, 24 calls) | 8,081 | 11,088 | 0.42 |
| — layer inputs, block states and the rest | 4,803 | 6,583 | 0.25 |
| **One layer's recompute (the transients at the peak)** | **18,105** | **24,831** | **0.95** |
| — expert GLU and the rest of the transformers layer forward | 10,588 | 14,523 | 0.55 |
| — block attention residual, message gates, permute, grouped GEMM, attention | 7,517 | 10,308 | 0.39 |
| Other (batch on device, autograd engine) | ~674 | ~926 | 0.04 |
| **Peak allocated** | **106,365** | **127,143** | **2.92** |
| Reserved minus allocated at the step peak (`[vtc-mem]`) | 473 | 505 | |
| nvidia-smi peak | 107,612 | 128,422 | |

- **The plan's hypothesis is refuted.** The forward state kept for the backward is two thirds of the per-token cost, not under a third. Most of it is not layer inputs.
- **Mechanism.** In passes 2 and 3, transformers' `Inkling2LoopTextModel.forward` computes each looped layer's messages *outside* the layer's checkpoint: `messages = self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)`, then `decoder_layer(hidden_states, block_states, messages, ...)`. So autograd keeps the read's fp32 intermediates for all 24 later-pass calls (12 looped layers × 2 passes) until the backward:
  - the stacked states `[T, 2, 2304]` before the norm (18,432 B/token, transformers line 75 in 5.24);
  - the stacked states after it (18,432 B/token, Halo line 84);
  - the messages `[T, 4, 2304]` fp32 (36,864 B/token, Halo line 90), which the layer's reentrant checkpoint also saves as an input.

  That is 73,728 B/token per call, 1.69 MiB/token in all. The stacked states are the same for all 12 layers of a pass; only the queries differ.
- The per-token cost is linear: 2.92 MiB/token from 19k to 26k, with an intercept of 50,437 MiB, which is the resident 50,442. So every byte above the weights scales with the row.

## Results: step 2, EP2 over frozen quantized experts (2× H200)

The gate passes. The run loads ("frozen_quantized_experts: 24 expert containers keep the release's packed layout"), DeepEP comes up over NVLink (`ElasticBuffer`, intranode, Gin disabled, `num_max_tokens_per_rank=39680` at 26k), the fused loss applies, and 5 steps train. Image rows under EP train on Mini. The down projection's banks (`K` = 1152) dequantize on the eager path for both NVFP4 and MXFP8, as the log's warnings confirm.

| Row | Run | Result | Peak allocated per rank (MiB, max over steps) | Resident per rank | nvidia-smi peak per GPU | Steps 3–5 (s) | tokens/s/GPU |
|---|---|---|---|---|---|---|---|
| 26,272 | `ep1_len26k` (1 GPU) | 5/5 | 127,143 | 50,905 | 128,488 | 12.88, 12.88, 13.84 | 1,990 (avg of 3) |
| 26,272 | `ep2_len26k` | 5/5 | 106,406 / 106,657 | 9,865 | 112,414 / 112,554 | 14.80, 14.82, 14.81 | 1,774 |
| 33,352 | `ep2_len33k` | 5/5 | 131,650 / 131,851 | 9,988 | 139,726 / 139,646 | 19.16, 19.11, 19.10 | 1,744 |
| 41,726 | `ep2_len41k` | out of memory in step 1, both ranks (tried 1.79 GiB, 135.19 GiB allocated) | — | — | 141,452 / 141,492 | — | — |
| 50,048 | `ep2_len50k` | out of memory in step 1, both ranks (tried 1.96 GiB, 135.91 GiB allocated) | — | — | 142,956 / 142,180 | — | — |

- **Memory.** EP2 frees 41,040 MiB of resident weights per rank (50,905 → 9,865), but its per-token cost is higher: 3.56 MiB/token between 26k and 33k (25,194 MiB over 7,080 tokens), against EP1's 2.92. So the per-GPU limit moves from 26,272–33,352 (EP1) to **33,352–41,726**, not to the plan's ~44k. Where the extra 0.64 MiB/token goes is not measured (no EP2 snapshot was taken).
- **Speed.** At 26k EP2 runs **1,774 tokens/s/GPU against EP1's 1,990, 10.9% slower**. Candidates, not measured: the dispatch and combine, the per-GEMM dequantization (the down projection's on the eager path), and `expandable_segments`.
- **Loss.** Step 1 0.4937 (EP2, mean of two ranks) vs 0.4916 (EP1): 0.4% apart. EP1's bf16 experts are transformers' dequantization of the release, EP2's are Halo's per-GEMM dequantization of the same banks.
- **Open: `grad_norm`.** Step 1 logs 0.4528 at EP2 vs 1.941 at EP1, on the same row and weights (ratio 4.29). It doesn't follow from the loss path as read: Inkling's `accepts_loss_kwargs = False` keeps `num_items_in_batch` out of the forward, each rank's loss is a per-row mean (the logged loss agrees), and FSDP2 averages two identical gradients. A clean 1/4 would be 0.485. This matters for clipping (`max_grad_norm` 1.0 clipped EP1's steps 1 and 2, but would rarely clip at EP2). A cheap check, not run: the same config at DP2 *without* EP (`torchrun --nproc_per_node=2`, bf16 experts, FSDP2), whose step-1 `grad_norm` should be 1.941.
- Per-rank peaks differ by 200–250 MiB: the router splits the load unevenly between the ranks' experts even on identical rows.

## Optimization: the message read recomputed in the backward (Halo change, uncommitted)

The user approved trying a lever found here without asking again (2026-12-09).

**Change.** In `halo/models/families/inkling2.py`, the body of `_message_attention_residual_forward` moves into `_read_messages`. The forward now calls `_RecomputedMessageRead.apply(self.norm, block_states, partial_block_states, self.query[loop_layer_idx])`, a `torch.autograd.Function` that saves only its three inputs and reruns `_read_messages` under `enable_grad` in the backward. The inputs are the previous pass's block and hidden states, which the model holds anyway, and a view of the query parameter. The ops and their order are unchanged, so the forward is identical and the backward differentiates the same graph. The file isn't in `.github/sensitive-paths`.

```python
class _RecomputedMessageRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, norm, block_states, partial_block_states, queries):
        ctx.norm = norm
        ctx.save_for_backward(block_states, partial_block_states, queries)
        return _read_messages(norm, block_states, partial_block_states, queries)

    @staticmethod
    def backward(ctx, grad_messages):
        inputs = tuple(saved.detach().requires_grad_(needed)
                       for saved, needed in zip(ctx.saved_tensors, ctx.needs_input_grad[1:], strict=True))
        with torch.enable_grad():
            messages = _read_messages(ctx.norm, *inputs)
        grads = iter(torch.autograd.grad(messages, [t for t in inputs if t.requires_grad], grad_messages))
        return None, *(next(grads) if t.requires_grad else None for t in inputs)
```

**Tests** (`tests/cpu/models/test_inkling2_loop.py`):
- `test_the_recomputed_message_read_takes_upstreams_gradients`: the gradients of the block states, the partial state and the queries match upstream's eager attention (fp64, 1e-6). The existing test checked the forward only.
- `test_the_message_read_keeps_only_its_inputs_for_the_backward`: under `saved_tensors_hooks`, every tensor the read saves shares storage with an input.
- Checked on the host first, against the host's transformers 5.26 upstream forward, by extracting the three definitions with `ast`: fp64 and fp32 match (output and all three gradients). The new read saves 3 tensors, all inputs; the old body saved 9, 4 of them not inputs, so the second test fails on the old code.

**Docs:** `agent-docs/models/inkling2.md` (Mini's message read; the "One card" memory numbers rewritten to the present state, and a "Two cards" bullet for EP2). The voice scanner reports 0 strong tells and 0 patterns over the limit; `./scripts/docs/check_links.sh` passes.

**Runs** (batch C, `--only msg_len26k,msg_len33k,msg_len41k,msg_len50k,msgsnap_len26k --max-runs 5`; the configs are byte-identical to `ep1_len26k`/`snap_len26k`, only the mounted Halo differs; `git_dirty: true`, mounted-diff sha256 `8c8935a6…`):

| Row (1× H200, EP1, fused loss) | Before: peak allocated (MiB) | After: peak allocated (MiB) | After: nvidia-smi | After: steps 3–5 (s) | After: tokens/s |
|---|---|---|---|---|---|
| 26,272 | 127,143 | **105,182** | 106,494 | 13.02, 13.03, 13.88 (avg 13.31) | 1,974 (before: 1,990) |
| 33,352 | out of memory (261208) | **119,930** | 121,462 | 17.29, 17.27, 18.42 (avg 17.66) | 1,889 |
| 41,726 | not run at EP1 (out of memory at EP2) | **137,376** | 139,124 | 22.93, 22.92, 24.44 (avg 23.43) | 1,781 |
| 50,048 | out of memory | out of memory in step 1 (tried 1.72 GiB, 138.81 GiB allocated) | 143,144 | — | — |

- **21,961 MiB less at 26k (0.836 MiB/token)**, as predicted from the snapshot (24 calls × 36,864 B/token = 0.84 MiB/token). The per-token cost goes from 2.92 to 2.08 MiB (105,182 → 137,376 over 15,454 tokens).
- **Training is unchanged:** at 26k the loss per step (0.4916, 0.4935, 0.4809, 0.4622, 0.4432) and `grad_norm` (1.941, 3.442, 0.41, 0.6573, 0.5349) equal the baseline's at every logged digit.
- **Speed is unchanged within run-to-run noise:** 1,974 vs 1,990 tokens/s at 26k (0.8%). The recompute is a few small fp32 ops per later-pass call.
- **The one-H200 limit moves from 26,272–33,352 to 41,726–50,048 tokens**, past what EP2 reached on two GPUs before the change.
- The post-change snapshot (`msgsnap_len26k`) at 26k: resident 50,442; forward state 28,981 (the 24 messages tensors 22,167, held by the layers' checkpoints as inputs, so 0.84 MiB/token remain; layer inputs and block states 6,697); recompute 24,831 (unchanged); peak 105,182.

## Prototype (not a Halo change): the expert GLU under torch.compile

After the message read, the largest per-token piece left in the recompute is the expert GLU's fp32 intermediates. The warm-up step's CUDA trace also puts about 4.1 s of its 13.4 s of kernel time in eager elementwise kernels (flex attention's forward and backward: about 3.9 s). `launch.py` (`VTC_COMPILED_GLU=1`, set by `modal_app` for `glu_` runs) replaces `Inkling2LoopSoftcappedSwiGLU.forward` with upstream's ops, in upstream's order, under `torch.compile(dynamic=True, fullgraph=True)`. Halo's EP layer latches `experts.act_fn.forward` at adoption, after the patch. It compiles inside step 1: fine on one GPU, not acceptable in Halo (see below).

```python
@torch.compile(dynamic=True, fullgraph=True)
def softcapped_swiglu(gate, up, gate_cap: float, up_cap: float):
    dtype = gate.dtype
    gate, up = gate.float(), up.float()
    return (torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)).to(dtype)
```

**Runs** (batch D, `--only glu_len26k,glu_len41k,glu_len50k --max-runs 3`, on top of the message-read change; configs byte-identical to `ep1_`):

| Row (1× H200) | Message read only: peak / steps 3–5 avg / tokens/s | + compiled GLU: peak (MiB) | + compiled GLU: steps 3–5 (s) | + compiled GLU: tokens/s |
|---|---|---|---|---|
| 26,272 | 105,182 / 13.31 s / 1,974 | **98,830** (−6,352) | 12.14, 12.16, 13.07 (avg 12.46) | **2,109 (+6.8%)** |
| 41,726 | 137,376 / 23.43 s / 1,781 | **127,288** (−10,088) | 21.63, 21.63, 23.08 (avg 22.11) | **1,887 (+6.0%)** |
| 50,048 | out of memory | out of memory in step 1 (tried 440 MiB with 138.60 GiB allocated) | — | — |

- Memory: 0.24 MiB/token less, so 1.84 MiB/token in all. 50k misses by a few hundred MiB.
- **Numerics, GPU check** (`glu_check.py`, `--only glucheck`; one H200, a 26k row's 210,176 expert rows × 1,152, the release's caps gate 4.0 and up 25.0, inputs at std 1 and 4): compiled vs eager bf16 outputs differ in 5–9 per million elements, each by one ULP (max 0.002 on values up to 12, 0.0078 up to 69). Input gradients differ in 0.03–0.05% of elements, relative norm difference 1e-5. Forward+backward takes **2.9–3.0 ms compiled vs 15.4–15.5 ms eager**. On CPU (host, torch 2.15) the compiled forward is bit-identical.
- **The training trajectory still moves:** step-1 loss 0.4951 vs 0.4916 and `grad_norm` 0.3805 vs 1.941, then losses 0.488, 0.4656, 0.4518, 0.4261 vs 0.4935, 0.4809, 0.4622, 0.4432. ULP-level differences in the GLU output are amplified through 48 layer calls, most plausibly by bf16 flips in the routers' top-8 choice (`CLAUDE.md` names the same effect between trainer and engine on identical weights). EP2 shows the same signature: step-1 loss +0.4%, `grad_norm` 0.4528. **So the step-1 `grad_norm` of this model is extremely sensitive to any numeric perturbation.** Only a bit-identical change (the message read) reproduces 1.941. That makes EP2's `grad_norm` gap (Results, step 2) more likely sensitivity than a scaling bug, though only the DP2-without-EP check would settle it.
- **Making it a Halo change needs the user's approval:** a compile or Triton kernel must be warmed at load (`CLAUDE.md`: never compile mid-run, since a peer would wait in DeepEP's barrier). The warm-up lives in `halo/model_loading/parallel/whole_model.py` (`warm_attention_kernels`), and the natural home of a fused softcapped SwiGLU is `halo/kernels/fused_glu.py` (a `GluCombine` variant), latched in `halo/distributed/expert_parallel/families/inkling2.py`. All three are in `.github/sensitive-paths`. A plain `torch.autograd.Function` that saves only `gate`/`up` and recomputes in the backward could live in `halo/models/families/inkling2.py` (not sensitive), but it would buy the memory at a small speed cost instead of the 6–7% gain, so it wasn't built.

## CPU tests in the image (the message-read change)

`--only cpu`: ruff check and format pass on both changed files. pytest -m cpu on the conventions and every CPU test file that imports the changed module or builds a tiny Mini (20 paths, `modal_app.CPU_TESTS`): 1,533 passed, 28 failed, 65 errors, 28 skipped, 4,352 subtests passed, in 11:32. **Every test in `tests/cpu/models/test_inkling2_loop.py` passed (the two new ones included), as did the stock-parity, FSDP2 Mini, frozen-experts and lazy-load Mini tests.** The failures and errors:
- **Hub lookups refused in offline mode** (65 errors in `test_run_dtype_cast.py` and the `bailing_moe`/roster failures): `modal_app` sets `HF_HUB_OFFLINE=1` image-wide, so the CPU job ran offline. The CPU function now drops it. **Rerun of those 7 files with the Hub reachable (`--only cpurerun`, `out/cpurerun.json|log`, doc change mounted too): ruff passes, 559 passed, 1 failed** (the GptOss cosine below), 13 skipped, in 5:35.
- **Environmental, as in 261208:** `test_gloo_harness` (5, torchrun's OMP threads), `test_host_peak_rss` (`/proc/self/clear_refs`), `test_references_resolve` (`.env.example` isn't mounted).
- **Pre-existing:** `test_routing_pinned_on_its_own_picks_changes_nothing[gpt_oss]`, the same cosine `0.9999 > 0.9999` on `k_proj.bias` that 261208 saw. GptOss applies no Inkling patch.

## Conclusion

**Update after the follow-up (2026-12-09):** with the messages lever and the fused softcapped GLU (both uncommitted Halo changes, tested in the image and on H200), Mini costs 1.077 MiB/token past its weights. **One H200 trains 79,991-token image rows**, and 26k rows run 6% faster than this morning. EP2 is not needed for any row we have. DP2 reproduces EP1's step-1 `grad_norm` exactly, so the EP2 gap is the model's sensitivity, not a scaling bug. The points below are the state before the follow-up.


1. **Where the per-token memory went (EP1, fused loss, 2.92 MiB/token):** two thirds was forward state held for the backward, mostly Mini's message read. transformers computes the messages outside each looped layer's checkpoint, so its fp32 intermediates (1.69 MiB/token over 24 calls) stayed alive until the backward. A third was one layer's recompute, led by the expert GLU's fp32 intermediates. The plan's hypothesis (saved layer inputs under a third, the rest the recompute) is refuted.
2. **EP2 over frozen quantized experts works on two H200s** (image rows under EP verified for Mini), but it buys little. It frees 40 GiB of weights per rank yet costs 0.64 MiB/token more per rank, so its limit is 33,352–41,726 (EP1 then: 26,272–33,352), at **10.9% fewer tokens/s per GPU** (1,774 vs 1,990 at 26k). With the message-read change, one H200 at EP1 already trains rows EP2 couldn't. **Recommendation: don't use EP2 for Mini SFT on H200.**
3. **The message-read change** (Halo, `halo/models/families/inkling2.py`, not a sensitive path, uncommitted) cuts 0.84 MiB/token. It leaves training bit-identical in the logged loss and `grad_norm` and speed unchanged within noise. **One H200 now trains 41,726-token rows** (peak 137,376 MiB, 1,781 tokens/s); 50,048 runs out of memory. That covers the resolved-trajectory rows (34,447) and all-trajectory rows (41,422) from `PLAN.md`, but not the W = 8 rest20 rows up to 64k.
4. **Next levers, measured but not in Halo:**
   - A fused softcapped SwiGLU, measured as a compiled prototype: +6.8% tokens/s at 26k and −0.24 MiB/token, ULP-level numerics. Needs the user's approval: its warm-up and its natural home are sensitive paths.
   - The 24 messages tensors the layers' checkpoints still save (0.84 MiB/token): computing the messages inside the layer would remove most of them, but needs replacing transformers' `Inkling2LoopTextModel.forward` loop, not built.

   Together they would leave about 1.1 MiB/token. Over the measured intercept (about 50,500 MiB) that puts the one-H200 limit near 80k tokens: an estimate from the fits, not measured.
5. Open: EP2's step-1 `grad_norm` (0.4528 vs 1.941) is more likely this model's extreme sensitivity to numeric perturbation than a DP scaling bug (the compiled GLU, a ULP-level change, gave 0.3805), but a DP2 run without EP would settle it.

## Follow-up (2026-12-09): the three next steps

The user committed the message-read change (`8f6631bf`) and approved all three next steps:
- the fused softcapped SwiGLU as a Halo change in the two sensitive files, on the account given in the session: `halo/kernels/fused_glu.py` gains a fourth activation in the shared Triton GLU pair; `halo/distributed/expert_parallel/families/inkling2.py` latches it for Small and Mini at every `ep_size` after a bit-exact probe; ULP-level numerics; no relock or rebuild; warmed by the EP warm-up;
- the messages lever (each looped layer reads its messages inside its own checkpoint);
- the open check (plain DP2 without EP).

Modal budget: up to $25 in caps.

### Open check: plain DP2 (no EP) settles the `grad_norm` question

`dp2_len26k`: the `ep1_len26k` config under `torchrun --nproc_per_node=2` (FSDP2, bf16 experts, no EP), `--only dp2_len26k --max-runs 1`, checkout `8f6631bf` clean, wall 204.5 s.

| `len26k` | EP1, one H200 | DP2, two H200s | EP2 frozen banks, two H200s |
|---|---|---|---|
| Step-1 loss | 0.4916 | **0.4916** | 0.4937 |
| Step-1 `grad_norm` | 1.941 | **1.941** | 0.4528 |

- **DP2 reproduces EP1's step 1 exactly, so Halo's data-parallel loss normalization and norm reduction are right.** EP2's lower `grad_norm` comes with a different forward (loss +0.4%: Halo's per-GEMM dequantization of the banks vs transformers' bf16 conversion), and a ULP-level change (the compiled GLU) also moved it (0.3805). This model's step-1 gradient norm is extremely sensitive to numeric perturbation; there is no scaling bug in the DP path. An EP-specific scaling bug isn't strictly excluded, but nothing points to one.
- From step 2 DP2 moves away from EP1 (loss 0.4897 vs 0.4935, `grad_norm` 0.4356 vs 3.442): the sharded optimizer step differs numerically.
- DP2 shards the weights (25.7 GB resident per rank) but peaks at 128,829 MiB per rank at 26k, above one GPU's 105,182 (with the message-read change). Not investigated.

### The messages lever (Halo change, `halo/models/families/inkling2.py`, not a sensitive path)

Upstream's loop can't be changed through the existing hooks. A reentrant checkpoint returns gradients only for positional tensor inputs, so the previous pass's states must enter the layer positionally. So:
- `_message_attention_residual_forward` no longer reads. It returns the previous pass's block states stacked with its last hidden state, in fp32, built once per pass: weak references on the module return the same stack for all 12 calls of a pass.
- `_text_model_forward` wraps `Inkling2LoopTextModel.forward` (delegating, as Qwen4's wrapper does) and adds the model's `message_input` as a keyword, which upstream passes to every decoder layer.
- `_decoder_layer_forward` pops that keyword. On a later pass's looped layer, it replaces the stack in the `messages` slot with `_read_messages(message_input, stack, layer_idx - loop_start)`, inside the layer's checkpoint.
- `_RecomputedMessageRead` is gone. `verify_upstream_parameters` now also guards the text model's forward and both looped-layer forwards (`messages` third).
- The stack is fp32 (upstream's `.float()` after the `cat`), so an fp32 tensor still crosses the looped layer's boundary and `FP32_INTERLAYER_RESIDUAL_ATTR` keeps its reason. Removing it would turn FSDP2's forward-input cast on for the whole model, root image inputs included.
- **Host check** (`$TMPDIR/check_lever.py`, tiny Mini on transformers 5.26 with the three pieces extracted by `ast` and the message step of the layer wrapper): with reentrant checkpointing, the logits and all 225 gradients are **bit-identical** to Halo's previous model-level read, `message_input.query` included. Against stock transformers (attention-interface read) they agree to fp32 rounding, as before. The looped layers receive 8 stacks from 2 storages (one per later pass).
- The loop decoder classes and the text model are identical in transformers 5.24.1 (the image) and 5.26 (fetched with `uv run --no-project --python 3.12 --with transformers==5.24.1`).

### The fused softcapped GLU (Halo change in two sensitive files, approved)

- `halo/kernels/fused_glu.py`:
  - `_SOFTCAPPED_SILU = 3` in the shared kernel pair: `tanh(g / cg) * cg * sigmoid(g) * tanh(u / cu) * cu` in fp32, with `tl.math.div_rn` for torch's IEEE division.
  - Backward: `dgate = dout * cu·tanh(u/cu) * ((1 - tanh²(g/cg)) * σ(g) + cg·tanh(g/cg) * σ(g)(1 - σ(g)))` and `dup = dout * cg·tanh(g/cg) * σ(g) * (1 - tanh²(u/cu))`.
  - `gate_cap`/`up_cap` are runtime kernel arguments of every combine. `GluCombine.softcapped_silu(gate_cap, up_cap)`, `softcapped_silu_mul_eager` (upstream's ops in upstream's order; CPU and `HALO_FUSED_GLU=0`).
  - `resolve_softcapped_glu_mul(act_fn)` latches the combine at the module's own caps only if the module computes it bit for bit over the 11×11 probe grid; otherwise it keeps the module's `forward` and warns.
- `halo/distributed/expert_parallel/families/inkling2.py`: `_adopt_expert_compute` latches `resolve_softcapped_glu_mul(experts.act_fn)` for Small and Mini. The EP layer's existing `_warm_expert_activation` compiles it before the first dispatch at `ep_size > 1`.
- **Host check** of the eager mirror and probe (extracted by `ast`): both families latch at (4.0, 25.0); the mirror equals upstream's `Inkling2SoftcappedSwiGLU` and `Inkling2LoopSoftcappedSwiGLU` bit for bit in fp32 and bf16; an activation with another formula keeps its own forward.
- **Tests:** `tests/cpu/kernels/test_softcapped_glu.py` (new: eager mirror vs both upstream activations, latch at non-release caps 3.0/17.0, another formula keeps its forward); `test_the_ep_layer_latches_the_fused_softcapped_combine` in `tests/cpu/models/test_inkling2_loop.py`; `tests/gpu/kernels/test_fused_glu.py` (the softcapped combine joins the standard pairs, the packed-vs-halves bit-identity loop and the `HALO_FUSED_GLU=0` switch test).
- **Docs:** `agent-docs/optimization/liger-kernels.md` (Fused GLU under an EP layer), `agent-docs/optimization/torch-compile.md` (the combine list), `agent-docs/models/inkling2.md` (EP layer, LoRA, message read, test list). Links pass; the voice scanner adds nothing over the limit (`liger-kernels.md`'s 2 predate the edit).

### Follow-up results (batch E, the EP2 run, GPU and CPU tests)

Mounted: `8f6631bf` plus the two changes (mounted-diff sha256 `77e92e6e…` for the GPU runs and tests). The final code adds two things after those runs. `_read_messages` upcasts its input (`stacked_states.float()`, a no-op on the fp32 stack the runs read, so their numbers stand). And the tests got fixes (below); `cpurerun2` ran on that final code (`3864cce1…`).

**Commands** (from `packages/vtc`): `uv run modal run experiments/261209_inkling_mini_memory_ep2/modal_app.py` with
- `--only lever_len26k,both_len26k,both_len64k,both_len79k --max-runs 4`; `lever_` sets `HALO_FUSED_GLU=0`, so only the messages lever is on;
- `--only ep2both_len26k --max-runs 1`;
- `--only gputests --max-runs 1`;
- `--only cpu --max-runs 1`;
- `--only cpurerun2 --max-runs 1`.

All four training configs are byte-identical to `ep1_len26k` (with the row swapped), and `ep2both_len26k` to `ep2_len26k`. A fourth simultaneous `modal run` was refused once ("App create rate limit exceeded") before anything started, and was relaunched.

| One H200, EP1, fused loss | Peak allocated (MiB) | Steps 3–5 (s) | tokens/s (avg) | Step-1 loss / `grad_norm` |
|---|---|---|---|---|
| 26,272, message read at model level (`msg_len26k`, before) | 105,182 | 13.02, 13.03, 13.88 | 1,974 | 0.4916 / 1.941 |
| 26,272, messages lever only (`lever_len26k`) | **85,094** | 12.98, 12.99, 13.93 | 1,975 | 0.4916 / 1.944 |
| 26,272, both changes (`both_len26k`) | **78,742** | 12.16, 12.15, 13.06 | **2,109** | 0.4945 / 0.9215 |
| 64,723, both changes (`both_len64k`) | **120,156** | 39.06, 39.03, 41.48 | 1,624 | 0.2195 / 0.4193 |
| 79,991, both changes (`both_len79k`) | **136,603** | 52.98, 52.94, 55.93 | 1,483 | 0.1875 / 0.452 |

| Two H200s, EP2 frozen banks, both changes (`ep2both_len26k`) | Peak per rank (MiB) | Resident per rank | Steps 3–5 (s) | tokens/s/GPU |
|---|---|---|---|---|
| 26,272 | 55,874 / 55,272 | 9,865 | 13.82, 13.83, 13.81 | 1,901 (EP1 with both: 2,109, so −9.9%) |

- **Messages lever: −20,088 MiB at 26k (0.76 MiB/token), at unchanged speed.** The forward is unchanged (step-1 loss 0.4916). The gradient is not bit-identical in bf16 (step-1 `grad_norm` 1.944 vs 1.941). Mechanism, checked in isolation on the host (`$TMPDIR/accum_check.py`: one bf16 state, 12 reads, the old structure vs the shared stack): the old read cast `cat(...).float()` per layer, so each of the 12 layers' gradients went back through its own cast and was summed in bf16. The shared fp32 stack sums them in fp32 and casts once. Forward equal; max error of the gradient vs an fp64 reference 1.8e-1 (old) vs 5.7e-2 (new). In fp32 there's no cast, hence the host check's bit-identity.
- **Cached generation** (host, `$TMPDIR/check_generate.py`, tiny Mini, fp32, greedy, 12 new tokens): with the new read the generated tokens are identical and every step's scores bit-identical to Halo's previous model-level read. The cached decode agrees with an uncached forward to 3e-7.
- **Fused GLU on top: another −6,352 MiB at 26k (0.24 MiB/token) and +6.8% tokens/s**, the compiled prototype's numbers.
- **Per-token cost with both: 1.077 MiB/token** (26k → 79k: 57,861 MiB over 53,719 tokens; the 64k point lands within 1 MiB of the line), from 2.92 this morning. Intercept 50,446 MiB ≈ the resident weights. **One H200 now trains 79,991-token rows** (138,748 MiB in nvidia-smi of 143,771); the next row, 102,874, wasn't run. The fit puts the limit near 84k (an extrapolation, not measured).
- At 26k, the start of today (127,143 MiB, 1,990 tokens/s) vs now (78,742, 2,109): **−38% memory, +6% throughput**.
- EP2 with both changes trains, the fused GLU warmed by the EP warm-up (no stall under DeepEP), at 10% fewer tokens/s per GPU than one card. One card now covers every row length we have, so EP2 stays not recommended.
- **GPU tests** (`gputests`, one 2× H200 container, 25-minute cap, container time not recorded): all five return 0.
  - `tests/gpu/kernels/test_fused_glu.py`: 53 checks passed, the softcapped combine's fp32/bf16 matches-eager, layout and packed-vs-halves bit-identity checks and the switch test among them.
  - `test_ep_family_vs_reference.py --family inkling2_text` and `--family inkling2_loop_text`.
  - `test_lazy_load_inkling2_frozen.py --family inkling2` and `--family inkling2_loop`.
- **CPU tests** (`cpu`, 28 paths): ruff passes; 1,868 passed, 10 failed. 8 are the known environmental and pre-existing ones (`test_gloo_harness` ×5, `test_host_peak_rss`, `test_references_resolve`, GptOss's cosine). 2 were the change's:
  - the new test file lacked the `if __name__ == "__main__"` pytest entry the conventions require (added);
  - the FSDP2 control `test_a_bf16_fsdp2_forward_keeps_minis_fp32_messages[forced cast (control)]` asserted that a forced bf16 cast changes the loss. The looped layers now take the fp32 stack of bf16-exact values, which the cast doesn't round. The test, renamed `test_a_bf16_fsdp2_forward_keeps_minis_fp32_stack`, now checks what the setting governs: as resolved, the layers receive fp32 and the loss equals one process's; under a forced cast they receive bf16. `FP32_INTERLAYER_RESIDUAL_ATTR` stays, and its comment now gives the remaining reason (a non-reentrant checkpoint would save the run dtype where the recompute keeps fp32). Removing it would also turn the cast on for Mini's root inputs (fp32 pixels), a behavior change not made here.
  - The first CPU run's records are `out/cpu.run1.json|log`; this run overwrote `out/cpu.json|log`.
- **`cpurerun2`** (final code): ruff check and format pass on the 6 changed files; `test_test_conventions.py`, `test_softcapped_glu.py`, `test_fsdp2_inkling2_loop.py`, `test_inkling2_loop.py` and `test_inkling2_loop_stock_parity.py`: **56 passed, 0 failed**.
- **Spend for the follow-up**, from wall times: DP2 409, batch E 1,036 and EP2 387 H200-seconds (about $2.5), plus the GPU tests (2 GPUs, time not recorded), two CPU jobs and start-up. **About $5–6** (an estimate, not Modal's bill), within the $25 in caps (caps used: $24.04).

### ZeRO-3 on two H200s (user-approved, cap $9.46)

`--only z3_len26k,z3_len102k --max-runs 2`. Plain DP2 (`torchrun --nproc_per_node=2`, no EP, bf16 experts sharded by FSDP2) with `fsdp_reshard_after_forward: true`, the `ep1_` config plus that one line. Checkout `336fa933` (both changes committed), `git_dirty: false`.

| 26,272 tokens | One H200 (`both_len26k`) | DP2 ZeRO-3 (`z3_len26k`) | DP2 ZeRO-2 (`dp2_len26k`, code before the two changes) |
|---|---|---|---|
| Peak allocated per GPU (MiB) | 78,742 | **59,923** | 128,829 (one GPU on that code: 105,182) |
| Resident per GPU (MiB) | 50,905 | 25,714 | 25,714 |
| nvidia-smi peak per GPU (MiB) | 79,892 | 66,572 / 66,652 | 142,952 / 143,092 |
| Steps 3–5 (s) | 12.16, 12.15, 13.06 | 12.59, 12.56, 12.66 | 13.90, 13.85, 13.80 |
| tokens/s per GPU | 2,109 | **2,085 (−1.1%)** | 1,897 (one GPU on that code: 1,974–1,990, so −4.5%) |
| Step-1 loss / `grad_norm` | 0.4945 / 0.9215 | 0.4945 / 0.9215 | 0.4916 / 1.941 (= its one GPU) |

- **ZeRO-3 works on Mini** (looped layers re-gathered per pass): 18,819 MiB less per GPU than one H200 at 26k, 1.1% fewer tokens/s per GPU, and step 1 identical to one GPU's. Halo's default for plain DP, ZeRO-2, holds every layer gathered from forward to backward: on the earlier code it peaked 23.6 GB *above* one GPU and ran 4.5% slower. **For multi-GPU Mini SFT, set `fsdp_reshard_after_forward: true`.**
- **The 102,874-token row crashed in step 1's first forward with `CUDA error: an illegal memory access` on rank 1, not out of memory** (98 GB in nvidia-smi). The error surfaced at the block residual's `cat` (`_block_attention_residual_forward`), which is asynchronous reporting: the fault came earlier in the layer. Likely cause, not confirmed: the attention's compact relative logits are `[1, 24 heads, T, rel_extent 1024]`, which crosses 2³¹ elements past T = 87,381 (79,991: 1.97e9, trained; 102,874: 2.53e9, crashed). A compiled flex-attention `score_mod` indexing them with int32 offsets would fault exactly there. So **rows past ~87k tokens likely fail on any setup**, one GPU included: an attention limit, not memory. One H200's memory limit (~84k, extrapolated) sits just below it, so ZeRO-3 buys little extra row length; its value is multi-GPU without ZeRO-2's memory penalty. Confirming would take a row just under and one just over 87,381 (~$1). A fix would chunk the queries or index the logits in int64 in `halo/models/attention/inkling2_relative_flex.py`; not done, since our rows stop at 64k.
- Spend: 344 + 298 = 642 H200-seconds (about $0.9) plus host and start-up, about $1.2 (estimate from wall times).

### The attention fix: query spans past 2³¹ relative-logits elements (Halo change, uncommitted, user-approved)

**Cause, confirmed** (`attn_check.py`, `--only attntests`, one H200; one attention call at Mini's geometry, 24 heads, 8 KV heads, head_dim 128, relative extent 1024, bf16, forward and backward, each case in its own process):

| Case | Relative-logits elements | Result |
|---|---|---|
| One call, 86,016 tokens | 2.11e9 < 2³¹ | runs, finite, 19.9 GiB |
| One call, 102,874 tokens (spans disabled) | 2.53e9 > 2³¹ | `CUDA error: an illegal memory access` |
| Two spans, 102,874 tokens (51,328 + 51,546) | ≤ 1.27e9 per call | runs, finite, 23.8 GiB |

FlexAttention's Triton template types the score function's indices as int32 and loads a captured tensor at `b·s₀ + h·s₁ + q·s₂ + e` without widening (`torch/_inductor/kernel/flex/flex_attention.py`; only the MPS backend checks that captures fit 32-bit). Halo compiles with `dynamic=True` and warms on 2,051-token rows, so nothing re-checks the offset on a longer row.

**Change** (`halo/models/attention/inkling2_relative_flex.py`, not a sensitive path):
- `_queries_per_call(position_bias)`: how many queries' logits one call addresses within the 32-bit offset, from the tensor's own strides (87,381 for Mini's heads-inside-query layout).
- `_query_spans(length, max_queries)`: the whole row where it fits (unchanged path, the same view and graph as before), else balanced spans of whole tiles, the last taking the partial tile, each more than one tile (a span of one tile is a different shape class for Dynamo). It raises where no such split exists, for example a heads-outer layout.
- `_span_block_mask`: a span's block mask over the whole row, with the query offset captured as a tensor in the mask and score functions, so every span reuses one graph.
- `_flex_attention` is the compiled path split out of the public function; the warm-up also compiles the span graphs, on a row of at least 8 tiles + 3 cut into two spans (load warm-up ~+20 s estimated, not measured).
- Docs: the attention-kernel bullet of `agent-docs/models/inkling2.md` (link check passes, voice scan clean).

**Tests:**
- CPU, `tests/cpu/models/test_inkling2_relative_flex.py`: 87,381 for Mini's layout (2³¹ // 24,576 by hand); the spans of 102,874 at that cap (401 tiles, then 402 and the remaining 90); a sweep of lengths keeps the coverage, tile and size rules; the refusal. The existing block-mask tests read whole-row spans now, and the warm-up tests count whole-row and span calls and patch `_flex_attention`.
- New and not yet run in the image: `test_a_warmed_kernel_runs_a_longer_rows_spans_without_compiling` (spans of a 2,000-token row after warm-up, under `error_on_recompile`).
- GPU, `tests/gpu/models/test_inkling2_relative_flex.py`: `query_spans_match_one_call` (2,000 tokens, two documents, full and sliding, four spans vs one call, fp32, outputs and every input gradient within 1e-5) and `a_row_past_the_load_offset_runs` (88,064 tokens at Mini's geometry, forward and backward finite).

**Runs:**
- Round 1 (`attntests`, `cpurerun3`, `z3_len102k`; mounted diff `a2974d65`): the check confirmed the cause; the GPU tests passed; 13 CPU tests failed on my change (old `_row_block_masks` signature; warm-up spans of one tile on the tiny model; the warm-up bypassing a test's stub); the 102,874-token ZeRO-3 row went past the attention and **ran out of memory** (136.9 GiB allocated, 906 MiB more needed), not the illegal access. Round-1 records are `out/*.run1.*`; the crashed pre-fix 102k run is `out/z3_len102k.before_fix.*`.
- Round 2 (mounted diff `399f9a98`; spans now split whole tiles, the last taking the partial tile): `attntests` all pass, the check again 0 / fault / 0; `cpurerun3` ruff passes, 835 passed, 8 failed, all 8 the known environmental and pre-existing ones (`test_gloo_harness` ×5, `test_host_peak_rss`, `test_references_resolve`, GptOss's cosine).
- **`z3_len91k`: a 91,589-token row (built with `build_rows.py --targets 92000`; 104 images, 33 turns) trains 5 steps on 2× H200 with ZeRO-3:** 130,281 MiB per GPU (the 1.077 MiB/token fit from 26k predicted 130,269), nvidia-smi 138,264 / 138,764, steps 3–5 68.61, 68.32, 68.31 s (1,339 tokens/s per GPU), loss 0.1759 → 0.1578. No recompile message in its log (not proof: torch doesn't log recompiles by default; the new CPU test checks it).
- Spend for the fix, from wall and log times: about 1,900 H200-seconds (the 2-GPU runs 509 s and 1,108 s, the two attention-test containers about 6.8 min) plus two CPU jobs of about 7 min, roughly $3.5–4 (an estimate, not Modal's bill), within the caps approved for it ($8.47 + $8.47).

### The ~100k check on two H200s (user-approved)

`--only z3_len99k --max-runs 1` and `--only cpurerun3 --max-runs 1`, mounted diff `de770e65` (the final attention change and tests).

- **A 99,242-token row (`build_rows.py --targets 98000`; 112 images, 34 turns) trains 5 steps on 2× H200 with ZeRO-3:**
  - 138,529 MiB allocated per GPU (the fit predicted 138,512);
  - **nvidia-smi 143,102 / 143,070 of 143,771, about 670 MiB free on the card**;
  - steps 3–5 79.14, 80.15, 79.52 s (1,247 tokens/s per GPU); loss 0.1705 → 0.1548.

  The builder adds whole source files, so its next row is 102,874, which runs out of memory. The limit on two H200s therefore lies between 99,242 and 102,874, and 99k has almost no margin: real rows with more image tokens or another layout could tip it. Cap rows near 95k on this setup.
- **CPU:** ruff passes; 837 passed (835 before, plus the two cases of `test_a_warmed_kernel_runs_a_longer_rows_spans_without_compiling`), 8 failed, all 8 the known environmental and pre-existing ones. So spans of a new row length reuse the warmed graphs under `error_on_recompile`.
- Spend: 1,121 H200-seconds plus a CPU job, about $1.8 (an estimate from wall times).

## After

- **This README:** the commands, results tables (memory by category; EP2 rows with peak per rank, step time, tokens/s/GPU and losses), the git SHA and dirty flag, and a conclusion.
- **`packages/vtc/PLAN.md`:** a decision-log row, covering the per-GPU row limit at EP2 and its speed cost.
- **If EP2 works:** the measured numbers in the Mini section of `agent-docs/models/inkling2.md` ("image rows under EP" then counts as verified for Mini). That's a Halo doc change: follow the `docs` skill, then run `./scripts/docs/check_links.sh` and the voice scanner.
- **Unrelated finding from 261208, still open:** on the same row, the image's Halo 1.3.0 trains 199 tokens per step and the checkout (with fix #355) 475. Training runs must mount the checkout, and which tokens are trained needs a check before Phase 6. Out of scope here; don't let it confuse the loss comparisons (both steps here mount the checkout).
