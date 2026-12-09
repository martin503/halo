# 261209 Inkling-2-Mini SFT: where the per-token memory goes, and EP2 over frozen experts (handoff plan)

**Status: planned, nothing run yet.** Written 2026-12-09 as a handoff for a Claude session started from the repo root (`/Users/marcin.mazur/repos/whitecircle/halo-private`). Update this README as you go: it is the only tracked file in this folder.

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

## After

- **This README:** the commands, results tables (memory by category; EP2 rows with peak per rank, step time, tokens/s/GPU and losses), the git SHA and dirty flag, and a conclusion.
- **`packages/vtc/PLAN.md`:** a decision-log row, covering the per-GPU row limit at EP2 and its speed cost.
- **If EP2 works:** the measured numbers in the Mini section of `agent-docs/models/inkling2.md` ("image rows under EP" then counts as verified for Mini). That's a Halo doc change: follow the `docs` skill, then run `./scripts/docs/check_links.sh` and the voice scanner.
- **Unrelated finding from 261208, still open:** on the same row, the image's Halo 1.3.0 trains 199 tokens per step and the checkout (with fix #355) 475. Training runs must mount the checkout, and which tokens are trained needs a check before Phase 6. Out of scope here; don't let it confuse the loss comparisons (both steps here mount the checkout).
