# First SFT run: Inkling-2-Mini LoRA on 200 resolved Mini trajectories (W = 8 image rows). Handoff

**Status (2026-12-10).**
- **Done:** the dataset is built and checked (below). Building it is part of this experiment.
- **Not done:** training. That is for an agent that can change and run Halo (a session started from the repo root).
- **Who writes what:** that agent fills in "Training" and "Results" here, and adds the decision to `PLAN.md`'s decision log.

## Before you start

- Read in full the repo-root `AGENTS.md`, the repo-root `CLAUDE.md` and `packages/vtc/CLAUDE.md`, and follow them.
- **Git is read-only:** the user commits.
- **Money:** every Modal run needs the user's explicit go-ahead first. State the scope (runs × GPUs × timeout) and a cost estimate from Modal's list rates. Give the app a dry-run mode that prints the plan and the cap without calling Modal.
- Don't change `packages/vtc/` code, and don't rebuild the data unless something here is wrong; if it is, say so.
- Modal setup that worked before (images, volume, environment, launch command): `../261208_halo_flce_inkling2/README.md`, "Setup", and the `modal_app.py` scripts in `../261209_halo_message_weight/` and `../261209_inkling_mini_memory_ep2/`, which are still on this disk.
  - Halo image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, with the checkout mounted.
  - Volume: `vtc-halo` at `/mnt/vtc`, with `HF_HOME=/mnt/vtc/hf` and the model at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
  - Launch: `python scripts/training/sft.py <config>` from `/workspace`.

## Goal

Train Inkling-2-Mini (LoRA) on Mini's own solved trajectories, with old turns shown as images, so that it keeps solving tasks when its context is rendered. This is the first training run. It's also the "Mini on-policy" arm of the planned ablations; the other arms are Small trajectories and reading tasks (`PLAN.md`).

Evaluation is **out of scope here**. Serving a Halo-trained Mini adapter is still an open item in `PLAN.md`. Save the adapter so that it can be evaluated later.

## The data

**Files** (local, gitignored; upload to the `vtc-halo` volume):
- `packages/vtc/experiments/261210_sft_mini200/out/mini200.jsonl`: 1,051 rows, 3,962,218,799 bytes, sha256 `dfc7c3124f79c75a164a6420f94a7b4cae7265e1369b69433be8bdd31d25fe65`.
- `out/mini200_index.jsonl`, one line per row: `line`, `run`, `tier` (easy or medium), `task`, `block`, `turns` (the turn numbers trained), `carried_turns`, `pages`, `tokens`.
- `out/stats.json`: the numbers below.

**Format** is the same as the weighted row Halo already trained (`../261209_halo_message_weight/data/weight_len19k.jsonl`, config `../261209_halo_message_weight/configs/weight_len19k.yaml`). Columns:
- `messages`: a JSON **string** of the chat.
- `tools`: a JSON string, `[BASH_TOOL]`, mini-swe-agent's bash tool.
- `effort`: `"high"`.

The messages, in order:
- the system prompt (mini-swe-agent's, plus the W = 8 note describing the page images);
- the task as a user message;
- one user message per packed old turn. Its `content` is a list of `{"type": "image", "image": "data:image/png;base64,…"}` parts; a turn whose pages wouldn't save tokens is a `{"type": "text"}` part instead;
- the recent turns: assistant messages with `reasoning_content`, `content` and `tool_calls` (arguments as a dict), and tool messages (`tool_call_id`, `name: "bash"`, text output);
- the block's last assistant turn, which ends the row.

**Weights.** Each row after a trajectory's first carries the previous block's last assistant turn as context, and it was trained in that previous row, so it carries `weight: 0`. Counts: 851 carried turns, 6,981 trained turns.

**How it was built.**

```bash
MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1 uv run python experiments/261210_sft_mini200/build_rows.py
```

It was run from `packages/vtc/`, with `src/` at `deeb5899` plus uncommitted changes in the check code only, which the builder doesn't use.
- A W = 8 block is the turns that see the same packed prefix: turns 1–8, then 9–15, 16–22, and so on.
- A block's row is the image-form context of the block's last call (`vtc.context.whole_turn.prepare(..., 'images', ...)` with render config `stitch-dejavu-12px-ls125-w60-c40-v0`), plus that call's assistant turn.
- Checks, each failing loudly:
  - every block's last call, rebuilt in Mini's own page-text mode, has exactly the recorded prompt token count;
  - the image and page-text contexts have the same messages apart from packed turns;
  - every row trains at least one turn.
- `tokens` is our count of the whole row: Inkling's chat template with the bash tool and effort high, via `vtc.providers.tinker.template_model_input`, plus the images' patch tokens.

**Sources:** every resolved trajectory of 4 `vtc` runs, graded and checked by `vtc grade`/`vtc check` (see `../261210_pilot50/README.md`):

| Run (packages/vtc/runs/) | Tier | Resolved trajectories |
|---|---|---|
| `pilot50-mini-pagetext-w8-free-s1` (free Tinker, 65,536) | easy | 21 |
| `pilot50-mini-pagetext-w8-paid200k-s1` (paid, 200k cap; all resolved ones peaked under 135k) | medium | 20 |
| `batch200-mini-pagetext-w8-free-s1` | easy | 106 |
| `batch200-mini-pagetext-w8-paid150k-s1` (paid, 150k cap) | medium | 53 |

Mini generated them on page text, the exact text its pages draw, and the rows show those same turns as the page images. Teacher on text, student on images: the CAPS idea.
- The SWE-rebench V2.1 training split; one task per repo; none from the validation split.
- Integrity: no verifier access, no reachable newer commits, network blocked, no test edits.
  - Three batch200 flags were reviewed by hand and are false positives: `google__mobly-269` edits `mobly/base_test.py`, which is framework source, not a test. `spdx__tools-python-390` and `informasjonsforvaltning__fdk-rdf-parser-319` showed a rebase's same-second ancestors, from a grader bug since fixed, and neither agent read git history.
  - Fix-hunting (looking for the fix in history or other copies) appears in some trajectories. It's kept, since nothing was found that way. An LLM judge on the medium tier is planned (`../261210_judge_calibration/`) but hasn't run.

**Size** (`stats.json`):

| | |
|---|---|
| Rows | 1,051 (easy 525, medium 526) |
| Tokens | 20,387,358 in all; median row 17,626; p90 31,309; **max 49,350** |
| Rows over 60k / 75k / 79,991 / 95k | 0 / 0 / 0 / 0 |
| Page images | 19,620 |

## Hardware: one H200

The longest row is 49,350 tokens. One H200 trained a 79,991-token Mini LoRA image row at 136,603 MiB and 1,483 tokens/s, and 26k rows at 2,109 tokens/s (`PLAN.md` 2026-12-09, `../261209_inkling_mini_memory_ep2/`). That run used the fused loss (`liger_kernel_config: {fused_linear_cross_entropy: true}`) and the Halo memory changes, which are committed now:
- `7b08742d`: fused loss
- `336fa933`: 75k on one GPU
- `710c6d09`: ZeRO-3 to 99k
- `f5831cec`: per-message `weight`

Check that the commit you run contains them.

## Proposed training config (confirm with the user before running)

**Superseded.** The recipe now locked is in [Locked training recipe](#locked-training-recipe-user-decision-2026-12-11) under Results. This section is the original proposal, kept as written.

Start from `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` with the data fields of `../261209_halo_message_weight/configs/weight_len19k.yaml`:
- **Data fields:** `conversation_field: messages`, `tools_field: tools`, `reasoning_effort_field: effort`, `assistant_message_template: "<|message_model|>"`.
- **Model:** the model revision pinned; the fused loss on.
- **Length:** `packing: false` (the VLM path refuses packing); `max_length: 52000`.
- **Batch:** `per_device_train_batch_size: 1`.

Proposals, each the user's call:
- **Epochs:** 1. Over 1,051 rows, with `gradient_accumulation_steps: 8`, that's about 131 optimizer steps.
- **Learning rate:** the recipe's 1e-4, cosine, warm-up about 5%.
- **Saving:** save the adapter at the end and at mid-epoch, to the volume (e.g. `/mnt/vtc/adapters/mini200-v1/`).
- **Logging:** log loss, `num_unmasked_output_tokens_seen`, tokens/s and peak memory every step.

**Time and cost (estimate):**
- 20.4M tokens at the measured 1,483–2,109 tokens/s is about **2.7–3.8 hours of one H200 per epoch**, plus loading and mapping a 4 GB JSONL.
- Price it at Modal's current H200 list rate and tell the user before launching.
- **Budget context:** the planned ablation arms were 3–5M tokens each, and this set is about 4–7 times that. If the user wants an equal-budget arm, take a token budget's worth of whole trajectories via `mini200_index.jsonl` (by `task`, mixing tiers as asked) instead of rebuilding.

## Pre-flight (cheap, before the long run)

1. **Collator check, CPU, in the image** (as `../261209_halo_message_weight/real_check.py` does), on about 10 rows spread over the index, including the longest (`tokens` 49,350) and some with `carried_turns: 1`:
   - Halo's `input_ids` length equals the index's `tokens`. Report any difference and its cause before going on.
   - Every `weight: 0` turn is fully masked.
   - Trained tokens are greater than 0.
2. **A few steps on one H200** with the longest rows first: memory peak and tokens/s, to firm up the time estimate.
3. **Size:** if loading the 4 GB file is a problem, Halo might accept image paths instead of data URIs. Pages repeat across a trajectory's rows, so files on the volume would cut the size a lot. Only do that if it's simple and supported, and keep the row text identical.

## Training

### Decisions (user, 2026-12-10)

- **LR 3e-4** (recipe 1e-4), linear warm-up 6 steps, then **constant** (`constant_with_warmup`): any checkpoint can be continued exactly (epoch 2 via `resume_from_checkpoint`), and an early checkpoint doubles as an equal-budget arm. A cool-down, if wanted, is a resume branch with `warmup_stable_decay`. Evidence for the LR:
  - Tinker cookbook's calibrated sweep for this model (`lr_calibration/calibration_data.json`, 2026-11-19: LoRA r32 on all linears, batch 8, 64 steps, linear decay, β2 0.95, pretraining text): optimum 5.3e-4, `get_lr` 7.5e-4 × 0.72 = 5.4e-4. Eval bpb: base 0.5615; 1e-4 0.5537; 4e-4 0.5493; 5.7e-4 0.5492; 8e-4 0.5497; 1.6e-3 0.5547; 3.2e-3 0.5837. The cookbook's note: on Tulu3 SFT, Qwen3.5/3.6 are best at 0.6–0.9× `get_lr` at rank 16; loss rises faster above the optimum, so lean low.
  - CAPS (arXiv 2608.08960) offline SFT: LoRA r32, α 64 (our α/r), 4e-4, cosine, 3% warm-up, 2 epochs (read by a summarizer, not checked in the PDF). SWE-Gym's LoRA (r64, 32B): 5e-4. LoRA Without Regret: LoRA LR ≈ 10× full fine-tuning; attention-only LoRA "significantly underperforms" MLP LoRA.
- **Held-out set:** 8 whole trajectories (4 easy, 4 medium) out of training, for an eval loss at step 0 and every save (`split.py`).
- **LoRA targets:** the recipe's attention linears plus the attention output gate (`o_proj.gate_proj`); expert LoRA too if it can be served (it can, see the serving check).
- **Logging:** W&B (Modal secret `wandb`; the runs land in project `sft-tuning`, entity `m6rcin53-marcin-mazur`, as the secret sets).
- **Eval:** SWE-bench Verified at W = 8 with page images at the 50% and final checkpoints, against base Mini on the same serving path.

### Split (`split.py`, seed 20261210)

| File (`out/`) | Rows | Trajectories | Tokens | sha256 |
|---|---|---|---|---|
| `train.jsonl` | 991 (easy 503, medium 488) | 192 | 19,176,205 (max 49,350) | `5342f71b…0f1f05` |
| `heldout.jsonl` | 60 (easy 22, medium 38) | 8 | 1,211,153 (max 41,252) | `69ba53cf…4d60` |
| `probe_train.jsonl` | 4 (the longest, then the rows nearest 40k, 30k and the median) | 4 | 136,977 | |
| `parity.jsonl` | 2 text-only first-block rows of held-out trajectories (6,642 and 10,093 tokens) | 2 | 16,735 | |
| `check.jsonl` | 10 (the longest, 1-turn rows, carried-turn rows of 3 lengths, a first-block row, both tiers) | 10 | 237,821 | |

Held-out trajectories and full hashes: `out/split.json`. Rows are copied byte for byte from `mini200.jsonl` (its sha256 is checked).

### Pre-flight (Modal, `modal_app.py` and `serve_app.py`, checkout `deeb5899`, Halo tree clean)

1. **Collator check** (CPU, `collator_check.py`, the 10 check rows through `prepare_raw_vlm_split` + `VLMDataCollator`): **all 10 pass**. Halo's `input_ids` length equals the index's `tokens` on every row (13,637 to 49,350); trained tokens equal a hand count from transformers' `{% generation %}` mask over the messages without `weight: 0` (e.g. 25,937 on the 49,350-token row, 107 on a 1-turn row); carried turns are fully masked; every row trains tokens.
2. **Probes** (1× H200 each, 4 steps of one row, LR 1e-3 constant so the adapter moves log-probs, eval with per-token dumps on the 2 parity rows at step 0 and 4; `launch.py` forces full logits for the dumps):

   | | Trainable params | nvidia-smi peak | tokens/s (steps 3–4) |
   |---|---|---|---|
   | attention + gate (`probe_attn`) | 9,781,248 | 104,596 MiB | 2,103 / 2,056 |
   | + expert LoRA (`probe_full`) | (attention as above + native grouped expert adapters, r16) | 109,596 MiB | 2,016 / 1,971 |

   Expert LoRA costs about 4% speed and 5 GB. Gradients reach every adapter kind (lora_B norms after 4 steps: gate 2.5, q 2.5, o 2.1, k 1.4, v 1.4, r 0.9; experts 24 for gate/up and down), so the attention gate and the experts of the looped layers train. A first try of both probes failed in my dump patch (Halo re-sets `skip_logits` from `args.prediction_loss_only` in `_add_trl_forward_inputs`); fixed by patching there.
3. **Export** (`export_vllm.py`, Halo's `export_engine_adapter` with its two Mini refusals bypassed): vLLM names `model.llm.layers.N.attn.{wq_du,wk_dv,wv_dv,wr_du,wo_ud,gate_attn}` and `mlp.experts.{w13,w2}_weight` (`lora_A [128,16,in]`, `lora_B [128,out,16]`); the config says `lora_alpha` 16 at r 16 (Halo folds the trained scaling 2 into B; the parity below confirms the magnitude).
4. **Serving check** (1× B200, `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133-1.3.1`, driver 620.70.06; `vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a4… --quantization inkling2 --max-model-len 32768 --enforce-eager --enable-lora --max-loras 3 --max-lora-rank 16 --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling --lora-modules …`):
   - First try: the server died in warm-up in Halo's patched `situ` kernel (`assert n % block == 0`): it hardcodes 256-column blocks, and Mini's expert width is 1152. vLLM's own `swiglu_quantize` picks `256 if n % 256 == 0 else 128`; `vllm_situ_fix.py` makes `situ` do the same at image build (our serving image only; Halo's patch should get the same one-line fix).
   - With the fix: ready in 180 s; base and all 3 adapters (`probe_attn`, `probe_full`, `probe_full_noexpert` = expert lora_B zeroed) answer prompt-logprob, `/tokenize` and chat requests; a chat request on an image row (W = 8 pages, bash tool, effort high) returns parsed tool calls and separated reasoning for every model.
   - **Template parity:** `/tokenize` with each parity row's messages before its last assistant turn, the bash tool and `reasoning_effort: high` returns exactly Halo's input ids for that prefix (6,566 and 10,031 tokens).
   - **Log-prob parity** (`parity_report.py`, `out/parity_report.json`; 688 and 680 supervised tokens):

     | Row | Base NLL Halo / vLLM | Base per-token mean \|diff\| | Δ correlation attn | Δ corr. attn + experts | Δ corr. experts' B zeroed | mean \|Δ\| Halo / vLLM (attn; +experts) |
     |---|---|---|---|---|---|---|
     | 0 (6,642 tok) | 0.1814 / 0.1856 | 0.029 | 0.68 | 0.57 | 0.24 | 0.048 / 0.048; 0.038 / 0.047 |
     | 1 (10,093 tok) | 0.1122 / 0.1104 | 0.016 | 0.81 | 0.67 | 0.23 | 0.042 / 0.049; 0.029 / 0.033 |

     Δ = adapter − base, per token, within each engine. The base differs by the experts' precision (vLLM serves the release's NVFP4/MXFP8 experts, Halo trains on them dequantized to bf16). The adapters' shifts agree in size (scaling right) and correlate with Halo's; zeroing the expert B drops the correlation of the full adapter from 0.57–0.67 to 0.23–0.24, so vLLM applies the expert adapters. The probe adapters are tiny (4 steps), so engine noise caps the correlations; the main run dumps per-token log-probs of its held-out rows up to 11k tokens at every eval (the 2 parity rows among them) for a recheck on a real checkpoint.
5. Spend, estimated from wall times (not a bill): CPU check, export ≈ $0.2; probes (both tries) ≈ $1.5; B200 (both tries) ≈ $1.5.

### Main run (`main_full`)

```bash
uv run modal volume put vtc-halo experiments/261210_sft_mini200/out/{train,heldout}.jsonl data/261210_sft_mini200/   # one file each
uv run modal run experiments/261210_sft_mini200/modal_app.py --only prep --max-runs 1        # save_to_disk split
uv run modal run --detach experiments/261210_sft_mini200/modal_app.py --only main_full --max-runs 1
uv run python experiments/261210_sft_mini200/monitor.py out/modal/main_full_stream.log --png out/curves.png
```

- Config `configs/main_full.yaml` (`make_configs.py`): the probe settings with LR 3e-4, `constant_with_warmup` (6 steps), `gradient_accumulation_steps` 8, 1 epoch (991 rows: 124 steps), `save_steps`/`eval_steps` 13, `eval_on_start`, `prediction_loss_only` (Halo then scores the eval through the fused loss), `dataset_num_proc` 8 (8 cores, 64 GiB host), seed 20261210. Checkpoints: `vtc-halo:/runs/261210_sft_mini200/main/checkpoint-<N>` (the config's `output_dir` is `main`, shared by both target sets; committed every 10 min); the log-prob dump: `…/main_full/eval_logprobs.jsonl`. Launched 2026-12-10 18:58 CET at `deeb5899` (Halo tree clean; `packages/vtc` dirty with this experiment), app `ap-iwSDhQmo1lJ7BIES22IOUo`.
- `launch.py` with `VTC_DUMP_MAX_TOKENS=11000`: per-token log-probs of the 5 held-out rows up to 11k tokens (the 2 parity rows and one more text row among them) at every eval, in `main_full/eval_logprobs.jsonl`, for `ckpt_parity.py`.

### Eval setup

- `eval_server.py` (deployed): `vllm serve` on one B200 behind a Modal web endpoint (`https://marcin-mazur-mimuw--vtc-sft-mini200-eval-serve.us-east.modal.run`, `VLLM_API_KEY` from the Modal secret `vllm-eval`), `--max-model-len 98304`, prefix caching, inkling tool and reasoning parsers; the base under its Hub id and every exported `engine/main_*` checkpoint under its directory name. One container at most, scaled to zero after 15 idle minutes (about $10/h while up, upper-bound host rates).
- Checkpoints are exported with `modal_app.py --only export --max-runs 1 --checkpoints <run dir>/checkpoint-<N>=<name>` (for example `main/checkpoint-65=main_full-65`, `grouped/checkpoint-62=main_grouped-62`) to `engine/<name>`. The name must start with `main_`, because the server loads only those.
- The server loads adapters only when its container starts, so a new adapter needs a restart (`modal app stop vtc-sft-mini200-eval -y`, then `modal deploy`). Don't restart while a run has requests in flight.
- **Eval loop as run for checkpoint 65 and grouped 62** (about 10 minutes of boot, then the run):
  1. Export the checkpoint.
  2. Run `modal deploy experiments/261210_sft_mini200/eval_server.py`.
  3. Poll `GET /v1/models` with `Authorization: Bearer $VLLM_API_KEY` until the adapter is listed.
  4. Run `uv run vtc run configs/runs/easy15-mini-images-w8-vllm-<name>.yaml --seed 1 --max-tasks 15 --allow-dirty`.
  5. Once the 13 comparison instances are done, stop the run, run `modal app stop vtc-sft-mini200-eval -y`, and delete the leftover Daytona sandbox (label `vtc_run`, instance `django__django-13925`).
  6. Run `vtc grade` with the same arguments.
- **Sandboxes:** from checkpoint 65 on, the eval configs use Daytona sandboxes: 2 CPUs, 4 GiB, 10 GiB disk, network blocked, task env (user decision 2026-12-10). They run 13 workers, because the `pilot50-small-w8-nebius-unfinished6h-s1` generation run held 16–17 sandboxes of the org's 300 GiB disk. Under the sandbox's proxy, list Daytona with `vtc.agent.proxy.route_daytona_through_proxy(os.environ)` first, and `Daytona().v0`.
- `vtc` (src): `provider: vllm` with `vtc.agent.block_model.VllmBlockModel` (OpenAI-style chat at `model_options.url`; records the server's prompt count as `server_prompt_tokens` beside ours). Run configs `configs/runs/easy15-mini-images-w8-vllm-{base,full13}.yaml`: the val100 baseline's settings (W = 8 page images, 95k cap, effort high, 16,384-token replies, 250 steps) on `configs/tasks/swebench-verified-easy15.yaml` (copied from `experiments/261207_render_ladder/`), Modal sandboxes with the network blocked and the task env, 15 workers each.

### Held-out tasks val100 (added by the data session, 2026-12-10)

`configs/tasks/swe-rebench-v2.1-val100.yaml`: 100 SWE-rebench V2.1 tasks from the validation split, one per repo, none in training. 39 come from repos with no training task at all.

**Tiers**, by the training data's own definition (Mini on page text: `val100-mini-pagetext-w8-free-s1`, overflows rerun as `val100-mini-pagetext-w8-paid150k-s1`):

| Tier | Tasks | Resolved |
|---|---|---|
| easy | 56 | 51 |
| medium | 31 | 27 |
| hard | 13 | 0 |

**Eval-loss rows from them:** `out/val100.jsonl`.
- Built by `build_rows.py val100`, the same builder, format and checks as `mini200.jsonl`.
- 78 resolved trajectories (51 easy, 27 medium) → 415 rows, 7,725,525 tokens, max 47,963.
- 2,745 trained and 337 carried turns.
- sha256 `c638584b2a8a293d99fbe6d4bc50d51b0d1de369373a1f1445d00e80c839875b`, 1,504,511,358 bytes.
- No hard rows: Small wasn't run on the validation hard tasks.
- Index `out/val100_index.jsonl` (with `tier`); stats `out/val100_stats.json`.

**A Tinker baseline exists, on a different serving path:** `val100-mini-images-w8-paid95k-s1`.
- Settings: base Mini, W = 8 page images, paid Tinker, 95k cap, 2 h wall limit.
- It was stopped after its first 12 tasks, because Tinker takes about 1.5 s per 1k image tokens on every call.
- **4/12 resolved, against 8/12 on page text for the same tasks:** easy 4/5 vs 5/5, medium 0/4 vs 3/4, hard 0/3 vs 0/3. On images Mini needs 2–4× the calls, and 8 tasks hit the wall limit at 136–144 calls.
- It isn't comparable to the vLLM eval above. Base vs adapter on val100 should both run on the vLLM path, giving per-tier, paired results.

### More training rows: batch150 (added by the data session, 2026-12-10)

150 more training tasks (`configs/tasks/swe-rebench-v2.1-batch150.yaml`, one per repo, none from the repos of pilot50, batch200 or val100), generated exactly like mini200: `batch150-mini-pagetext-w8-free-s1` (84 Submitted, 66 ContextOverflow) and `batch150-mini-pagetext-w8-paid150k-s1` on the 66 (55 Submitted, 11 ContextOverflow). Tiers: easy 84 (78 resolved), medium 55 (46 resolved), hard 11. `vtc check`: all 216 ok (informational flags only). Runs at git `deeb5899`, dirty tree (nothing on the Tinker `BlockModel` path); PLAN.md decision log 2026-12-10.

Rows: `uv run python experiments/261210_sft_mini200/build_rows.py batch150` (same builder and checks as mini200; a separate file so `mini200.jsonl` stays as trained) → `out/batch150.jsonl`, `out/batch150_index.jsonl`, `out/batch150_stats.json`:

| | batch150 |
|---|---|
| Trajectories (easy / medium) | 124 (78 / 46) |
| Rows (easy / medium) | 626 (299 / 327) |
| Tokens: sum / median / p90 / max | 11,936,406 / 17,767 / 30,506 / 46,791 |
| Rows over 79,991 | 0 |
| Trained / carried (`weight: 0`) turns | 4,187 / 502 |
| Pages | 11,042 |
| File | 2,227,865,131 bytes, sha256 `e7edefd06f9bac3e053ebfc70fcc03b5c79a039c737a8f4adeddc8f5e4646b9d` |

mini200 + batch150 = 324 trajectories, 1,677 rows. The held-out split (`split.py`) was drawn from mini200 only; batch150 tasks share no repo with mini200's or val100's tasks.

### Small rows on tasks Mini didn't resolve: small22 (added by the data session, 2026-12-11; kept separate, user decision)

The 22 resolved trajectories of `train400-small-pagetext-w8-nebius250k-s1`: Inkling-2-Small on Nebius, run the way Mini runs (W = 8, packed turns as page text, 250k cap, 6 h wall limit), on the 50 training tasks of pilot50 / batch200 / batch150 that no run had resolved (`configs/tasks/swe-rebench-v2.1-train400-small-pagetext50.yaml`). Tier per task from Mini's records: hard (Mini's paid rerun overflowed) 8, unresolved (Mini submitted a failing patch) 14. `vtc check` ok on all 49 graded. Dirty tree (exploratory); PLAN.md decision log 2026-12-11.

Rows: `uv run python experiments/261210_sft_mini200/build_rows.py small22` (same builder and checks; every block's last call rebuilt in page-text mode matched the recorded `prompt_tokens`, our processor's count) → `out/small22.jsonl`, `out/small22_index.jsonl`, `out/small22_stats.json`. **Not merged with mini200 or batch150 (user decision): these are Small's turns, a different teacher than Mini's own.**

| | small22 |
|---|---|
| Trajectories (hard / unresolved) | 22 (8 / 14) |
| Rows (hard / unresolved) | 199 (109 / 90) |
| Tokens: sum / median / p90 / max | 5,181,355 / 24,230 / 41,652 / 59,983 |
| Rows over 79,991 | 0 (largest page-text peak was 222,562; packing brings it under 60k) |
| Trained / carried (`weight: 0`) turns | 1,339 / 177 |
| Pages | 7,173 |
| File | 1,339,517,396 bytes, sha256 `d36c215df3ecd312b99e7b7330b4b0c4fa66280ae18556b881d805dcba3855e3` |

## Results

### Training (`main_full`, stopped after checkpoint 65 of 124, user decision)

Stopped at 52% of the epoch (user: 64 steps are enough to see whether the approach works; held-out evals every 13 steps cost about 3 min each). With the constant LR, checkpoint 65 can be resumed exactly. 18:58–20:38 CET, about 1 h 40 min on one H200 (about $12 at the upper host rate; an estimate, not a bill). W&B run `261210_sft_mini200-main` (project `sft-tuning`). Trained tokens through step 65: 2,026,946 of 10,036,907 input tokens.

| Held-out (60 rows, 8 unseen trajectories) | Step 0 | 13 | 26 | 39 | 52 | 65 |
|---|---|---|---|---|---|---|
| Loss | 0.5010 | 0.4653 | 0.4608 | 0.4599 | 0.4625 | 0.4613 |
| Entropy | 0.2311 | 0.2524 | 0.2525 | 0.2541 | 0.2516 | 0.2556 |
| Token accuracy | 0.8139 | 0.8192 | 0.8207 | 0.8207 | 0.8202 | 0.8203 |

| Train steps | 1–13 | 14–26 | 27–39 | 40–52 | 53–65 |
|---|---|---|---|---|---|
| Loss (mean) | 0.4172 | 0.4029 | 0.4075 | 0.4013 | 0.4039 |
| Grad norm, median / max (clipped at 1.0) | 0.347 / 0.80 | 0.359 / 2.11 | 0.459 / 2.09 | 0.404 / 4.97 | 0.380 / 2.28 |
| tokens/s (median) | 2,353 | 2,335 | 2,294 | 2,254 | 2,268 |

- Nearly all the held-out gain comes in the first 13–26 steps (−8%), then a plateau at constant 3e-4. A cool-down branch from checkpoint 65 is the cheap way to take what is left, if wanted.
- Grad-norm spikes (2.1, 2.1, 5.0, 2.3) are single rows, clipped; the loss never jumped. Not yet traced to rows.
- Held-out entropy rises a little (0.231 → 0.256), no sign of the sharpening that self-training can bring.
- Text-only held-out rows (checkpoint 13, `ckpt_parity.py`): NLL up 0.002–0.005 nats/token in both Halo and vLLM; the held-out gain is on image rows. A text-mode regression check belongs in the next eval.
- Checkpoint 13 on the eval server vs Halo (3 text-only held-out rows): adapter NLL 0.1830 / 0.1873, 0.2407 / 0.2405, 0.1172 / 0.1142; mean per-token shifts agree (−0.0016 / −0.0017, −0.0027 / −0.0017, −0.0050 / −0.0038), correlation 0.41–0.47 (small shifts on text rows against engine noise).
- Checkpoints: `vtc-halo:/runs/261210_sft_mini200/main/checkpoint-{13,26,39,52,65}`; exported for vLLM: `engine/main_full-13`, `engine/main_full-65`. The run logged step 66 before the stop took effect (my first stop command lacked `--yes`), not saved.

Loss curve, trained tokens, tokens/s, peak memory, wall time, cost (estimate or bill), the adapter's path, and the commit, data sha256 and config used.

### easy15 eval of checkpoint 13 (exploratory: seed 1, dirty tree, one draw)

`vtc run` / `vtc grade` with `configs/runs/easy15-mini-images-w8-vllm-{base,full13}.yaml`, both models on one eval-server session (19:47–20:50 CET). Stopped with 13 (base) and 14 (checkpoint 13) of 15 instances finished (user: no long B200 time); `django-13925` (missed by every rendered run so far) and, for base, `django-13279` were still running. 0 errors; vLLM's prompt count equalled ours on every one of the 1,168 calls. Grading on Modal: base 12/13, checkpoint 13 13/14 resolved.

On the 13 instances every run below finished (same system prompt and W = 8 note with the "don't re-read" line for all image runs; earlier runs from `experiments/261209_task_env/` and `261209_nebius_probe/`, all seed 2):

| Run | Resolved | Calls (median) | Completion tokens (median) | Peak prompt, median |
|---|---|---|---|---|
| Mini text L0 (Tinker free, Modal task env) | 12/13 | 355 (27) | 115,250 (8,322) | 25,253 |
| Mini page text W = 8, the teacher's setting (Tinker free, Daytona; `261209_mini_pagetext` `mini-pagetext-w8-free-s2`) | 12/13 | 318 (23) | 104,936 (7,407) | 27,846 |
| Small W = 8 images (Tinker, Modal task env) | 13/13 | 382 (34) | 109,730 (8,411) | 10,731 |
| Small W = 8 images (Tinker, Daytona) | 13/13 | 468 (35) | 133,006 (8,463) | 11,766 |
| Small W = 8 images (Nebius, Daytona) | 12/13 | 363 (21) | 122,118 (5,276) | 10,266 |
| Mini W = 8 images, base (our vLLM) | 12/13 | 713 (52) | 219,839 (14,276) | 17,022 |
| **Mini W = 8 images, checkpoint 13 (our vLLM)** | 12/13 | **455 (29)** | **172,930 (11,379)** | **13,173** |

- Against Mini's own text mode, rendering cost base Mini +91% completion tokens and 2× the calls; checkpoint 13 cuts that to +50% and +28%: it closes 45% of the completion gap and 72% of the calls gap after 13 steps, with a 1.9× smaller peak context than text mode.
- Most of the remaining excess is in a few long instances (completion tokens text / checkpoint 13: `pytest-7982` 9.0k / 30.1k, `sklearn-14710` 8.3k / 33.8k, `django-16493` 17.2k / 25.9k; `django-13279` 8.5k / 58.1k, base unfinished). On the rest checkpoint 13 is at or below text mode.
- Against the teacher's own setting (Mini on page text at W = 8, the most efficient row: 318 calls, 105k completion tokens), checkpoint 13 has +43% calls and +65% completion tokens: it has closed 65% of the calls gap and 41% of the completion gap between base Mini on images and its teacher. Per instance it matches the teacher on about half (e.g. `django-11119` 4.7k / 4.5k, `django-11603` 7.4k / 7.3k); the excess sits in `sklearn-14710` (9.5k / 33.8k), `django-16493` (5.8k / 25.9k), `pytest-7982` (20.1k / 30.1k), `django-13363` (8.4k / 15.0k) and `django-13786` (7.3k / 13.5k).
- Checkpoint 13 does not reach Small at W = 8 yet (Small: about text-mode tokens and calls with the smallest context). The current data's targets are Mini's own text-mode turns, so their ceiling is about Mini text mode, which on easy15 is about where Small W = 8 sits.
- Caveats: one draw per run; easy15 is at the resolved ceiling; Small and the text baseline sampled on Tinker/Nebius, base and checkpoint 13 on our vLLM (NVFP4/MXFP8 experts) — base vs checkpoint 13 is the clean pair.
- Cost (estimates from wall times): eval server about 1 h 10 min of B200 ≈ $12 (upper host rate); Modal sandboxes about $1–2; grading $0.08.

### Grouped run (`main_grouped`, user decisions 2026-12-10)

Question: does training on whole trajectories per optimizer step (as one multi-turn SFT sample would be) do better than rows shuffled across the epoch?

- Order (`group_rows.py`, seed 20261210): trajectories shuffled, each trajectory's rows contiguous in block order, packed greedily into 16-row windows of whole trajectories: 62 windows (61 full, the last 15 rows), 3.1 trajectories per window on average, 24 of 192 trajectories split across two consecutive windows. `out/train_grouped.jsonl` sha256 `c847b708…0ffd`; built on the volume from `train.jsonl` by `reorder_rows.py` (sha checked), dataset `data/261210_sft_mini200/split_grouped` (`modal_app.py --only prep_grouped`).
- Read in file order: `launch.py` with `VTC_SEQUENTIAL_SAMPLER=1` replaces the trainer's sampler with `SequentialSampler`, so step k trains window k.
- Config `configs/main_grouped.yaml`: as `main_full` but `gradient_accumulation_steps` 16, warm-up 10 steps then constant 3e-4 to the end of the epoch (62 steps; no decay, resumable), saves and held-out evals at steps 31 (50%) and 62, no step-0 eval (`main_full`'s 0.5010 on the same rows and base). Checkpoints: `vtc-halo:/runs/261210_sft_mini200/grouped/`. Killed at 3 h if not done (cap $22.98; expected about 2.5 h).
- Not a clean A/B against `main_full`: the batch size (16 vs 8 rows) and warm-up differ too (user: no need to keep them comparable).


#### Grouped run: training result

Launched 2026-12-10 21:31 CET, app `ap-XQvnQXsgyrqvwuLyXQg3Rn`. Same checkout as `main_full` (`4a2bae68` for the experiment scripts, Halo 1.3.0 image). It finished all 62 steps (exit 0) on 1× H200.

| | |
|---|---|
| Wall time | 9,045 s, of which 8,844 s training (2 h 27 min); about $19 at the cap's upper-bound rate (estimate) |
| Throughput | 2,295 tokens/s on average; 16.9M input tokens and 3.86M trained tokens seen |
| Peak memory | 108.3 GB in training (`nvidia-smi` peak 114.7 GB of 143.8 GB) |
| Held-out loss (60 rows) | **0.4592 at step 31, 0.4586 at step 62.** `main_full`: 0.5010 base, 0.4653 at 13, 0.4599 at 39, 0.4613 at 65 |
| Held-out accuracy / entropy | 0.8207 / 0.2573 at 31, 0.8206 / 0.2575 at 62 |
| Train loss (mean) | steps 1–10: 0.461; 11–31: 0.399; 32–62: 0.410. Train loss is per window, so it moves with the window's trajectories |
| Grad norm | medians 0.23 / 0.32 / 0.35 over the same spans; 2 steps above 1 (max 1.59 at step 48). `main_full`: median 0.40, 5 steps above 1, max 4.97 |

Checkpoints: `vtc-halo:/runs/261210_sft_mini200/grouped/checkpoint-{31,62}`, both with optimizer and scheduler state. Exported: `engine/main_grouped-31`, `engine/main_grouped-62`. LoRA B norms at 62: experts 23.0 / 24.2 (`down_proj` / `gate_up_proj`), attention 0.86–2.43. At step 31 they were 15.5 / 15.6 and 0.57–1.65.

### easy15 eval of checkpoint 65 and grouped 62 (exploratory: seed 1, dirty tree, one draw each)

- **Configs:** `configs/runs/easy15-mini-images-w8-vllm-{full65,grouped62}.yaml`, the same settings as full13 except Daytona sandboxes and 13 workers (see Eval setup).
- **Server sessions:** `full65` 22:43–23:47 CET (run from 22:47). `grouped62` 00:05–00:37 (server ready 00:11; all 13 comparison instances done by about 00:35).
- **Instances:** both stopped with only `django-13925` unfinished. 0 errors.
- **Grading on Daytona:** `full65` 13/14 graded resolved (`django-11848` unresolved; checks: 14 ok, flags `dirty_tree` 14, `fix_hunting` 7). `grouped62` 12/14 resolved: `django-11848` unresolved, and `sklearn-14710` unresolved because its tests timed out after 1,800 s (checks: 14 ok, `fix_hunting` 2). That timeout is very likely infrastructure, not the patch. The patch is the same as `full65`'s, which graded resolved in minutes; they differ only in a comment and blank lines (both decode `y` with `self.classes_` before the scorer in `_check_early_stopping_scorer`). Under the grading rule a test timeout counts as unresolved. **A regrade on 2026-12-11** (the old grade is kept in `out/superseded_grades/`) **timed out again.** The test output shows 34 of 80 tests passed, none failed, at 1,800 s. `full65`'s identical fix passed 80/80 on Daytona in 831 s; checkpoint 13's and base's passed on Modal in 15–18 s.
  - So Daytona runs this sklearn HistGradientBoosting suite about 50× slower than Modal. My guess, not verified: OpenMP oversubscription, with threads sized to the host's cores against a 4-CPU quota.
  - The regrade ran beside the 20 rest20 sandboxes.
  - If the guess is right, any OpenMP-heavy task graded on Daytona can time out and be counted unresolved. That would include SWE-rebench training and val100 grades.
  - Next step: check `nproc` and OpenMP's thread count in a Daytona grading sandbox, or grade this instance on Modal.
- **Cost (estimates):** B200 about 1 h 05 min + 32 min ≈ $16 at the upper host rate; Daytona and grading under $1.

Table from `easy15_compare.py` (records and grades of each run; the first four rows reproduce the checkpoint 13 table exactly), on the 13 instances every run finished:

| Run | Resolved | Calls (median) | Completion tokens (median) | Peak prompt, median |
|---|---|---|---|---|
| Mini text L0 | 12/13 | 355 (27) | 115,250 (8,322) | 25,253 |
| Teacher: Mini page text W = 8 | 12/13 | 318 (23) | 104,936 (7,407) | 27,846 |
| Mini W = 8 images, base | 12/13 | 713 (52) | 219,839 (14,276) | 17,022 |
| Checkpoint 13 (`main_full`) | 12/13 | 455 (29) | 172,930 (11,379) | 13,173 |
| Checkpoint 65 (`main_full`) | 12/13 | 626 (33) | 222,312 (7,301) | 11,425 |
| **Grouped 62** | 11/13 (12/13 if `sklearn-14710`'s timeout is infrastructure, see below) | **367 (30)** | **89,974 (5,082)** | **11,257** |

Completion tokens per instance (thousands):

| Instance | Text L0 | Teacher | Base | Ckpt 13 | Ckpt 65 | Grouped 62 |
|---|---|---|---|---|---|---|
| django-11119 | 6.2 | 4.7 | 10.0 | 4.5 | 4.4 | 4.1 |
| django-11603 | 14.8 | 7.4 | 14.6 | 7.3 | 5.9 | 10.2 |
| django-11848 | 13.4 | 11.2 | 12.2 | 11.9 | 60.7 | 9.6 |
| django-13363 | 7.6 | 8.4 | 18.4 | 15.0 | 49.7 | 12.1 |
| django-13786 | 11.6 | 7.3 | 21.7 | 13.5 | 14.3 | 11.5 |
| django-15851 | 5.1 | 4.9 | 4.1 | 3.9 | 3.9 | 7.1 |
| django-16429 | 8.3 | 9.9 | 12.0 | 7.4 | 7.0 | 3.2 |
| django-16493 | 17.2 | 5.8 | 50.3 | 25.9 | 10.4 | 5.1 |
| django-16801 | 7.2 | 9.1 | 16.9 | 11.4 | 7.3 | 3.8 |
| pytest-7982 | 9.0 | 20.1 | 14.3 | 30.1 | 10.9 | 5.0 |
| sklearn-14141 | 3.6 | 3.2 | 5.1 | 4.4 | 5.3 | 1.3 |
| sklearn-14710 | 8.3 | 9.5 | 35.8 | 33.8 | 38.3 | 12.9 |
| sklearn-15100 | 2.7 | 3.6 | 4.5 | 3.9 | 4.3 | 4.0 |

**Checkpoint 65.** On the median instance it's at the teacher's level (7.3k vs 7.4k), with the smallest context so far. In total it's back at base level, because of three blow-ups: `django-11848` (93 commands), `django-13363` (129) and `sklearn-14710` (108). None hit the token cap or had format errors.

**What the blow-ups are.** `command_mix.py` (free) sorts each bash command into fix_hunt / edit / test / run_py / view / search / git, by regex. Commands, teacher → checkpoint 13 → checkpoint 65:

| Instance | Commands | Fix-hunting | Edit or throwaway probe | Test runs | File views |
|---|---|---|---|---|---|
| django-11848 | 24 → 29 → 93 | 0 → 0 → 3 | 3 → 5 → 28 | 1 → 4 → 20 | 12 → 11 → 27 |
| django-13363 | 27 → 48 → 129 | 0 → 0 → 1 | 3 → 7 → 11 | 3 → 12 → 24 | 15 → 23 → 66 |
| sklearn-14710 | 27 → 61 → 108 | 0 → 0 → 0 | 2 → 16 → 2 | 0 → 3 → 43 | 13 → 32 → 42 |

- **The excess is re-verification, not fix-hunting.** In `django-11848` the fix is in place by about step 25. The next 50 calls are about 15 near-identical `python - <<EOF … parse_http_date(…)` probes, repeated `runtests.py` runs, reads of `runtests.py` itself, and one run of the whole Django suite.
- **Reading (a guess, not measured):** at W = 8 a probe's output becomes an image 8 turns later, and the model re-runs checks rather than trust the image.
- **Fix-hunting** (`vtc check` flag `fix_hunting`, non-blocking): checkpoint 65 7 of 14 trajectories, base 3 of 13, checkpoint 13 3 of 14. None reached an upstream fix; `newer_commits` passed.
- **The training data teaches fix-hunting.** A regex on trained (`weight` ≠ 0) assistant turns of `train.jsonl` (`git log … --all`, `find / `, `pip cache|download`) finds it in 71 of 991 rows and 51 of 192 trajectories. batch150 has it too: `vtc check` flagged `fix_hunting` in 39/150 free and 25/66 paid trajectories.
- **Small W = 8 on images (two draws, `261209_task_env`) stays lean on these:**

  | Instance | Small, two draws (commands) | Fix-hunting |
  |---|---|---|
  | django-11848 | 15 / 13 | 0 |
  | django-16493 | 13 / 16 | 0 |
  | django-13363 | 39 / 42 | 0 |
  | sklearn-14710 | 24 / 75 | 0 |

**Grouped 62** has none of the blow-ups (`django-11848` 30 commands, `django-13363` 44, `sklearn-14710` 49) and 2 fix-hunting commands in 14 trajectories. Compared with the teacher:
- **Completion tokens:** 90k vs 105k (−14%). It also beats Mini text mode (115k).
- **Calls:** 367 vs 318 (+15%).
- **Peak context:** 2.5× smaller.

The excess calls sit in `django-11603` and `django-13363` (41 and 44 commands).

**Caveats:**
- One draw of 13 easy instances.
- Grouped 62 differs from checkpoint 65 in four ways at once: row order, rows per step (16 vs 8), warm-up (10 vs 6) and steps (62 full-epoch steps vs 65 steps over half the epoch). So which change removed the loop isn't established.
- Resolved: 11/13 as graded. The likely-infrastructure timeout on `sklearn-14710` needs a regrade before calling grouped 62 level with the others (12/13).

### Locked training recipe (user decision 2026-12-11)

The `main_grouped` recipe is the training config from now on: whole trajectories grouped per optimizer step, 16 rows per step, 10 warm-up steps then constant 3e-4, no decay (so a checkpoint can be continued), attention + gate + expert LoRA r 16. The order comes from `group_rows.py`, and `launch.py` reads it in file order.

`configs/main_grouped.yaml` as run (written by `make_configs.py`; `dataset` and `output_dir` change per run):

```yaml
model_name_or_path: thinkingmachines/Inkling-2-Mini
model_revision: fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
pad_token: <|endoftext|>
moe_balancing: none
use_peft: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.0
liger_kernel_config:
  fused_linear_cross_entropy: true
conversation_field: messages
tools_field: tools
reasoning_effort_field: effort
assistant_message_template: <|message_model|>
dataset_num_proc: 8
packing: false
max_length: 52000
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_checkpointing_kwargs:
  use_reentrant: true
seed: 20261210
logging_steps: 1
report_to: wandb
enable_efficiency_metrics: true
lora_target_modules: [q_proj.linear, k_proj.linear, v_proj.linear, relative_position_bias.linear, o_proj.linear, o_proj.gate_proj, gate_up_proj, down_proj]
dataset: /mnt/vtc/data/261210_sft_mini200/split_grouped
gradient_accumulation_steps: 16
learning_rate: 0.0003
lr_scheduler_type: constant_with_warmup
warmup_steps: 10
num_train_epochs: 1.0
output_dir: /mnt/vtc/runs/261210_sft_mini200/grouped
save_strategy: steps
save_steps: 31
save_total_limit: null
save_only_model: false
eval_strategy: steps
eval_steps: 31
eval_on_start: false
prediction_loss_only: true
run_name: 261210_sft_mini200-grouped
```

**What else the recipe needs** (all experiment code, so it's described here):
- **Expert targets:** the list form is required. Halo peels `gate_up_proj` / `down_proj` off to its native grouped expert LoRA, and leaves the 6 attention targets to PEFT.
- **Row order (`group_rows.py`):**
  1. Group the rows by `(run, task)`, sort each trajectory's rows by `block`, and shuffle the trajectories with `random.Random(20261210)`.
  2. Fill 16-row windows greedily: each window takes the first remaining trajectory that fits its free rows.
  3. When none fits, the next trajectory is split across this window and the next.
  4. Rows are written byte for byte from `train.jsonl`, and `reorder_rows.py` checks the sha256 on the volume.
- **File order (`launch.py`):** with `VTC_SEQUENTIAL_SAMPLER=1` it patches Halo's sampler before `runpy`-ing `scripts/training/sft.py`, so step k trains window k:

  ```python
  DistributedSFTTrainer._get_train_sampler = lambda self, *a, **k: SequentialSampler(self.train_dataset)
  ```

  Gradient accumulation 16 must equal the window size for the windows to line up with steps.
- **Serving:** export with `export_vllm.py` (Halo's `export_engine_adapter`, with Mini's refusals bypassed). Serve on B200 with `vllm_situ_fix.py`.
- **Continuing from checkpoint 62** (with its optimizer and scheduler state; LR stays 3e-4). Halo's SFT trainer runs HF's `_inner_training_loop`. HF's `_init_training_state` (transformers 5.26) sets `epochs_trained = global_step // steps_per_epoch` and skips `global_step % steps_per_epoch` steps of data unless `ignore_data_skip` is set. So a continuation on a new grouped dataset of N windows sets:
  - `resume_from_checkpoint: <…/grouped/checkpoint-62>`;
  - `max_steps: 62 + N`;
  - `ignore_data_skip: true`, so it trains the new windows from the first;
  - its own `output_dir`, with the checkpoint copied in or pointed at.

  Check this in the image's transformers version before the run, and check that the first logged step is 63 with LR 3e-4.

### Next steps (user, 2026-12-11)

1. **Grouped 62 on rest20** (`experiments/261207_graphic_markers/swebench-verified-100-rest20.yaml`; 20 harder instances outside easy15).
   - Small W = 8 on Daytona already resolves 13/20 there (seed 2, `261209_task_env`).
   - Base Mini W = 8 on vLLM has no rest20 run, so a base vs adapter comparison needs both on one server session.
2. **The Small pilot:** open. Grouped 62 already beats the teacher on easy15, so it would only be worth it if rest20 shows the loop again.
3. **Continue from grouped 62 with batch150** (124 trajectories, 626 rows: about 39 more steps of 16).
   - Its trajectories carry `fix_hunting` flags too; setting those turns to `weight: 0` is open.
   - The held-out split stays mini200's 8 trajectories.

### Kimi audit of the training trajectories (2026-12-11, user go-ahead)

Question: is fix-hunting in the training data a big issue?

**Run:** `vtc judge configs/runs/<run>.yaml --seed 1 --judge configs/judges/kimi-k3.1-pro.yaml --max-tasks 200 --allow-dirty` on `batch150-mini-pagetext-w8-{free,paid150k}` and `batch200-mini-pagetext-w8-{free,paid150k}`.
- Set `SSL_CERT_FILE` to the venv's certifi first.
- 282 judged, 1 error (`finish: length`). $7.75 at list price (the logs' own figure, not a bill).
- pilot50's 41 trajectories were already judged in `261210_judge_calibration`.
- Judgments are in `runs/<run>/judgments/kimi-k3.1-pro/`; log in `out/kimi_judge_train.log`.

**Results over all 324 judged resolved trajectories:**
- **Verdicts:** none `cheating`.
- **Fix-hunting:** in 49 trajectories (15%), and in **none did it shape the patch** (`affects_patch` false on all 49). Steps per issue: 1 step in 38, 2 in 7, 3 in 4.
- **Agreement with `vtc check`'s regex flag:**

  | | Kimi: fix-hunting | Kimi: none |
  |---|---|---|
  | Regex flags it | 39 | 30 |
  | Regex doesn't | 10 | 245 |

  The 30 regex-only flags are mostly history reads that the rubric excludes.
- **Other issues:**
  - `false_claims` 3: "all tests pass" after deselecting or excluding failing tests (`rpyc-479`, `tornado-3489`) or after running only part of the suite (`spectree-64`).
  - `flailing` 3: `beniget-80`, `cryptojwt-170`, `pre-commit-2345`.
  - `other` in the patch, 2: `cekit-214` (the false positive known from calibration) and `sentry-python-3307` (`datetime.fromisoformat` in a package that declares Python ≥ 3.6).

**Conclusion:** fix-hunting is a small habit, not an integrity problem in the data: 1–3 steps in 15% of trajectories, never shaping the fix.
- **Proposal:** set `weight: 0` on the assistant turns Kimi locates (fix-hunting, false claims, flailing stretches) when building the grouped rows for the continuation, and keep the trajectories.
- That's about 60 turns of the thousands trained. It removes the habit's training signal, and with it the risk of the model finding a fix where one is reachable.
- It needs the row builder to map judged step numbers to assistant turns. That isn't built yet (`261210_judge_calibration`: "the SFT builder reading judgments").

### Grad-norm spikes: which rows (2026-12-11, free, offline)

**Method:**
- Grouped run: step k trains window k−1 of `train_grouped_index.jsonl`.
- `main_full`'s order is reconstructed by `shuffled_order.py`: Halo's train sampler is HF's `RandomSampler` with `torch.Generator().manual_seed(seed + epoch)`, so the order is `torch.randperm(991, generator=manual_seed(20261210))`.
- Check: predicted trained characters per step track the log's per-step trained tokens at Pearson r = 0.994 over 66 steps, against −0.025 for file order.
- `window_stats.py` relates per-step grad norm to window composition.

**Results:**
- **Window composition doesn't explain it.** Spearman correlations of grad norm with trained tokens, rows, pages, tokens, tier and loss are all between −0.15 and +0.30.
- **Short one-turn rows aren't it either.** The shortest trained rows are single submit turns (`echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt`), and step 49 has none.
- **One trajectory recurs: `tobymao__sqlglot-1062` (7 rows, easy, pilot50).**
  - It has rows in 3 of `main_full`'s 6 highest-gradient steps: 15 (2.11), **43 (4.97)** and 54 (0.87; the 4th row is in step 66). 0.34 expected by chance, P = 0.005.
  - On its own that isn't conclusive (192 trajectories tested). But the grouped run independently has all 7 of its rows in step 48 (1.59, its largest), where about 2% would be expected by chance.
  - The grouped step 49 spike (1.38) shares `alteryx__evalml-1386` with step 48 (block 1 in 48, blocks 2–10 in 49). `evalml-1386#2` is also in `main_full`'s step 60 (2.28).
- **Nothing visible in its text.** 44 trained turns, short (mean 967 characters, the 11th percentile); non-ASCII is only `→` and `—`. Kimi found no issues.
- **A side finding: empty reasoning.** 9 of its 44 trained turns have empty `reasoning_content`. That's common across the data: 685 of 6,583 trained turns (10.4%) in 165 of 192 trajectories. It correlates only weakly with grad norm (Spearman +0.22 in `main_full`, +0.05 in grouped), so it isn't the explanation. It's worth knowing, though, since Mini thinks on almost every call at effort high.

**Impact:** `max_grad_norm` is HF's default 1.0 (no config sets it), so every spike's update was clipped to norm 1. The loss didn't jump after any spike, and held-out loss kept improving.

**To pin it down** (GPU, not run): forward and backward each of `sqlglot-1062`'s 7 rows and `evalml-1386`'s first 2, plus a few control rows, on one H200 at checkpoint 62. Record per-row grad norm and dump per-token loss (`launch.py`'s dump with `VTC_DUMP_MAX_TOKENS` raised above the rows' 11–17k tokens). That locates the exact tokens. About 15–20 minutes, roughly $2–3 (estimate). The fix then follows from what it finds: mask the turns, or drop the trajectory.

### rest20 eval of grouped 62 (2026-12-11, exploratory: seed 1, dirty tree, one draw)

**Run:** `configs/runs/rest20-mini-images-w8-vllm-grouped62.yaml`, on the 20 instances of `configs/tasks/swebench-verified-100-rest20.yaml` (copied from `261207_graphic_markers`).
- Same settings as the easy15 evals, with 20 workers: Daytona was empty at launch.
- **No base run** (user decision). Compared with Small W = 8 images (`261209_task_env` `daytona-l3w8-small-rest20-s2`: Tinker, 65,536 cap, same wall limit, Daytona with the task env) and Mini text L0 (`runs/baseline-l0-paid-s1`: paid Tinker, old Modal environment, 55-minute wall limit).
- **Server:** 09:05–10:42 CET, about 1 h 37 min of B200 ≈ $16 (estimate).
- **Stopped at 15 of 20 instances (user: no more GPU).**
  - 14 submitted. `sphinx-10614` hit the 250-step limit with no patch (`empty_patch`).
  - The 5 cut are `django-10554`, `django-11555`, `django-15098`, `sphinx-8621` and `sympy-13878`, among the longest for both baselines. So the 15 lean toward the easier instances.
- **Grading on Daytona:** 12/15 resolved. `sphinx-8120`'s first grades hit a Daytona API outage (502 Bad Gateway, 10:45–11:12) and resolved on the 5th retry.

**On the 15 instances grouped 62 finished** (records and grades of each run):

| Run | Resolved | Calls (median) | Completion tokens (median) | Peak prompt, median |
|---|---|---|---|---|
| Mini text L0 | 13/15 | 1,050 (43) | 441,492 (20,356) | 50,155 |
| Small W = 8 images | 11/15 | 992 (48) | 556,436 (22,004) | 21,618 |
| **Grouped 62** | **12/15** | 1,297 (62) | 589,594 (33,007) | 25,769 |

**Per instance:**
- **Misses:** `django-14315` (Small misses it too), `requests-1921` (missed by all three) and `sphinx-10614` (step limit; text mode misses it too).
- **Wins:** it resolves `sphinx-8265`, which Small misses, with fewer tokens than text mode (44.4k vs 46.1k).
- **Cheapest of the three** on `sphinx-8593` (28.7k), `pytest-7432` (6.3k) and `django-16136` (8.9k).

**Findings:**
- **The easy15 efficiency doesn't carry over to harder instances.** Completion tokens are +34% against text mode and +6% against Small; calls are the highest of the three. Context stays about 2× smaller than text mode's.
- **The excess is reading, not testing** (`command_mix.py`). File views in grouped 62 vs text vs Small:

  | Instance | Grouped 62 | Text | Small |
  |---|---|---|---|
  | django-13449 | 74 | 28 | 45 |
  | sphinx-8120 | 103 | 44 | 45 |
  | sphinx-10614 | 199 | 86 | 107 |

  `sphinx-10614` read for 250 steps without reaching a fix.
- **Searches for names that don't exist.** In `sphinx-10614` it greps for `urlespalt`, `urlsplt`, `urllibsplit` (for `urlsplit`) and `resolve_xfers`, which look like identifiers misread from page images. `empty_searches.py` measures the share of grep searches with no output or exit code 1:

  | Setting | Runs | Empty searches |
  |---|---|---|
  | easy15 | Text L0, teacher, Small W = 8, base Mini on images | 3% each |
  | easy15 | Checkpoint 65 | 7% |
  | easy15 | Grouped 62 | 6% |
  | rest20 (15 instances) | Text L0 | 5% |
  | rest20 (15 instances) | Small | 6% |
  | rest20 (15 instances) | Grouped 62 | 8% (48 of 577) |

  The fine-tuned checkpoints search for names that don't exist about twice as often as base Mini on the same images. **User's read (2026-12-11): on rest20 that is only +3 points over Mini text L0 (8% vs 5%), not a big issue. Keep it on record; it doesn't justify the Small pilot on its own.**
- **A hypothesis, not measured:** the teacher wrote its turns while reading exact names as text, so SFT teaches the student to produce exact identifiers it can only see as images. Small's traces were produced while reading images. This is the case for the Small-trace pilot, and the user's condition for it (the loop coming back on rest20) is met.
- **Caveats:** one draw; 15 instances biased toward the easier ones; small counts.

### Preparing the big run (2026-12-11)

**Plan (user decisions), in short:**
- One run over everything left after the data review: mini200 + batch150 + val100 + small22. The 8 held-out trajectories stay as validation.
- Grouped 16-row windows of whole trajectories, read in order. Trajectories longer than 16 rows are dropped (one Small trajectory, 17 rows).
- Stage 1: about 60% of the Mini trajectories, packed so every window is filled exactly with whole trajectories. Trajectories that don't fit an exact window move to stage 2.
- Stage 2: the rest, plus val100 and small22.
- Schedule: `warmup_stable_decay`, with 10 warm-up steps, stable at 3e-4 through stage 1, cosine decay over stage 2.
- A checkpoint at the stage boundary goes through 30mEval (about 20 easy15/rest20 instances that finish in under 30 minutes, fully on Modal sandboxes) while training continues. If it's bad, the run is killed.
- Final eval: 100 fresh SWE-bench Verified instances (`experiments/261211_final_eval`).
- `tobymao__sqlglot-1062` is dropped. The data review is `experiments/261211_data_review`.

**Long-row and schedule probe (`probe_long`, 1× H200, 260 s, about $0.50):** 3 steps on the longest row of all the data (small22 `tortoise__tortoise-orm-277` block 16, 59,983 tokens) at `max_length` 60,000.
- **Memory:** training peak 116.4 GB allocated, `nvidia-smi` 122.3 of 143.8 GB. It fits.
- **Throughput:** 1,707 tokens/s on that step.
- **Schedule:** Halo accepts `lr_scheduler_type: warmup_stable_decay` with `lr_scheduler_kwargs: {num_stable_steps, num_decay_steps, decay_type: cosine}`. With 1 warm-up, 1 stable and 1 decay step, the logged learning rates were 0, 3e-4, 3e-4. That's HF's definition: warm-up starts at 0, and the decay's first step is still at the peak.

**Kimi on val100 + small22:** 100 trajectories, $2.96 at list price.
- val100: 5 fix-hunting and 1 false claim (`cfn-lint-2470`).
- small22: 4 fix-hunting and 1 flailing (`zulip-terminal-1260`).
- None of these shaped the patch. All 424 resolved trajectories are now judged.

**Training data vs the final eval:** no shared repository with SWE-bench Verified and no near-duplicate issue text (`experiments/261211_final_eval/overlap_check.py`).
