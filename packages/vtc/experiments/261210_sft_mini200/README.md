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
- Checkpoints are exported with `modal_app.py --only export --checkpoints main_full/checkpoint-<N>` to `engine/main_full-<N>`.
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

