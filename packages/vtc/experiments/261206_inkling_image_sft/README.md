# 261206 Inkling-2-Mini image-row SFT smoke test

## Question

Does Halo train Inkling-2-Mini (LoRA) on SFT rows that hold images at all? Halo's docs verify image SFT for Inkling v1, not Inkling 2, and the Mini recipe was measured only on text rows (`agent-docs/models/inkling2.md#inkling-2-mini`). This is PLAN.md Phase 1.5, step 1. Row length and memory come after; here rows are short.

## Setup

- **Halo:** the `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image, its own Halo at `/workspace` (`python scripts/training/sft.py <config>`), not our checkout. Our branch is at `base_commit` `bbf58212` (Halo 1.3.0 + `competition/`), so they match. The `competition` tip's later image-dataset fixes (Dec 4 15:00, Dec 5 00:23) are not in it; the rows avoid the Dec 4 case, a text-only row first in a JSON-text column (every row here carries images).
- **GPU:** one Modal H200 per config (141 GB, no allocator cap), 45-minute timeout each. The model is cached first in the Modal Volume `vtc-halo` by a CPU function.
- **Config:** Halo's `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` (LoRA r16 on the text tower's attention, experts frozen, bf16, reentrant gradient checkpointing), changed for this test: our JSONL dataset, `packing: false` (the VLM path refuses packing), `max_length: 16384`, batch 1, no gradient accumulation, `max_steps: 6`, constant LR 1e-4, no saves, no eval, `report_to: none`, `model_revision: fcd43a4…`. Configs in `configs/`.
- **Rows** (`build_rows.py`, from git SHA `f9e499db` with a dirty tree: the uncommitted `src/` changes of the Phase 1 promotion). Pages rendered with `configs/render/plainindent-dejavu-12px-ls125-c40-v0.yaml` from `src/vtc/**/*.py` files of 40+ lines (8 files). Images as PNG `data:` URIs in `{"type": "image", "image": ...}` parts; the `messages` column is JSON text; `effort` column `high` (`reasoning_effort_field`).
  - `user_image`: user turn = the file's pages + format note + "List every function and class defined at the top level of this file, in order."; assistant turn = short `reasoning_content` + the AST answer. 8 rows.
  - `agentic`: system prompt + format note, user question about two files, then per file an assistant turn (`reasoning_content`, a `bash` tool call `cat -n <file>` with mapping arguments) and a `tool` turn holding that file's pages + "exit code 0", then a final assistant answer. `tools` column holds a mini-swe-agent-style `bash` schema. 8 rows.
  - Every row was rendered through Inkling's chat template and counted with its processor (`stats.json`): `user_image` 470–1,833 tokens (1–3 images), `agentic` 1,493–3,138 tokens (2–5 images).

## Commands

```bash
cd packages/vtc
HF_HOME="$TMPDIR/hf" uv run python experiments/261206_inkling_image_sft/build_rows.py
cd experiments/261206_inkling_image_sft
uv run --with modal python modal_app.py                       # dry run: plan and cost cap
uv run --with modal modal run modal_app.py --prefetch-only    # CPU: cache the model
uv run --with modal modal run modal_app.py                    # both configs, one H200 each
```

Outputs: `out/<config>.json` (return code, wall time, nvidia-smi peak memory) and `out/<config>.log`.

## Results

Run 2026-12-06 by the user from this directory (`modal run modal_app.py`), records in `out/`.

| Config | Return code | Steps | Train loss (mean of 6) | Step 1 (warm-up) | Steps 2–6 | Wall time (from `sft.py` start) | nvidia-smi peak |
|---|---|---|---|---|---|---|---|
| `user_image` | 0 | 6/6 | 0.4102 | 31.2 s | about 1 s each (train_runtime 36.83 s total) | 98.0 s | 60,162 MiB of 143,771 |
| `agentic` | 0 | 6/6 | 0.3416 | 27.9 s | about 1–1.5 s each (train_runtime 34.81 s total) | 92.0 s | 66,464 MiB of 143,771 |

- **Images reached the model as image tokens.** Halo's `num_attended_tokens_seen` equals our processor's per-row counts: `user_image` step 1 = 1,089 (row with 1,089 tokens), step 2 adds 1,833 (the 3-image row); `agentic` step 1 = 1,986, step 2 adds 3,138 (the 5-image row). So Halo's Inkling 2 processor path expanded every image into its patch tokens exactly as `vtc.render.tokens` counts them.
- **Trained tokens consistent with assistant turns only:** `num_unmasked_output_tokens_seen` 43 for the 1,089-token `user_image` row, 178 for the 1,986-token `agentic` row (reasoning, tool calls and answers).
- Gradients flow: `grad_norm` 2.1–12.1 (`user_image`), 1.5–3.9 (`agentic`).
- **Logged `entropy` (12.21 on every step) and `mean_token_accuracy` (0) are not meaningful:** 12.21 = ln(199,998), the entropy of all-zero logits over the vocabulary, while the loss is 0.2–0.7. The metric callback apparently sees no real logits (likely a fused loss that never materializes them). Not checked further; don't read these two metrics on this model.
- Warnings, all expected or harmless: "None of the inputs have requires_grad=True" from checkpointing the frozen vision tower; `modelopt` quantization unknown (the release's config, dequantized at load); "no test split, using first 100 samples as test" (eval is off here; a real run needs its own test split).

## Conclusion

Halo 1.3.0 trains Inkling-2-Mini LoRA on image rows, both as user-turn images and as images inside tool messages next to native tool calls, on one H200. Next: row length vs memory (PLAN Phase 1.5 step 2).
