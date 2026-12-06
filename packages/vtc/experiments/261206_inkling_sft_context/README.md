# 261206 Inkling-2-Mini SFT: row length vs GPU memory

## Question

How long an image row can Halo train for Inkling-2-Mini (LoRA, EP1, one GPU)? Halo refuses CP, TP and PP for Mini, so one row must fit on one GPU, and Halo SFT trains every assistant turn of a row in one pass: a whole agent trajectory is one row, as long as the trajectory. Halo's only measurement is on text rows with the allocator capped at 94 GiB (9,843 tokens at 91.5 GiB, 12.8k out of memory). PLAN.md Phase 1.5, step 2. Step 1 (images train at all) passed in `261206_inkling_image_sft`.

## Setup

- **Halo:** the image's own Halo 1.3.0 (`hopper-1.3.0` on H200, `blackwell-1.3.0` on B300), `python scripts/training/sft.py <config>` in `/workspace`. Model from the Modal Volume `vtc-halo` filled by `261206_inkling_image_sft`'s prefetch (revision `fcd43a4`).
- **Config:** as in `261206_inkling_image_sft` (Halo's `inkling2-mini-1gpu-lora.yaml`: LoRA r16 on the text tower's attention, experts frozen and dequantized to bf16, reentrant gradient checkpointing; no packing, batch 1, no accumulation), with `max_length: 70000` and `max_steps: 3`. No allocator cap (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).
- **Rows** (`build_rows.py`, from git SHA `f9e499db`, dirty tree): one agentic row per length, repeated 3 times (step 1 warms up). Shape: system prompt with the format note, a user task, then turns of (assistant `reasoning_content` of about 40 words + a `bash` tool call `cat -n <file>`, tool reply holding that file's pages rendered with `plainindent-dejavu-12px-ls125-c40-v0` + "exit code 0"), and a final assistant answer. Files: Halo's `halo/**/*.py` over 4 kB, in sorted order (used only to fill memory; the rows are not published). Token counts from Inkling's processor (`data/stats.json`):

| Row | Tokens | Images | Assistant turns | GPU |
|---|---|---|---|---|
| `len11k` | 11,095 | 11 | 3 | H200 |
| `len19k` | 19,155 | 21 | 6 | H200 |
| `len26k` | 26,272 | 29 | 8 | H200 |
| `len33k` | 33,352 | 38 | 12 | B300 |
| `len50k` | 50,048 | 57 | 19 | B300 |
| `len64k` | 64,723 | 75 | 24 | B300 |

## Commands

```bash
cd packages/vtc
HF_HOME="$TMPDIR/hf" uv run python experiments/261206_inkling_sft_context/build_rows.py
cd experiments/261206_inkling_sft_context
uv run --with modal python modal_app.py         # dry run: plan and cost cap ($20.97 if every run times out)
uv run --with modal modal run modal_app.py      # all six runs in parallel, 30-minute timeout each
```

Outputs: `out/<row>.json` (return code, out-of-memory flag, wall time, nvidia-smi peak) and `out/<row>.log`.

## Results

Run 2026-12-06 (`modal run modal_app.py`, app `ap-zbtQLKHiut3FhoewJLwrdD`), records in `out/`. Step times from the tqdm lines; step 1 includes warm-up.

| Row | Tokens | GPU | Result | nvidia-smi peak (MiB) | Step 1 | Steps 2–3 | Train loss per step |
|---|---|---|---|---|---|---|---|
| `len11k` | 11,095 | H200 | 3/3 steps | 105,106 of 143,771 | 43.2 s | about 5 s each | 1.298, 1.246, 1.179 |
| `len19k` | 19,155 | H200 | 3/3 steps | 135,918 of 143,771 | 44.9 s | about 10 s each | 0.7352, 0.7233, 0.6926 |
| `len26k` | 26,272 | H200 | **out of memory** in step 1 | 126,976 | — | — | — |
| `len33k` | 33,352 | B300 | 3/3 steps | 212,551 of 275,040 | 95.8 s | about 13–14 s each | 0.436, 0.4293, 0.4075 |
| `len50k` | 50,048 | B300 | 3/3 steps | 271,921 of 275,040 | 51.7 s | about 22 s each | 0.3354, 0.3308, 0.3233 |
| `len64k` | 64,723 | B300 | **out of memory** in step 1 | 257,122 | — | — | — |

- Every passing run trained the whole row: `num_attended_tokens_seen` per step equals the row's processor count (1.11e+04, 1.916e+04, 3.335e+04, 5.005e+04). Trained (assistant) tokens per row: 81, 199, 432, 702.
- **Both failures are the full-vocabulary logits.** The failing allocation is in `modeling_inkling2_loop.py` line 757, the logit softcap `torch.tanh(hidden_states / self.softcap) * self.softcap`, and its size is exactly one fp32 `[tokens, 199,998]` tensor: 19.58 GiB at 26,272 tokens (26,272 × 199,998 × 4 B = 19.57 GiB), 48.24 GiB at 64,723 tokens (48.22 GiB). At the failure, PyTorch held 123.00 GiB (H200, 139.81 total) and 230.99 GiB (B300, 267.70 total).
- The logits are built for every position, though only 81–702 tokens per row are trained (0.7–1.4 % of the row). Halo refuses Liger's fused linear cross-entropy for Inkling 2 (its head softcaps the logits and truncates the vocabulary, `halo/model_loading/liger/cross_entropy.py`) and under a multimodal wrapper (`agent-docs/optimization/liger-kernels.md`), so it uses Liger's plain cross-entropy over materialized logits.
- Rough cost from the records' wall times (not Modal's bill): 338 s of H200 and 529 s of B300, about $2, plus container start-up.

## Conclusion

On one GPU, Halo 1.3.0 trains Inkling-2-Mini LoRA image rows of **at least 19,155 tokens on H200 (26,272 runs out of memory)** and **at least 50,048 tokens on B300 (64,723 runs out of memory)**. The full-vocabulary fp32 logits (about 0.75 GiB per 1,000 tokens per copy) are what runs out, not the model's own activations. Computing the head only at trained positions would remove almost all of it. That is a Halo change, not tried here.

## Possible fix (not done): logits only at trained positions

If real trajectories don't fit, this is the Halo change to make. With `train_on_completions_only`, only assistant tokens carry labels (81–702 of 11k–50k tokens per row here), but the Inkling 2 head builds `[tokens, 199,998]` fp32 logits at every position, then softcaps them (`modeling_inkling2_loop.py` line 757 allocates another full copy). Selecting the hidden states at positions whose shifted label is not `-100` before the head (`lm_head`, vocabulary cut to `unpadded_vocab_size`, softcap), then computing the loss on those rows only, gives the same loss and gradients and shrinks the logits by the trained fraction. Liger's fused linear cross-entropy is not an option as Halo stands: it refuses a softcapped or vocabulary-cut head and a multimodal wrapper (`halo/model_loading/liger/cross_entropy.py`).

- **Where:** a model-agnostic seam in Halo's SFT loss path. transformers' `logits_to_keep` accepts an index tensor on many heads, so the head itself may need no change; check that Inkling 2's forward takes it. Keep metrics (`entropy`, `mean_token_accuracy`) on the kept rows, which also fixes their current meaningless values on this model (see `261206_inkling_image_sft`).
- **Gain:** depends on the trained fraction. Here 0.7–1.4 % of positions; real effort-high trajectories carry much more reasoning, so less. Should be measured with the same sweep.
- **Cost:** a Halo change under its house rules: tests that fail when it breaks, CPU tests and a GPU test in the image, the doc page updated, and a check that the loss is bit-for-bit equal to the full-logits path.
