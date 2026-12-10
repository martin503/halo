# Halo change: per-message loss weight (`weight: 0 | 1`) for SFT rows, VLM path first

Hand-off spec for an agent that changes Halo. Written 2026-12-09 from `packages/vtc/`; nothing here is implemented yet.

**Before touching Halo, read the repo-root `AGENTS.md` and `CLAUDE.md` in full and follow them** (this spec was written without loading them). Keep the change small and modular. Never edit the root `pyproject.toml` or `uv.lock`. Update the matching `agent-docs/` pages.

## Why we need it

Our SFT rows (Inkling-2-Mini LoRA, image rows, Halo's VLM data path) contain assistant turns that must stay in the context but must not be trained:

1. **Block rows (W = 8).** A trajectory is cut into rows, one per block of turns that see the same image prefix. Each row after the first carries the previous block's last assistant turn as plain context (it was trained in the previous row). Today every assistant turn of a VLM row trains, so that turn trains twice: about 1 turn in 8. Row builder: `packages/vtc/experiments/261209_mini_pagetext/rows.py` (each row records `carried_turns`).
2. **Reading-task rows.** A question is appended after a full agent context (dozens of assistant turns); only the final answer should train. On the VLM path `train_on_last_assistant_only` is refused (`halo/trainers/sft_rules.py`: "train_on_last_assistant_only is not implemented on the VLM path (all assistant turns train)"), so today every context turn would train.

A per-message weight covers both, and is more general than `train_on_last_assistant_only`.

## Data format

An optional key on **assistant** messages, following OpenAI's chat fine-tuning format:

```json
{"role": "assistant", "content": "", "reasoning_content": "...", "tool_calls": [...], "weight": 0}
```

- `weight: 1` or absent: the message trains as today.
- `weight: 0`: the message stays in the rendered context, token for token, but contributes no loss.
- Any other value, or `weight` on a non-assistant message: reject the row loudly (a clear error naming the row), don't coerce.
- A row in which every assistant message has `weight: 0` trains nothing: reject it (or drop it with a counted warning, matching how Halo treats other untrainable rows; pick whichever Halo already does).
- The rendered prompt must not change: the chat template must not see or render the key (strip it before rendering if a template could).

## Semantics to get right

- **Labels come from a token-level marker search, not from messages.** `halo/data/completion_spans.py` (`resolve_completion_spans`, `build_training_labels`) finds spans from `assistant_message_template` to a terminator, and can split one turn into several spans (`_resumed_spans`, injected blocks, segment closers). The weight must map from message to **all** spans of that message, not from the k-th span to the k-th message.
- **Inkling 2 writes one assistant message as several segments:** `<|message_model|><|content_thinking|>…<|end_message|>`, then `<|message_model|>bash<|content_invoke_tool_json|>{…}<|end_message|>`, then `<|content_model_end_sampling|>` (template at `thinkingmachines/Inkling-2-Mini` revision `fcd43a4`, wrapped in `{% generation %}`). A robust mapping is required: for example, render per message boundaries (character or token offsets of each message in the rendered text) and assign each span to the message it falls in. Assert that every span lands in exactly one assistant message.
- Images, image placeholders and their tokens are unaffected (already masked).
- `num_unmasked_output_tokens_seen` and the token metrics (`halo/trainers/metrics/token_metrics.py`) must reflect the masked turns.

## Where (pointers, not prescriptions)

- VLM rows: `halo/data/pipeline/vlm_rows.py` (`normalize_vlm_conversation` keeps every key a message carries; `build_vlm_history`, `build_vlm_row_processor`, `prepare_vlm_dataset`).
- VLM collator: `halo/data/collators/vlm.py` (`_render`, `_build_labels` → `build_training_labels`).
- Spans and labels: `halo/data/completion_spans.py`; turn terminators: `halo/data/turn_markers.py`.
- Rules and config: `halo/trainers/sft_rules.py`, `halo/configs/sft.py`.
- Docs: `agent-docs/training-methods/sft.md`, `agent-docs/data/collators.md`.
- Text path (`DataCollatorForCompletionOnlyLM`, packing, padding-free, tree packing, offline tokenization in `halo/data/preprocessed/`): we don't need it now. Either support the key there too, or **refuse rows carrying `weight` on paths that don't support it**. Never silently train a `weight: 0` turn.

## Acceptance

1. **Unit tests (CPU), Inkling 2 template**, on a row like ours: system, user with image parts, several assistant turns with `reasoning_content` and a bash tool call, tool messages, one assistant turn with `weight: 0` in the middle and one at the start:
   - the labels of each `weight: 0` turn are all `-100`, and every token of every other assistant turn (thinking, tool-call segment, end-of-sampling marker, whatever is trained today) keeps exactly its current label;
   - the rendered `input_ids` are identical with and without the key;
   - a row with no trainable turn is rejected or dropped as specified;
   - `weight: 2`, `weight: 0.5` and `weight` on a user message raise.
   - Derive expected labels independently (e.g. from per-message token counts of the rendered template), not by calling the code under test.
2. **The existing tests pass** (Halo's own test suite in its Docker image; known environment failures excepted, see Halo's docs).
3. **One real check in the image:** an Inkling-2-Mini image row with one `weight: 0` turn through `examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml` (a few steps, or the collator alone if no GPU): `num_unmasked_output_tokens_seen` equals the row's trained tokens computed by hand.

## Related open check (do it in the same pass if cheap)

Decision log 2026-12-09 (`packages/vtc/PLAN.md`, Halo fused-loss row): on a 19k-token Inkling-2-Mini row, the 1.3.0 image's Halo trained 199 tokens per step and our checkout (with fix #355) 475, "apparently the reasoning". Confirm which segments of an Inkling 2 assistant turn are trained now (thinking, tool call, `<|content_model_end_sampling|>`) and report it; the tests above should pin that behaviour.

## Report back

What changed (files), the data format as implemented, test results, and the real-check numbers. Nothing in `packages/vtc/` needs to change for this; we will set `weight: 0` in `rows.py` once it lands.

## Implementation and results (2026-12-09/10)

**Status:** implemented in the checkout (uncommitted) and checked in the Halo image (hopper-1.3.0, this checkout mounted; git `710c6d09`, dirty). Run 1 (`out/cpu.run1.json`, mounted diff `b02c79b5`): ruff check and format pass on the 10 changed files; the CPU real check passes. Tests rerun (`out/tests.json`): all 15 new tests pass; no failure is the change's (below). H200 run (`out/gpu.json`, mounted diff `b02c79b5`, the same code as run 1): `num_unmasked_output_tokens_seen` is 392 after step 1 and 784 after step 2, the hand count per step.

**Data format as implemented:** `weight` on an assistant message, the integer 0 or 1, absent = 1. The VLM row map (`build_vlm_history`) raises naming the message position and role on any other value (`true`, `0.0`, `0.5`, `2`), on a weight on a non-assistant message, and on a row whose every assistant message weighs 0 (rejected, not dropped: Halo raises on malformed row data in the VLM row map, and drops rows only for run-dependent limits such as `max_length`). Arrow's `null` padding counts as no weight. The key rides in the mapped row's `fields_json` (no schema change) and is stripped before every VLM render, so no template sees it. `train_on_completions_only: false` with a weighted row raises in the collator. The text path (`render_conversation`: padded, packed, padding-free, tree rows, text self-distillation, the offline chat bake) and the offline `--is_vlm` bake refuse any row carrying `weight`.

**Mechanism** (`VLMDataCollator._mask_unweighted_messages`): each run of weight-0 assistant messages becomes a character range of the rendered row, its edges read off renders of message prefixes, each required to be a prefix of the full render (a template that rewrites earlier turns raises). The rendered text is tokenized on its own with offsets; its k-th completion span is paired with the k-th span of the processor's ids (image expansion writes no marker or terminator; a pair with different tokens raises). Spans inside a range are masked whole; a span crossing a range edge raises, except that its closing token may lie past the end.

**Files:** `halo/data/conversation.py` (key, `validate_message_weights`, `reject_message_weights`), `halo/data/vlm_render.py` (strip before render, `resolve_unweighted_ranges`), `halo/data/completion_spans.py` (`mask_spans_within_ranges`), `halo/data/collators/vlm.py`, `halo/data/pipeline/vlm_rows.py`, `halo/data/chat_render.py`, `halo/data/preprocessed/tokenization.py`, `halo/trainers/sft_rules.py` (the VLM refusal of `train_on_last_assistant_only` points at `weight`), `tests/common/models.py` (Inkling-2-Mini pinned at `fcd43a4`), new `tests/cpu/data/test_vlm_message_weights.py`; docs `agent-docs/data/dataset-formats.md#message-weights` (format), `agent-docs/data/collators.md#message-weights` (mechanism), `dataset-preparation.md`, `training-methods/sft.md`. 264 lines added, 20 removed; `scripts/docs/check_links.sh` passes.

**Tests** (`tests/cpu/data/test_vlm_message_weights.py`): Inkling-2-Mini's real processor on a row with system, user + image, four bash calls with reasoning, tool replies (two with images), a final answer, weights `(0, -, 0, 1, -)`: the unweighted trained pieces equal hand-written turn strings, `input_ids` are identical with and without weights, the weighted labels equal the unweighted ones with turns 1 and 3 masked, and the trained count equals the hand-tokenized turns 2, 4, 5. Refusals (2, 0.5, true, user message, all-zero row, text path, offline bake, completions-only off), a template that rewrites earlier turns, and the span pairing on hand-built ids (an image expanded outside spans, a closing token past the range, a span across an edge, a rewritten span). All pass in the image (tests rerun below).

**Open check (which Inkling 2 segments train):** this checkout trains a whole assistant turn, i.e. `<|message_model|><|content_thinking|>…<|end_message|>` + each `<|message_model|>bash<|content_invoke_tool_json|>…<|end_message|>` (or the answer's `<|content_text|>` segment) + `<|content_model_end_sampling|>`. v1.3.0 has no segment closer in `completion_spans.py` (added in `dbfe106a`), so there the thinking segment of every turn is an unclosed span and trains nothing; only the last segment and the end marker train. On the len19k row (19,155 tokens) on the host (transformers 5.26, exploratory): 475 trained tokens with the checkout's span bounds, 199 with the segment closer off, matching the decision log's 475 vs 199. Fix #355 is not the cause.

**Real check** (collator alone, CPU, in the image, run 1): `real_check.py` builds the collator through `prepare_raw_vlm_split` from `configs/weight_len19k.yaml` (the 1-GPU LoRA recipe with the row's fields, packing off, `max_length` 24000) on `data/weight_len19k.jsonl` (`build_row.py`: len19k row 0, first assistant turn `weight: 0`). The count by hand uses transformers' `{% generation %}` assistant mask (no Halo span code): 83, 83, 83, 85, 88, 53 tokens per assistant message. Collator: **392 trained tokens weighted (hand 392), 475 unweighted (hand 475)**, same 19,155 `input_ids` both ways. 392 is what `num_unmasked_output_tokens_seen` adds per step for this row.

**Tests rerun** (`--only tests`, app `ap-LTUkozVg0KgUl0zVvdwtFe`, 32 cores, xdist, mounted diff `7c7e8d05`: the code of run 1 plus this README section, which I had appended to the repo-root README.md by mistake; reverted since): pytest -m cpu on `tests/cpu/data`, `tests/cpu/config`, `tests/cpu/conventions` and the 31 other CPU test files importing a changed module, interrupted at 68 min at 99% (one unrelated test still running: `test_one_document_flash_varlen[mistral4-reentrant]`). **5,742 passed, 17 failed, 9 errors, 170 skipped, 7,485 subtests passed. All 15 tests of `test_vlm_message_weights.py` pass.** The 26 failures and errors:
- 9 errors, `test_release_version_in_sync.py`: the app doesn't mount `packages/`, and the test reads `packages/whitehalo/pyproject.toml` (environment).
- 1, `test_stated_versions_match_their_pins`: it read "transformers 5.26" in the misplaced README section above (my mistake, fixed by the revert; not rerun).
- 8, the known environmental conventions failures: `test_gloo_harness` ×5, `test_host_peak_rss`, `test_references_resolve`, `test_ep_grad_scoring[gpt_oss]` (cosine 0.9999).
- 8, `test_fsdp2_mixed_image_rows.py` (Nemotron-H tower gradient vs single process, relative difference 0.0027 and 0.0014 against 1e-5): the test feeds precomputed `input_ids`/`labels` to the trainer and runs none of the changed code (no collator, render, span search or weight); not rerun on the base commit, so whether it fails there too is unchecked.
- Wall time: single dataset-map tests took up to 2,323 s (`test_the_gemma4_bake_labels_its_rows_as_the_runtime_collator_does[unpacked]`), probably 32 xdist workers each running dataset worker pools on 32 cores; run 1 with 16 workers had reached 95% in about 42 min. Don't raise the worker count for these areas.

**Real check on the H200** (`--only gpu`, app `ap-PY92EMHr0EW3hd38oRnnIo`): `python scripts/training/sft.py /exp/configs/weight_len19k.yaml`, the model from the vtc-halo volume's cache, offline: step 1 logs `num_unmasked_output_tokens_seen: 392`, step 2 784 (loss 0.3051 both steps; the cosine warm-up holds the learning rate at 0 then 6.25e-06), `train_runtime` 51.97 s. **392 per step equals the hand count (475 − 83, the first turn weighted 0).**

**Commands** (from `packages/vtc`, `SSL_CERT_FILE` set to the venv's certifi bundle, Modal credentials in the environment): `uv run python experiments/261209_halo_message_weight/build_row.py`, then `uv run modal run experiments/261209_halo_message_weight/modal_app.py --only cpu` (run 1: hub seed, ruff, `real_check.py`, pytest), `--only tests` (hub seed + pytest -m cpu -v, 32 cores, interrupted by `timeout -s INT 68m` so the summary prints), `--only gpu` (`scripts/training/sft.py` on one H200). `uv run python …/modal_app.py --only <run>` prints the plan and cost cap without spending. The scripts are gitignored; this README holds what they do.

**Spend** (estimates from wall times at modal.com's list rates, not Modal's bill): run 1 (16 cores, 64 GiB) ran into its 45 min timeout, about $2.85; the tests rerun (32 cores, 64 GiB, pytest 4,095 s) about $7.0; the H200 run (113 s wall) about $0.3. About $10 in all, within the approved caps ($2.85 + $7.59 + $1.77). A failed launch in between (no Modal token in the resumed session's sandbox) spent nothing.
