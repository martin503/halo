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
