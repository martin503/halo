# Nebius Token Factory probe: does it serve Inkling-2-Small the way Tinker does?

**Question.** Before generating Small traces on Nebius Token Factory (OpenAI-style chat, base64 images) instead of Tinker (token-level prompts we build ourselves), check: (1) whether Nebius resizes images, (2) whether the chat template and tool calls come out the same, (3) whether reasoning is returned and past reasoning is kept in the prompt, plus the reasoning effort, prefix caching on image prompts, and the context limit.

**Method.** Compare Nebius's reported `usage.prompt_tokens` with the Inkling processor's count of the same chat (`vtc.render.tokens`, revision `fcd43a4`, same template rendering as `TinkerProvider`). Exploratory. `src/` at `710c6d09`, clean tree (the scripts here are untracked). 2026-12-09.

- Endpoint `https://api.tokenfactory.nebius.com/v1/chat/completions`, model `thinkingmachines/Inkling-2-Small`, key from `NEBIUS_TF_API_KEY`, temperature 1.0, plain `httpx`.
- Conversion of template messages to OpenAI messages (`probe.py: to_openai`): image placeholders become `image_url` parts with `data:image/png;base64,…` in order; assistant thinking goes in `reasoning_content`; tool-call arguments are sent as a JSON string (`json.dumps`); tool messages carry `tool_call_id` and, after the finding below, `name`.
- Run with `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1` (mini-swe-agent writes its config dir on import):
  - `uv run python experiments/261209_nebius_probe/probe.py synthetic`: 15 requests (text, effort, tool call, past thinking, images 1200×800 / 1210×805 / 2400×3200 (twice) / 4000×4000 of drawn text rows, an image in a tool message, prompt logprobs).
  - `cd experiments/261209_nebius_probe && uv run python gap.py`: 6 variants that locate a token gap in past tool calls; then one inline test renaming the tool to `run_shell_command_in_sandbox` (9 tokens).
  - `uv run python experiments/261209_nebius_probe/probe.py replay --calls 6`: exact prompts of `daytona-l3w8-small-s2` (Small, W = 8 whole-turn pages 12 px / 1.25, `experiments/261209_task_env/`), rebuilt with `block_model.BlockTurnModel.prepare` from the stored text trajectory (config `261209_task_env/configs/daytona-l3w8-small.yaml`, seed 2), sent with the bash tool; compared with the `prompt_tokens` recorded on Tinker. Calls: the first two calls with images and the last call of `django__django-11119` and `django__django-11603`.
- Spend: 87,953 prompt tokens (13,696 cached), 1,360 completion tokens, about $0.02 at list prices (estimate from tokens).

## Results

Model listing (`GET /v1/models?verbose=true`): `thinkingmachines/Inkling-2-Small`, context 1,048,576, **quantization fp4**, $0.30 / $0.06 cached / $1.00 per 1M, limits 2,000,000 tokens/min and 1,000 requests/min, region eu-west2 (FR).

| Check | Local | Nebius | Verdict |
|---|---|---|---|
| Text, default effort | 32 | 32 | same |
| `chat_template_kwargs.reasoning_effort = 0.98765` (renders 1 token longer) | 33 | 32 | numeric effort ignored (or rounded); default 0.9 used |
| `chat_template_kwargs.reasoning_effort = "none"` (2 tokens shorter) | 30 | 30 | named levels reach the template; no reasoning returned |
| Top-level `reasoning_effort: "low"` | 32 | 32 | not distinguishable by count (0.2 and 0.9 are equal length) |
| Fresh request with the bash tool | 128 | 128 | same; reply has `finish_reason: tool_calls`, a parsed `tool_calls` entry (`{"command": "ls -la"}`) and `reasoning_content` |
| Past tool call + thinking in `reasoning_content` | 196 (171 without thinking) | 194 | **thinking kept**; −2 explained below |
| Same, thinking in `reasoning` | 196 (171) | 169 | thinking dropped: use `reasoning_content` |
| Images 1200×800, 1210×805, 2400×3200, 4000×4000 | 634, 685, 4,834, 10,034 | same | **no resizing**, also off the 40 px grid and at 10k patches |
| 2400×3200 again | | cached 4,736 of 4,834 | caching works on image prompts |
| Image in a tool message | 792 | 789 | accepted; −2 of it is the past tool call (below), **1 token unexplained**. W = 8 puts no images in tool messages; L1 would. |
| `prompt_logprobs`, `return_tokens_as_token_ids` | | `None` | no token-ID check possible |

Every reply carries `reasoning_content` (except effort none).

**The gap in past tool calls (`gap.py`).** Plain text assistant turns match exactly (137 = 137). Per past tool call Nebius counts 2 tokens fewer (one call −2, two calls −4; argument formatting makes no difference: Nebius re-parses the JSON). Sending `name` on the tool message recovers 1 (−2 → −1): Inkling's template takes the tool message's header name from `message.name`, else by matching `tool_call_id` to a past call's `id`, and that lookup fails on Nebius (call IDs apparently rewritten). The remaining token is the tool name in the assistant's call header: with a 9-token tool name the gap is −9 (local 179, Nebius 170), with `bash` −1. So **Nebius renders a past call as `<|message_model|><|content_invoke_tool_json|>{"name":"bash","args":…}` instead of `<|message_model|>bash<|content_invoke_tool_json|>…`**, the format the model itself writes (Tinker raw replies). Not fixable from the request.

**Replay of real W = 8 prompts (with `name` on tool messages):**

| Instance | Message | Images | Text tool calls | Tinker | Local | Nebius | Cached |
|---|---|---|---|---|---|---|---|
| django__django-11119 | 18 | 7 | 1 | 4,757 | 4,757 | 4,756 | 0 |
| django__django-11119 | 20 | 7 | 2 | 5,297 | 5,297 | 5,295 | 4,736 |
| django__django-11119 | 70 | 28 | 6 | 12,111 | 12,111 | 12,105 | 4,096 |
| django__django-11603 | 21 | 7 | 1 | 5,972 | 5,972 | 5,971 | 0 |
| django__django-11603 | 23 | 7 | 2 | 7,863 | 7,863 | 7,861 | 0 |
| django__django-11603 | 157 | 70 | 5 | 28,199 | 28,199 | 28,194 | 0 |

Nebius = Tinker − (tool calls kept as text) on all 6. All 6 replies came back as parsed tool calls with `reasoning_content`.

## Conclusion

- Images, past thinking (`reasoning_content`), the effort default and tool-call parsing work as on Tinker. Images are not resized.
- One known deviation: each past tool call still in text form loses its tool-name header token (at W = 8: 1–7 calls per prompt; old turns are images and unaffected). Small sees a context 1 token per call off its own format. Stored trajectories are text and SFT rows are re-rendered with our template, so the training rows themselves are unaffected; only the generation context differs. Whether it changes behaviour needs an agent comparison (Small W = 8 on easy15: Nebius vs the Tinker/Daytona run, 14/15 with 533 calls).
- Tool messages must carry `name`.
- Caching is inconsistent: one consecutive pair hit 4,736 tokens, another 0 (likely different replicas). At 94% cached the rest20 W = 8 run would cost about $3.4 in prompt tokens at Nebius prices, uncached about $13.6 (estimates from that run's 45.2M prompt tokens). The cache rate must be measured on a real run before scaling.
- Nebius serves Small at fp4. The release ships NVFP4/MXFP8 experts; what Tinker serves is not known.

## Precision and Baseten (2026-12-09, from documentation, not measured)

- **Inkling-2-Small's native precision is NVFP4.** Hugging Face model card (`thinkingmachines/Inkling-2-Small`): "The model was pretrained, midtrained and post-trained in NVFP4, so this is the native precision for the model"; "We recommend the NVFP4 checkpoint for all use-cases"; MXFP8 has "a very marginal 1–2 percentage points gain". Nebius's `quantization: fp4` is most likely this checkpoint, not a lossy downgrade.
- **Tinker doesn't state the precision it samples Inkling-2-Small at** (models page: `thinkingmachines/Inkling-2-Small`, no suffix). Its serving tier names Inkling-Small IDs `…:sampling-nvfp4`. So "the precision we used with Tinker" is unknown; NVFP4 is the likely answer. Only Thinking Machines can confirm it.
- **Baseten:** the Model API catalog (docs.baseten.co, model APIs overview) doesn't list Inkling-2-Small; the library page offers it as a dedicated deployment, with no precision or pricing stated. A dedicated 594B deployment is billed per GPU-hour, so the $100 would last hours, not a data-generation run. Not a practical fallback unless Baseten adds it to Model APIs.
- **Nebius caching** (docs.tokenfactory.nebius.com/cached-tokens): automatic and best-effort, in blocks; a repeat "served by a different replica" misses; entries may be evicted "after only a few minutes"; `prompt_cache_key` "only helps route requests to the server that holds the cache". The easy15 run below doesn't set it.

## Agent comparison: Small W = 8 on easy15, Nebius vs Tinker (2026-12-09)

`configs/nebius-daytona-l3w8-small.yaml` is `261209_task_env/configs/daytona-l3w8-small.yaml` with `model_class: nebius_model.NebiusBlockModel` and Nebius prices; everything else identical (Daytona, network blocked, task env, effort high, 16,384 per reply, context capped at 65,536 like the Tinker run, seed 2; Nebius receives the per-call seed but its effect is unknown). `nebius_model.py` builds the same prompt as the Tinker class (same `prepare`), converts it with `nebius_chat.to_openai` (tool messages with `name`), sends `chat_template_kwargs.reasoning_effort: high`, retries HTTP 408/409/425/429/5xx and transport errors with backoff (5–240 s), and records Nebius's prompt count beside the local one. Run with `uv run python experiments/261209_nebius_probe/agent.py run configs/nebius-daytona-l3w8-small.yaml --seed 2 --max-tasks 15` (then `grade`), from `packages/vtc/`, `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1`. Compared by `experiments/261209_caveman/compare3.py`.

| | Tinker (`daytona-l3w8-small-s2`) | Nebius |
|---|---|---|
| Resolved | 14/15 (missed `django__django-13925`) | 14/15 (missed `django__django-11848`) |
| Calls | 533 | 489 |
| Prompt tokens sent (text mode) | 5,871,450 (12,573,206; 2.14×) | 5,615,715 (11,932,023; 2.12×) |
| Cached | 89.7% | 77.0% |
| Completion tokens | 157,770 | 187,677 |
| Reasoning: empty turns / median / mean chars when present | 25% / 444 / 863 | 23% / 434 / 1,106 |
| Peak prompt per instance, median / max | 12,142 / 28,199 | 11,240 / 29,847 |
| Wall time per instance, median | 344.1 s | 185.5 s |
| Cost (estimates) | Tinker $0.50 | Nebius $0.83 (run log, at $0.30 / $0.06 cached / $1.00); Daytona $0.59; grading $0.03 (Modal) |

Nebius's count was local − (tool calls kept as text) on 489/489 calls. 0 failed instances, 0 infrastructure errors.

**Conclusion:** no sign that fp4 or the dropped tool-name token breaks anything at this sample size: same resolved count (each run misses one of the two instances that flip between runs), similar compaction and peak context. Nebius's completion tokens are 19% higher, its mean reasoning per thinking turn longer (1,106 vs 863 characters) and its cache rate lower (77% vs 90%); one seed each, so not established. Cost per resolved instance here: about $0.06 on Nebius (estimate). `prompt_cache_key` was not set.

## `prompt_cache_key` (2026-12-09)

`configs/nebius-daytona-l3w8-small-cachekey.yaml` = the run above plus `prompt_cache_key` per call (first 32 hex of sha256 of the system prompt + issue, so one key per instance). Smoke: two identical calls, the second cached 5,248 of 5,295 tokens (the field is accepted). Full run, easy15, seed 2: 13/15 resolved (without the key 14/15; the misses flip between runs), Nebius $0.92, Daytona $0.81, grading $0.03 (estimates).

| | Calls | Prompt tokens (Nebius count) | Cached | Calls with no cache hit |
|---|---|---|---|---|
| no key | 489 | 5,613,761 | 4,326,528 (77.1%) | 58 (12%) |
| `prompt_cache_key` | 467 | 5,507,110 | 3,867,648 (70.2%) | 64 (14%) |

On the 13 instances both runs finished first: 86.4% vs 70.3%, and calls after the third with no cache hit 3% vs 10%. **The key doesn't help** (if anything it routes some calls to replicas without the prefix). Confounded by time: the runs were about three hours apart. Not used further.
