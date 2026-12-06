# 261206 SWE-bench Verified pilot: Inkling-2-Mini + mini-swe-agent on Tinker free

## Question

PLAN.md Phase 2, before fixing the harness. On Tinker's free variant (65,536-token context), at effort high, with mini-swe-agent v2.4.6: how much context do runs use, how often do they overflow, how long does an instance take, how often do replies hit the 16,384-token cap or loop, and what do sandboxes cost? Run twice, past thinking kept in the context and dropped, on the same 10 instances.

## Setup

- **Harness:** mini-swe-agent 2.4.6 (`mini-swe-agent[modal]==2.4.6` in `pyproject.toml`), its SWE-bench runner (`minisweagent.run.benchmarks.swebench.main`) with its `swebench.yaml` + `swebench_modal.yaml`, then `pilot.yaml`:
  - agent: step limit 250, no cost limit (Tinker free is $0), wall-time limit 3,300 s.
  - environment: SWE-ReX Modal sandbox on the official `docker.io/swebench/sweb.eval.x86_64.<id>` image, `cwd /testbed`, 60 s per command, 2 CPU + 4 GiB, sandbox lifetime 3,600 s.
  - system and instance prompts, observation template (10,000-character output cut) and format-error template: unchanged from `swebench.yaml`. Native tool calls with mini-swe-agent's `bash` tool, several calls per reply allowed.
- **Model** (`inkling_model.py`, class `InklingTinkerModel`):
  - Renders mini-swe-agent's message list through Inkling's own chat template (revision `fcd43a4`) with `tools=[BASH_TOOL]` and `reasoning_effort="high"` (0.9), tokenizes it, and samples on `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Sampling: temperature 1.0, max 16,384 new tokens per step, seed = 0 + call index.
  - Assistant history messages keep their tool calls with mapping arguments (the template refuses JSON-string arguments). `keep_past_thinking: true` also sends each earlier reply's `reasoning_content`; `false` drops it.
  - Reply parsing: the decoded reply is split on `<|message_model|>`. Each segment is `<|content_thinking|>…`, `<|content_text|>…` or `bash<|content_invoke_tool_json|>{"name":"bash","args":{…}}`, ending at `<|end_message|>`. Tool calls go through mini-swe-agent's own `parse_toolcall_actions`, so a reply without a tool call, or with bad JSON, gets its usual format-error message. A truncated reply (finish reason `length`) gets its truncation message.
  - **Context overflow:** a prompt of 65,536+ tokens, or a Tinker error mentioning context or length, ends the instance with exit status `ContextOverflow`. The 16,384 cap is not lowered as the context fills.
  - Each assistant message's `extra` holds the raw reply, finish reason, prompt and completion tokens, and sampling time.
  - Threads: one event loop per process owns the Tinker client; mini-swe-agent's worker threads submit to it.
- **Instances** (`select_subset.py`, `subset.json`): SWE-bench Verified (`princeton-nlp/SWE-bench_Verified`, test, 500 instances, 12 repos). The Phase 2 subset is 100 instances, allocated to repos in proportion (largest remainders), with a seeded shuffle within each repo (seed 20261206). That gives django 46, sympy 15, sphinx 9, matplotlib 7, scikit-learn 7, astropy 4, xarray 4, pytest 4, requests 2, pylint 2, and none from flask or seaborn. The pilot is 10 of those 100, drawn the same way (seed 20261207): `django__django-11179`, `django__django-11292`, `django__django-14500`, `django__django-15499`, `django__django-16429`, `matplotlib__matplotlib-24637`, `scikit-learn__scikit-learn-14710`, `sphinx-doc__sphinx-8593`, `sympy__sympy-22714`, `sympy__sympy-23413`.
- **Checks before any spend:** 4 offline tests of the reply parser and history conversion (`test_inkling_model.py`); two real Tinker free calls with a toy task (a tool call parsed into an action, then a second turn with a tool result in the history); the merged config resolves the model class and settings.
- Not graded yet: this pilot measures runs, not resolved rate.

## Commands

```bash
cd packages/vtc
uv run python experiments/261206_swebench_pilot/select_subset.py      # needs Hub access
uv run pytest experiments/261206_swebench_pilot
uv run python experiments/261206_swebench_pilot/pilot.py --mode keep --max-tasks 10 --dry-run
uv run python experiments/261206_swebench_pilot/pilot.py --mode keep --max-tasks 1     # smoke
uv run python experiments/261206_swebench_pilot/pilot.py --mode keep --max-tasks 10
uv run python experiments/261206_swebench_pilot/pilot.py --mode drop --max-tasks 10
```

Needs `TINKER_API_KEY` and Modal credentials in the environment. Output: `out/<mode>/preds.json` and `out/<mode>/<id>/<id>.traj.json`.

## Results

Run 2026-12-06 from `packages/vtc` (outside the Claude Code sandbox, which blocks Modal's gRPC), keep and drop in parallel, 5 workers each, git SHA `f9e499db` with a dirty tree. `django__django-11179` (keep) ran first alone as a smoke test. Not graded: "Submitted" means the agent submitted a patch, not that it resolves the issue.

**Per instance** (steps = model calls; peak prompt = largest prompt sent; span = first to last message):

| Instance | Keep: exit | steps | peak prompt | span | Drop: exit | steps | peak prompt | span |
|---|---|---|---|---|---|---|---|---|
| django__django-11179 | Submitted | 44 | 45,563 | 358 s | Submitted | 40 | 26,571 | 482 s |
| django__django-11292 | Submitted | 69 | 63,504 | 567 s | RepeatedFormatError* | 95 | 64,897 | 981 s |
| django__django-14500 | Submitted | 41 | 42,717 | 323 s | Submitted | 46 | 35,574 | 719 s |
| django__django-15499 | Submitted | 45 | 39,291 | 296 s | Submitted | 59 | 50,838 | 514 s |
| django__django-16429 | Submitted | 26 | 25,816 | 201 s | Submitted | 30 | 21,931 | 219 s |
| matplotlib__matplotlib-24637 | Submitted | 54 | 44,337 | 377 s | Submitted | 54 | 38,394 | 393 s |
| scikit-learn__scikit-learn-14710 | Submitted | 28 | 32,574 | 182 s | Submitted | 41 | 35,524 | 218 s |
| sphinx-doc__sphinx-8593 | ContextOverflow | 77 | 64,868 | 443 s | RepeatedFormatError* | 101 | 64,745 | 590 s |
| sympy__sympy-22714 | Submitted | 39 | 29,322 | 253 s | ContextOverflow | 93 | 62,679 | 518 s |
| sympy__sympy-23413 | ContextOverflow | 38 | 63,632 | 562 s | ContextOverflow | 150 | 65,257 | 3,243 s |

\* Both `RepeatedFormatError` exits are the context running out: their last three replies were cut at exactly prompt + reply = 65,536 tokens (finish reason `length`), so they had no tool call. `inkling_model.py` now ends such a reply as `ContextOverflow` (changed after this run).

**Per mode:**

| | Keep past thinking | Drop past thinking |
|---|---|---|
| Submitted | 8 / 10 | 6 / 10 |
| Out of context (ContextOverflow, plus the 2 RepeatedFormatError above) | 2 | 4 |
| Model calls | 461 | 709 |
| Completion tokens | 195,095 | 602,511 |
| Replies hitting the 16,384 cap | 0 | 12 (all in sympy__sympy-23413) |
| Replies cut at the context end | 2 | 9 |
| Format errors | 2 | 21 |
| Sampling time, sum | 3,023 s | 7,264 s |
| Instance span, median / max | 340 s / 567 s | 516 s / 3,243 s |

Same patch in both modes: django 11179, 14500, 15499, 16429 (identical text, different trajectories).

**Tinker free's context, measured:** the limit is on prompt + reply, 65,536 tokens. A reply is cut where the two sum to 65,536, and the server refuses prompts over 65,530 ("Input length (65531 tokens) exceeds the maximum allowed length (65530 tokens)"). `max_tokens` (16,384) is not checked against the context: prompts of 63,504 and 64,868 tokens were accepted with it. So the cap doesn't shrink the usable prompt.

Smoke run details (`django__django-11179`, keep): prompt 1,310 → 45,563 tokens over 44 steps, replies 45–6,151 tokens, slowest sample 49.31 s, about 7.5 minutes of wall time including dataset load and sandbox start.

Modal cost: not taken from Modal's bill. The cap was 19 sandbox-hours at $0.126 (2 CPU + 4 GiB); every instance span was well under its hour except sympy__sympy-23413 (drop, 3,243 s).

## Conclusion

- **Keep past thinking.** With it, Inkling submitted on 8 of 10 instances (6 when dropped) and used a third of the completion tokens (195,095 vs 602,511), with 461 vs 709 calls. Without its earlier reasoning it re-derives its plan, loops (sympy__sympy-23413: 12 replies hit the 16,384 cap, 54 minutes), and runs out of context more often (4 vs 2). It also allows one SFT row per trajectory (see `261206_inkling_sft_context`).
- **The free variant's 65,536 tokens is tight but usable:** 2 of 10 overflow and a third peaked at 63,504. Overflows count as unresolved and are reported separately. Rendering old observations (Phase 3) attacks exactly this, which makes the overflow count itself a Phase 3 metric.
- **Throughput:** an instance takes about 3–10 minutes with keep. At 5 workers, 100 instances should take a few hours per seed (an extrapolation, not measured). No rate limits or Tinker errors were seen at 10 concurrent instances.
- Not yet measured: resolved rate (needs grading with the SWE-bench harness).

## Follow-up: free vs paid endpoint speed (`speed_test.py`)

20 keep-mode pilot prompts, evenly spaced over length (1,292–64,868 tokens), rebuilt exactly as sent and sampled on `:peft:65536:free` and `:peft:262144` (paid), one request at a time, alternating, same settings and seed 7; the first 5 sent to paid again. Records in `out/speed_test.json`. Run 2026-12-06, no other load from us.

- **Same model, same sampling:** all 20 pairs produced replies of identical length with the same seed.
- **Paid is 1.69× faster in total** (127.5 s free vs 75.3 s paid; median 5.1 s vs 3.1 s). The gap is in generation: replies of 400+ tokens took 60.0 s free vs 30.0 s paid (2.00×; 1,698 tokens: 23.04 s vs 6.92 s). Short replies have a floor of about 3 s on both.
- **Prefix cache works and is shared between the two variants:** paid repeats hit 1,280/1,292 to 11,648/11,730 tokens; cache hits come in 128-token blocks.
- Paid cost of this test from the token counts at third-party prices: 580,749 input tokens (267,136 cache hits), 7,414 output, about $0.06.
- Not measured: speed under the pilot's load (10 concurrent instances), where free's p90 was 13.3 s.
