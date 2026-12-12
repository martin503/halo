# 261211_final_b300: the final eval of grouped 62 on one B300 (3 seeds)

**Status: prepared, not run.** Waiting on the medium-tier run (`final200-mini-pagetext-w8-paid150k-s1`, launched by the user from another session because this session can't read the Tinker credentials), its grading, and `select_final50.py`.

## Decisions (user, 2026-12-11)

- **Checkpoint:** grouped 62 (`261210_sft_mini200` `main_grouped` step 62, adapter `engine/main_grouped-62`).
  - On 30mEval under the same conditions it used about half the completion tokens of every later checkpoint. On 13 instances, continuation checkpoint 62 on Daytona used more on 12 of 13 (`261211_sft_cont` README).
- **Tasks:** 40 easy + 10 medium fresh SWE-bench Verified instances (`configs/tasks/swebench-verified-final50.yaml`, drawn by `261211_final_eval/select_final50.py`, seed 20261211). Three seeds of the trained model replace one seed of 100 easy, because the competition asks for 3 runs.
- **Baseline:** base Mini in plain text mode (L0) on the same 50, 3 seeds (`final50-mini-l0-free`, overflows rerun by `final50-mini-l0-paid250k-ov<seed>`).
- **Server:** one B300 (`eval_server.py`): vLLM with the adapter, 16 cores and 64 GiB host, through a `modal.forward` tunnel.
- **Sandboxes:** Daytona, 30 running at all times (`workers: 30`, which is the org's whole 300 GiB). 2 CPUs / 4 GiB / 10 GiB, network blocked, task env.
- **Time:** each seed is its own run, one after another in a single server session. Each instance is capped at 95 min (`wall_time_limit_seconds: 5700`). Each run is stopped 118 min after its launch, so it finishes within the competition's 2 h. Unfinished instances count as unresolved.

## Why these settings (evidence from 2026-12-11)

- **KV cache is the bottleneck.** On B200, vLLM had 126.37 GiB of KV cache = 135,838 tokens (`261210_sft_mini200/out/modal/serve.log`). Image-mode requests carry 10–25k tokens, so only about 6–12 are in flight; the rest queue, and prefix caching never hit.
  - A B300 has 267.7 GiB (Halo `agent-docs/models/inkling2.md`). At the same 0.9 utilisation that's roughly 215 GiB of KV, about 1.7× (an estimate; read the real figure from the server's startup log).
  - Halo runs vLLM Inkling 2 rollout engines with expert LoRA on B300 (same doc; CI on B300), so the serving path is exercised there. This exact image is untested on SM103: if it doesn't start, set `GPU = 'B200'`.
- **No web endpoint.** At 20 concurrent agents the Modal web endpoint answered 272 requests with HTTP 408 (`261211_sft_full` README). With longer queues at higher load, requests would pass its 150 s limit more often. The tunnel is a direct TLS connection to vLLM.
- **Warm-up before announcing.** The first calls on a cold server took about 470 s (`261211_final_eval` README). The server sends 4 concurrent image requests through localhost before it writes its URL.
- **Daytona, not Modal, sandboxes.** On the same checkpoint, Modal sandboxes (1 CPU / 2 GiB) cost about 17% more completion tokens than Daytona (`261211_sft_cont`).
- **Longest-first order.** `vtc run` now starts instances in task-file order: `run.in_task_order`, test `test_instances_start_in_the_task_files_order_not_the_datasets`; before, Verified used the dataset's order. The task file is sorted by the `261211_final_eval` B200 cost model on each teacher record.

## Run sequence

1. `uv run modal run --detach experiments/261211_final_b300/eval_server.py`
2. `uv run python experiments/261211_final_b300/eval_server.py --wait-url`, then put the URL into the run config's `url:` (`<url>/v1/chat/completions`). Read vLLM's `GPU KV cache size` from the app logs.
3. Check Daytona is empty. Then, for each seed in turn, `uv run vtc run configs/runs/final50-mini-images-w8-vllm-grouped62.yaml --seed <n> --max-tasks 50`, stopped at 118 min if still running.
4. `uv run modal app stop vtc-final-eval -y` after the last seed. Then `vtc grade` for each seed on Daytona.

**Cost estimate:** B300 $12.79/h at the upper-bound host rate, about 3.5 h for boot and 3 seeds, so about $45. Daytona agent and grading sandboxes are a few dollars.

**Commit `src/` (the order fix) before step 3**, so the runs record `git_dirty: false`.

## The single eval command (2026-12-12; for `competition/submission.yaml` `finetune.eval_command`)

```
uv run vtc eval configs/runs/final50-mini-images-w8-vllm-<model>.yaml --server configs/servers/b300-<model>.yaml --seed <1|2|3> --max-tasks 50
```

`<model>` is `grouped62` (ours) or `base`. One command scores one model for one seed (`src/vtc/agent/final_eval.py`, `src/vtc/serving/modal_vllm.py`, tests `tests/agent/test_final_eval.py`):

1. **Server:** serves the model on one Modal B300 through a `modal.forward` tunnel, in an ephemeral app, so the server stops whenever the command ends or fails.
   - Image: Halo 1.3.1's vLLM image plus `vllm_situ_fix.py`.
   - The baseline is the base model in text mode (L0, `VllmTextModel`), served without LoRA; ours adds grouped 62's adapter from the `vtc-halo` volume.
   - It warms up with 4 image requests before publishing its URL.
2. **Config:** writes the run config with the live URL to `runs/eval_configs/` (git-ignored), from the committed template whose `url` is `TUNNEL_URL/v1/chat/completions`.
3. **Run:** `vtc run` on Daytona, 30 workers, 95-minute cap per instance. It's stopped once the 120-minute budget minus the server start and a 10-minute grading reserve is spent; leftover sandboxes are deleted.
4. **Grade and score:** `vtc grade` (Daytona), then `runs/<run>/eval_summary.json`: resolved over all 50 (unfinished and errored count as unresolved), calls, completion tokens, and mean peak prompt (images and the same history as text).

`--dry-run` validates both configs and the URL placeholder, then prints the plan. `--budget-minutes` and `--grade-reserve-minutes` default to 120 and 10.

**Cost per run (estimate, B300 $12.79/h with host):** about 1.2–1.8 h of server, $15–23, plus Daytona up to $13.84 (in practice a few dollars). That's 6 runs (2 models × 3 seeds), done one after another because Daytona's 30 slots are shared.

## Status (2026-12-12 ~03:30 CET)

- **Baseline is L0 (user decision):** base Mini in plain text mode on the same B300 server (no LoRA), `configs/runs/final50-mini-l0-vllm-base.yaml`, model class `vtc.agent.block_model.VllmTextModel`. It's the same client as `VllmBlockModel` but sends the history as it is: no pages, and no image note in the system prompt. Same 95k cap, limits and sandboxes as grouped 62. Command: `uv run vtc eval configs/runs/final50-mini-l0-vllm-base.yaml --server configs/servers/b300-base.yaml --seed <n> --max-tasks 50`.
- **First attempt at grouped 62 seed 1 (commit `0b5710e4`) aborted:**
  - Daytona refused 21 of the first 30 sandbox creates with "Total disk limit exceeded (300 GiB)", most likely from sandboxes still being destroyed after the previous evals.
  - The server came up in 5.3 min and the tunnel worked.
  - Stopped about 10 min in (about $3). The folder was moved to `runs/final50-mini-images-w8-vllm-grouped62-s1.aborted-1`.
- **Fix (commit `c424afc9`):** `daytona_sandbox.create_retrying` retries creates refused for the disk limit or a 502 for about 15.5 min (waits 15–480 s). Tests in `tests/agent/test_daytona_sandbox.py`.
- **Seed 1 of grouped 62 relaunched** from `c424afc9` (clean tree): log `out/eval_grouped62_s1.log`, records `runs/final50-mini-images-w8-vllm-grouped62-s1/`.
- **After it finishes:**
  1. Grade the teacher's 10 medium-tier runs (`vtc grade configs/runs/final200-mini-pagetext-w8-paid150k.yaml --seed 1 --max-tasks 30`, never graded).
  2. Run `final_compare.py --seed 1`. It compares grouped 62 (B300) with the teacher setting (page text W = 8, Tinker; easy 35/40 resolved) and Mini L0 on Tinker (easy only, 36/40) on the same 50.
  3. Launch the L0 baseline seed 1, grade and compare again.
  4. Then seeds 2 and 3 of both (user decision after seeing seed 1).

## Seed 1 results (2026-12-12)

Both runs used one `vtc eval` command each, on the same B300 and Daytona setup with 30 workers. Both were run with `--allow-dirty`: the only diff was this README. The first relaunch of grouped 62 died after the server boot because this README was edited mid-boot and the child `vtc run` refused the dirty tree (log `out/eval_grouped62_s1.dirty-abort.log`, about $1).

| | grouped 62, images W = 8 | base Mini L0 |
|---|---|---|
| resolved | **40/50 (80%)**: easy 35/40, medium 5/10 | **44/50 (88%)**: easy 37/40, medium 7/10 |
| finished | 50 (2 medium hit the 95-min cap) | 50 |
| model calls | 2,898 | 1,979 |
| completion tokens | 1,302,391 | 936,212 |
| prompt tokens (sum) | 52.1M | 55.2M |
| mean peak prompt | **22,345** (as text: 55,617) | 41,881 |
| summed instance wall time | 18.8 h | 4.0 h |
| command wall time | 102 min (03:03 → 04:45; warm-up 4.9 min) | 18 min (04:48 → 05:06; warm-up 5.4 min) |

- **Per-instance results:** 4 instances differ, and all 4 went to L0: easy `django-11239` and `django-16642`, medium `django-11964` and `sympy-15976`. Grouped 62 solved nothing that L0 missed. A sign test on 4 vs 0 gives p = 0.125, so seed 1 alone doesn't settle it.
- **Peak prompt:** grouped 62 keeps it 47% below L0 (easy 19.2k vs 36.7k; medium 34.9k vs 62.8k). It pays for that with 46% more calls and 39% more completion tokens, so the total prompt tokens come out about the same.
- **Wall time:** on the same B300, image mode was about 4.7× slower per instance (median 19 min vs 4 min). That's image encoding on every call plus LoRA serving, against cheap, prefix-cached text prefill. Grouped 62 used 102 of its 120 minutes.
- **The Tinker runs on the same 50** (`final_compare.py --seed 1`): the teacher setting (page text W = 8) resolved 41/50 (35/40 easy, 6/10 medium; its medium runs were graded today). Mini L0 on Tinker resolved 36/40 easy.

## Why grouped 62 ran about 5× slower than L0, and the fix (2026-12-12)

**Question:** on the same B300, grouped 62's median instance took 19 min against L0's 4. Is the cost rendering, prefill, or something else?

**From the seed 1 records and server log (free):**
- Per call, grouped 62's median was 18.3 s against L0's 3.0 s, for the same ~177 completion tokens.
- Not the GPU: vLLM averaged 3.7 running requests (L0: 18.5), never queued, and used 1% of its KV cache.
- Not rendering: the per-call timer covers only the HTTP call. A local rebuild takes 0–0.6 s to render and 0.1–0.2 s to count tokens, and instance wall time exceeds summed call time by only about 4%.
- Not prefill: vLLM's prefix cache hit about 95% of the prompt and its image cache 97% of the pages.
- Overhead tracks image tokens: about 1 s for text-only calls even with all 30 agents running, about 5 s under 4k image tokens, 13 s at 4–8k, 28–35 s at 8–16k.
- Each call re-sends every past page as base64 PNG. For `django-13810`, requests grew from 2.2 to 9.4 MB (median 5.9 MB, 272 MB for the instance), roughly 15 GB for the run; an L0 request is about 0.1 MB.
- The pages are RGB with more than 256 colours; PNG `optimize` at level 9 saves about 1%, so there's no lossless shrink.

**Replay 1** (`replay_diag.py`, log `out/replay_diag.log`, about $2):
- Setup: 5 recorded requests (text, then 2.2, 5.2, 7.0 and 9.2 MB), `max_tokens=1`, sent from this Mac and from a Modal CPU container (us-east).
- Single requests differ little between the two sides. With pages cached, 9.2 MB took 2.7–3.1 s from the Mac and 0.9–1.2 s from Modal; some single requests stalled 3–9 s on both sides.
- **Ten concurrent 7 MB requests took 19–20 s from the Mac and 0.6 s from Modal.** The Mac's uplink (about 70 MB in 19 s) is the bottleneck under load.
- One part isn't explained: in the last 44 min of seed 1, with 2 agents left, the engine averaged 0.64 running requests while calls took 15–45 s.

**Fix** (`src/`, uncommitted at the time of writing):
- `VllmBlockModel.send` sends each page in full once per agent; later calls send it as a vLLM multimodal `uuid` (the SHA-256 of the PNG bytes) with `image_url: null`.
- `nebius.to_openai(..., on_server)` and `nebius.image_id` build those parts.
- A request the server refuses (`RequestRefused`, e.g. a cache eviction) goes once more with every page.
- Tests: `tests/agent/test_block_model.py`.

**Replay 2** (`replay_ids.py`, log `out/replay_ids.log`, about $3): calls 10–39 of 10 grouped 62 s1 instances, as 10 concurrent agents from this Mac, `max_tokens=1`.

| | total | median call | p90 | max | server prompt == recorded | resends |
|---|---|---|---|---|---|---|
| page ids, cold server | 53.2 s | 0.54 s | 3.52 s | 19.84 s | 300/300 | 0 |
| full pages (old), warm server | 304.7 s | 5.94 s | 12.77 s | 33.06 s | 300/300 | 0 |
| page ids, warm server | 26.0 s | 0.41 s | 1.28 s | 7.58 s | 300/300 | 0 |

**Conclusion:**
- Our vLLM build accepts uuid-only pages, and the prompt is token-identical: the server's count matched the recorded count on all 300 calls in every phase.
- Upload time drops by an order of magnitude.
- Seed 1 of grouped 62 ran on the old upload path; runs after the fix differ in speed only, not in what the model sees.
