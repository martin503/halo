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
