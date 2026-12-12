# 261211_warmdown_data: new data from mini200's repos for a warmdown of grouped 62

**Question:** grouped 62 (the best checkpoint) never decayed its learning rate; grouped's schedule was constant 3e-4 after warm-up. Does a short cosine warmdown on fresh data from the same distribution make it better?

**Plan (user decisions 2026-12-11):**
- Generate data on 100 new tasks from mini200's own repos, exactly as mini200 was generated.
- Resume grouped `checkpoint-62` (optimizer state included) for about 20 more steps of 16 rows: 3e-4 through step 62, cosine to 0 over steps 63–82.
- Unmasked rows, grouped-style packing.
- Compare on 30mEval on Daytona against grouped 62.
- Possible second arm: the same warmdown replaying 20 mini200 windows, to separate "new data" from "decay only".

## Tasks (`select_tasks.py`, free)

`configs/tasks/swe-rebench-v2.1-warmdown100.yaml`: one unused task from each of 100 of mini200's repos (pilot50 + batch200), repos and tasks drawn by `random.Random(20261211)`.
- **Pool:** the same as every training batch: `split_pool(seed=20261209)` of the training pool, train split.
- **Exclusions:** no instance held by any generated `swe-rebench-v2.1-*` subset (the full train and validation split files aren't counted as subsets). 0 overlap with pilot50, batch200, batch150 and val100.
- **Availability:** 214 of mini200's 250 repos still have unused train tasks, 3,530 in total.
- A first draw of 75 was replaced by these 100; the first 75 are the same tasks.

## Generation (run by the user from another session: this one can't read the Tinker credentials)

- **Free:** `configs/runs/warmdown100-mini-pagetext-w8-free.yaml`, identical to `batch150-mini-pagetext-w8-free` except id and tasks. That's base Mini, page text W = 8, free Tinker 65,536, effort high, 16,384-token replies, 250 steps, 7,200 s wall limit, Daytona with 24 workers.
- **Paid reruns:** `overflow.py` writes `swe-rebench-v2.1-warmdown100-mini-overflow.yaml` from the free run's ContextOverflow records. `configs/runs/warmdown100-mini-pagetext-w8-paid150k.yaml` then reruns them on paid Tinker at 150k.
- **Then:** `vtc grade` on both runs, rows with `261210_sft_mini200/build_rows.py` (add a `warmdown100` entry), and optionally the Kimi judge (about $0.03 per trajectory).
- **Expected yield** (batch150's rates: 83% resolved, 44% overflow on free): about 80 resolved trajectories, roughly 420 rows.
- **Cost (estimate):** about $4–6 of paid Tinker for about 44 reruns at batch150's $0.09 each, plus a few dollars of Daytona.

## Results (2026-12-11/12)

**Generation:** run from this session once the Tinker key was in the environment. Needs `HF_HUB_OFFLINE=0` (the session sets 1) for the task-file downloads.
- **Free run:** 100 tasks, 53 Submitted (50 resolved, 3 unresolved), 47 ContextOverflow. Its final sandbox cleanup crashed on a Daytona 502; the rerun finished the one missing instance.
- **Paid 150k reruns of the 47:** 33 Submitted (25 resolved), 14 still overflowing (hard). One Daytona 502 error was retried and overflowed again.
- **Total: 75 resolved trajectories** (50 easy, 25 medium). Cost: Tinker $4.60, Daytona about $0.10.

**Rows** (`build_rows.py warmdown100`, needs `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/...` in this sandbox): 385 rows (197 easy, 188 medium), 7.20M tokens, max 44,648. File 1.40 GB, sha256 `2aa9805a…4dabb`.

**Kimi K3.1 Pro on the 75** ($1.92 list):
- 66 clean, 8 suspicious (7 fix-hunting, none shaping the patch; 1 false claim).
- **1 cheating: `pypa__pip-12078`.** It read a newer installed pip's fixed code and used it for its patch. **Dropped** (`out/drop_warmdown.json`, user decision).

**Arms** (`build_arms.py --drops out/drop_warmdown.json`; `out/arms.json`): 20 windows × 16 rows each.

| Arm | Data | Trajectories | Tokens | Easy / medium rows | sha256 |
|---|---|---|---|---|---|
| A | warmdown100 minus pip-12078 | 63 | 5.92M | 171 / 149 | `e132c415…f74e` |
| B | replay of 20 grouped mini200 windows (seeded) | 62 | 6.43M | 135 / 185 | `a4c201d5…d9bc` |
| C | batch150 minus `drop.json` | 71 | 5.79M | 210 / 110 | `b3625682…7e9c` |

The tier mix differs: C has the most easy rows, so read efficiency gains with that in mind.

**Training on HF Jobs** (`experiments/261211_hf_jobs/hf_app.py warmdown_{A,B,C}`, configs `configs/warmdown_{A,B,C}.yaml`):
- Each resumes grouped `checkpoint-62` with `ignore_data_skip`, `max_steps` 82, and `warmup_stable_decay` (stable 52, cosine decay 20).
- Outputs: `vtc-halo:/runs/261211_warmdown/{A,B,C}`, with checkpoint and held-out eval at 82 only.
- Submitted 2026-12-12 00:23–00:24 CET:
  - A: job `6b1c85fbcc12545d656365eb`
  - B: job `6b1c8605cc12545d6563660c`
  - C: job `6b1c860f83f78225c49f0fca`
- About $5–6 each (cap $8.33). All three log `[vtc] train rows in file order`.
- Follow them with `watch_jobs.py`.

**Next:**
1. Check the first step is 63 at LR 3e-4, with `num_input_tokens_seen` continuing from 19,176,205.
2. Export `checkpoint-82` of each arm (Modal CPU, `export_vllm.py`).
3. 30mEval on Daytona against grouped 62 in one B200 session (about $10–15). Needs the user's go-ahead.
4. If an arm beats grouped 62 on completion tokens with resolved holding, it replaces grouped 62 for the final eval (`experiments/261211_final_b300`).

## Warmdown training results (HF Jobs, 2026-12-12 00:24–01:19 CET, all return code 0)

- **Resume verified on all three arms:** first step (63) at LR 3e-4, and `num_input_tokens_seen` continuing from grouped's 19,176,205 (19.40–19.47M after the first window). All three logged `[vtc] train rows in file order`.
- **Held-out loss at step 82** (same 60 rows; grouped 62: **0.4586**):
  - A, new data: 0.4590
  - B, replay: 0.4610
  - C, batch150: 0.4591
  - None beats grouped 62 on held-out loss.
- **Grad-norm spikes (> 1, clipped):** A 2 (max 2.51 at step 80), B 4 or more (max 4.60), C 4 (max 1.73).
- **Exported for vLLM** (`modal_app.py --only export`, CPU): `vtc-halo:/runs/261211_warmdown/engine/warm-{A,B,C}`.
  - The copied Modal app needs an (empty) `configs/` folder.
- **Next:** 30mEval on Daytona against grouped 62's existing Daytona records (user go-ahead needed).

## 30mEval of arm A and a second draw of grouped 62 (2026-12-12, Daytona, exploratory)

- **Arm A** (`configs/runs/30m20-mini-images-w8-vllm-warmA-daytona.yaml`, seed 1; server `eval_server.py`, app `vtc-warmdown-eval`, B200) was stopped by the user at 12 of 20 instances.
- **Grouped 62 rerun** on those 12 (`configs/tasks/swebench-verified-30m-warmA12.yaml`, `configs/runs/30m12-mini-images-w8-vllm-grouped62-redraw-daytona.yaml`, **seed 2**): the same server (serving `main_grouped-62` beside `warm-A`), the same Daytona sandboxes and cap. All 12 Submitted, 0 errors.
- Arms B and C were not evaluated (user decision).

| Same 12 instances | Calls | Completion tokens | Median | Mean peak prompt |
|---|---|---|---|---|
| Grouped 62, seed 2 | 314 | 95,305 | 6,352 | 11,680 |
| Grouped 62, seed 1 (original records) | 321 | 80,529 | 6,063 | 11,354 |
| Warmdown A | 345 | 131,196 | 9,126 | 14,660 |

- **Sampling noise:** grouped 62's two draws differ by 18% in total completion tokens. Medians and peak context barely move; single instances swing up to 3×.
- **Arm A** is +38% over grouped 62's new draw and +63% over the original, with a median about 45% higher. It's above both grouped 62 draws on 8 of 12 instances.
- **Conclusion:** the warmdown on new same-repo data made the model wordier, like every post-grouped variant (big run, continuation, decay). **Grouped 62 stays the final-eval model.**
- **Cost (estimates):** B200 about 01:23–02:00 ≈ $6; Daytona under $1.
