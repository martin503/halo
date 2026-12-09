# 261208 SFT rows per trajectory with block rendering

## Question

If old turns become images in blocks instead of one per call, how many SFT rows does a trajectory give, how long are they, and how many tokens does training see? PLAN.md decision log 2026-12-08 (row structure, before the Halo logits fix).

## Block schedule (window W)

A row is: system prompt (+ whole-turn note, reuse note, no-internet note), issue, old turns as whole-turn pages, then up to W turns as text. Row 1 trains turns 1..W. Then turns 1..W-1 become pages and turn W stays text as context; row 2 trains the next W-1 turns, and so on (`blocks(40, 5)` gives 10 rows: (1..5), (5→6..9), (9→10..13), …, (37→38..40)). Within a block the image prefix doesn't change, so every new turn of the block trains in one row, with exactly the context it would have had at generation under this schedule. At W = 5 the agent sees 1–4 earlier turns as text (5 counting the one being written), average about the same as the sliding k = 3 the runs used.

## What was run

`block_rows.py` (this folder), offline, $0, on the 70 trajectories of the four whole-turn Small runs in `261207_graphic_markers/out/runs/` (`offline-l3k3-whole12-reuse-small-{s2,s3}` = easy15, `…-rest20-{s2,s3}` = rest20; network blocked, Inkling-2-Small, L3 sliding k = 3). `src/` at `7df814fd`, dirty tree (PLAN.md only). Imports `prepare_l3_whole` (`turn_model.py`) and `StitchConfig(font=dejavu(12), marker='bracket-blue', fill_short_rows=True, line_spacing=1.25, spread_gutter=True)`.

```bash
cd packages/vtc
HF_HUB_OFFLINE=1 uv run python experiments/261208_block_rows/block_rows.py --windows 3 5 8 \
  --runs offline-l3k3-whole12-reuse-small-s2 offline-l3k3-whole12-reuse-small-s3 \
         offline-l3k3-whole12-reuse-small-rest20-s2 offline-l3k3-whole12-reuse-small-rest20-s3
```

Row length = the template prompt up to and including the block's last assistant turn (thinking kept), effort high, bash tool. Counted as text pieces through Inkling's tokenizer plus `image_cost(w, h)` per page (the processor's count for that size, cached); every 40th row was also counted by the full processor (`template_model_input`) and matched. (A first version ran the full processor on every row: about 2,800 rows × ~30 pages of image preprocessing; stopped.) Per-call rows (the baseline) = each recorded call's prompt + completion. Runtime 2 minutes. Output `out/rows.json`.

Caveat: these trajectories were generated with sliding k = 3, so their turns were written seeing a different context than the block rows show. Rows from trajectories generated under the block schedule would match exactly; their lengths should be similar.

## Results

Resolved trajectories (the ones SFT would keep). "Over H200" = rows above 19,155 tokens, "over B300" = above 50,048 (`261206_inkling_sft_context`, before any logits fix).

| Set | Rows | Rows per trajectory, median (min–max) | Row tokens, median / max | Rows over H200 / B300 | Training tokens per trajectory, median | Sum |
|---|---|---|---|---|---|---|
| easy15 (27 resolved) | per call | 33 | — | — | 220,387 | 8,817,377 |
| | W = 3 | 16 (4–36) | 7,988 / 23,487 | 18 of 468 / 0 | 108,356 | 4,264,968 |
| | **W = 5** | **8 (2–18)** | 9,368 / 25,066 | 14 of 240 / 0 | **65,584** | 2,496,480 |
| | W = 8 | 5 (2–11) | 11,014 / 28,593 | 16 of 145 / 0 | 45,085 | 1,757,392 |
| rest20 (20 resolved) | per call | 55 | — | — | 643,178 | 14,557,847 |
| | W = 3 | 27.5 (10–41) | 12,195 / 31,979 | 101 of 527 / 0 | 315,786 | 7,050,095 |
| | **W = 5** | **14 (5–21)** | 14,096 / 34,447 | 73 of 268 / 0 | **180,288** | 4,046,825 |
| | W = 8 | 8 (3–12) | 16,894 / 41,461 | 57 of 157 / 0 | 125,082 | 2,765,108 |

All 70 trajectories (incl. unresolved, timeouts): W = 5 gives 8 (easy15) and 17 (rest20) rows per trajectory, row max 41,422.

## Conclusion

W = 5 gives about 8 rows per easy trajectory and 14 per harder one (median), 3.4–3.6× fewer training tokens than one row per call, and no row above B300's measured limit; 6% (easy15) and 27% (rest20) of its rows are above H200's. Open: the carried text turn is in two rows, and Halo trains every assistant turn of a row (or only the last), so it would be trained twice unless labels are masked per message.

## Agent runs with the block schedule (2026-12-08/09)

**Setup.** `block_model.BlockTurnModel` (this folder): `WholeTurnModel` (261207_graphic_markers: whole-turn pages, blue `[N:K]`, red fill, DejaVu 12 px, spacing 1.25, 60 columns, spread gutters) where the call writing turn t renders `rendered_turns(t, W)` old turns (`0` for t ≤ W, else `(W-1)·(1 + (t-W-1)//(W-1))`), so old turns become images W-1 at a time. The whole-turn note's "the last k turns stay as normal messages" becomes "the most recent turns stay as normal messages, between 1 and W-1 of them: whenever W turns are normal messages, the oldest W-1 become images together." Reuse and no-internet notes kept. `test_block_model.py` checks the schedule against `blocks()` (every trained turn was written with its row's image prefix) for W = 3, 5, 8. Configs `configs/offline-l3w{5,8}-whole12-reuse-small{,-rest20}.yaml`: Inkling-2-Small, Tinker paid, network blocked, Modal 1 CPU / 2 GiB, wall-time limit 7200 s (user decision; the k = 3 runs had 3300 s). Only easy15 run so far (user decision: rest20 after analysing easy15).

```bash
cd packages/vtc
export SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem   # Tinker TLS in the Claude Code sandbox
HF_HUB_OFFLINE=1 uv run python experiments/261208_block_rows/agent.py run configs/offline-l3w5-whole12-reuse-small.yaml --seed 2 --max-tasks 15
HF_HUB_OFFLINE=1 uv run python experiments/261208_block_rows/agent.py grade configs/offline-l3w5-whole12-reuse-small.yaml --seed 2 --max-tasks 15
uv run python experiments/261208_block_rows/compare_runs.py
uv run python experiments/261208_block_rows/block_rows.py --windows 5 --runs-dir experiments/261208_block_rows/out/runs --runs offline-l3w5-whole12-reuse-small-s2
```

A first launch failed every instance at the first Tinker call (`OSStatus -26276`: launched without `SSL_CERT_FILE`); those records were infrastructure errors and were rerun. `src/` at `7df814fd`, dirty tree.

**Results** (easy15, seed 2, exploratory; `compare_runs.py`). Compaction = text-mode prompt tokens / sent prompt tokens over all calls; peak vs L0 = median over instances of Mini L0's peak prompt / this run's; Tinker $ from recorded tokens at Small's list prices ($0.30 / $0.03 cached / $1.00 per 1M).

| Run | Resolved | Calls (median) | Compaction | Peak vs Mini L0 | Prompt sent vs L0 | Cached / sent | Completion | Tinker $ |
|---|---|---|---|---|---|---|---|---|
| Mini L0 text (`offline-l0-free-s2`) | 14/15 | 513 (37) | 1.00 | 1.00 | 1.00 | 9.01M / 9.48M | 181k | (free) |
| Small k = 3, seed 2 | 13/15 | 571 (35) | 2.17 | 2.20 | 0.55 | 3.85M / 5.23M | 178k | 0.71 |
| Small k = 3, seed 3 | 14/15 | 478 (33) | 2.10 | 2.65 | 0.43 | 2.93M / 4.09M | 162k | 0.60 |
| **Small W = 5** | 14/15 | 748 (51) | 2.39 | 1.91 | 0.87 | 7.39M / 8.26M | 291k | 0.77 |
| **Small W = 8** | 14/15 | 535 (30) | 2.07 | 2.32 | 0.57 | 4.80M / 5.38M | 172k | 0.49 |

- W = 5 misses `django__django-11848` (as Mini L0 and k = 3), W = 8 misses `django__django-13925` (k = 3 seed 2 too); both resolve the other.
- W = 5 trajectories are longer: 748 calls, every instance but two at or above its k = 3 seed 2 count (`django__django-11603` 101 vs 72/30, `scikit-learn__scikit-learn-14141` 65 vs 24/33). Its agent sees 1–4 earlier turns as text (2.5 on average) against 3 at k = 3 and 1–7 at W = 8. One seed; k = 3's two seeds differ by 93 calls, so this is suggestive, not established.
- Both block schedules keep the prefix fixed for W-1 calls: 89% (W = 5) and 89% (W = 8) of sent tokens are cache hits, against 72–74% at k = 3.

**SFT rows from these trajectories** (written under the schedule, so rows match generation exactly; resolved only, `block_rows.py`):

| Run | Rows per trajectory, median (min–max) | Rows | Row tokens, median / max | Over H200 (19,155) / B300 (50,048) | Training tokens per trajectory, median | Total |
|---|---|---|---|---|---|---|
| W = 5 | 13 (7–25) | 176 | 11,274 / 32,705 | 27 / 0 | 157,464 | 2,299,023 |
| W = 8 | 4.5 (3–12) | 74 | 11,342 / 33,041 | 11 / 0 | 46,584 | 945,742 |

Caveat for all runs on Modal: the agent's `python` was the system Python, not the task's conda env (PLAN.md decision log 2026-12-09); Daytona runs don't have this.
