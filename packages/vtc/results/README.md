# Results

Reportable numbers only: `vtc` CLI runs at a pushed commit with `git_dirty: false`. Raw records are in `runs/<run id>/` (gitignored). Costs are from the providers' bills where marked, otherwise estimates.

## SWE-bench Verified, 100-instance subset (`configs/tasks/swebench-verified-100.yaml`)

| Run | Model | Level | Render config | Seed | Resolved | Submitted | Context overflow | Run commit | Grade commit | Cost (billed) |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline-l0-paid-s1` | Inkling-2-Mini `:peft:262144`, effort high | L0 (text) | none | 1 | **84/100** | 100 | 0 | `d57e54e0` | `b8f5d85c` | Tinker $7.90, agent sandboxes $2.80, grading $0.36 |

Harness: mini-swe-agent 2.4.6 (bash only, native tool calls, step limit 250, 16,384-token reply cap, past thinking kept), Modal sandboxes on the official SWE-bench images. Grading: swebench 5.0.2's grading steps in Modal sandboxes (`vtc grade`, see `PLAN.md`).

### `baseline-l0-paid-s1` details

- Resolved by repo: astropy 2/4, django 40/46, matplotlib 5/7, psf/requests 1/2, pydata/xarray 4/4, pylint 1/2, pytest 4/4, scikit-learn 7/7, sphinx 7/9, sympy 13/15.
- Unresolved (16): 11 fail only FAIL_TO_PASS tests, 4 only PASS_TO_PASS, 1 both. No grading errors, no empty patches, every patch applied.
- Tokens: prompt 349,562,160 (342,296,832 cached), completion 3,147,710; 7,352 model calls.
- Per instance (median / max): 64 / 195 model calls, peak prompt 56,086.5 / 224,880 tokens, 377.85 / 1,590.1 s wall time. 44 of 100 peaked over 65,530 prompt tokens (the free variant's limit).

## Spend ledger

Billed amounts come from the providers' bills as reported by the user; anything else is marked as an estimate. Update after every paid run.

**Tinker (paid variant): $70 budget** (about $10 at the start, plus $10 added 2026-12-07, $10 added 2026-12-08 and $40 added 2026-12-09). From 2026-12-09 Tinker is used only for Inkling-2-Mini, paid only for instances that overflow the free variant. The free variant costs $0 and isn't listed.

| Date | What | Billed | Estimate |
|---|---|---|---|
| 2026-12-06 | Free vs paid speed test (`experiments/261206_swebench_pilot/`) | not billed separately | $0.06 (third-party prices) |
| 2026-12-06 | `baseline-l0-paid-s1` (100 instances) | $7.90 | $7.80 |
| 2026-12-07 | `ladder-l3k3-pk10w60-reuse-small-s2` (Inkling-2-Small, 15 instances, `experiments/261207_render_ladder/`) | not yet on a bill | $0.92 (recorded tokens × listed prices) |
| 2026-12-07 | `ladder-l1k0-pi10-reuse-small-s2` (Inkling-2-Small, 15 instances) | not yet on a bill | $1.00 (recorded tokens × listed prices) |
| 2026-12-07 | `ladder-l1k0-pk10w60-reuse-small-s2` (Inkling-2-Small, 15 instances) | not yet on a bill | $1.53 (recorded tokens × listed prices) |
| 2026-12-07 | `ladder-l3k1-pk10w60-reuse-small-s2` (Inkling-2-Small, 15 instances) | not yet on a bill | $0.81 (recorded tokens × listed prices) |
| 2026-12-08 | `l3k3-stitch-bb-fill-reuse-small-s2` (Inkling-2-Small, 15 instances, `experiments/261207_graphic_markers/`) | not yet on a bill | $1.33 (recorded tokens × listed prices) |
| 2026-12-08 | `offline-l3k3-pk10w60-reuse-small-s2` (Inkling-2-Small, 15 instances, network blocked, `experiments/261207_graphic_markers/`) | not yet on a bill | $1.29 (recorded tokens × listed prices) |
| 2026-12-08 | Question probe, Inkling-2-Small, 79 requests (`experiments/261207_graphic_markers/qprobe.py --model small`) | not yet on a bill | $1.03 (recorded tokens × listed prices) |
| 2026-12-08 | `offline-l3k3-whole12-reuse-small-s2` and `-s3` (Inkling-2-Small, 2 × 15 instances, `experiments/261207_graphic_markers/`) | not yet on a bill | $0.71 + $0.60 (recorded tokens × listed prices) |
| 2026-12-08 | `offline-l3k3-whole12-reuse-small-rest20-s2` and `-s3` (Inkling-2-Small, 2 × 20 harder instances) | not yet on a bill | $2.52 + $2.27 (recorded tokens × listed prices) |
| 2026-12-09 | `offline-l3w5-whole12-reuse-small-s2` and `offline-l3w8-whole12-reuse-small-s2` (Inkling-2-Small, 2 × 15 instances, block schedule, `experiments/261208_block_rows/`) | not yet on a bill | $0.77 + $0.49 (recorded tokens × listed prices); a first launch failed at the first call and used no tokens |
| 2026-12-09 | `modal-l3w8-small-taskenv-s2`, `daytona-l3w8-small-s2` (easy15) and `daytona-l3w8-small-rest20-s2` (Inkling-2-Small, `experiments/261209_task_env/`) | not yet on a bill | $0.43 + $0.50 + $3.19 (recorded tokens × listed prices) |
| 2026-12-09 | `daytona-l3w8-small-caveman-s2` (Inkling-2-Small, 15 instances, caveman note, `experiments/261209_caveman/`) | not yet on a bill | $0.32 (recorded tokens × listed prices) |
| 2026-12-09 | `daytona-l3w8-small-ultracave-s2` (Inkling-2-Small, 15 instances, ultracave note, `experiments/261209_caveman/`) | not yet on a bill | $0.37 (recorded tokens × listed prices) |
| 2026-12-09 | `mini-pagetext-w8-paid200k-s2` (Inkling-2-Mini paid, 1 instance rerun after a free-variant overflow, `experiments/261209_mini_pagetext/`) | not yet on a bill | $0.05 (recorded tokens × listed prices) |
| 2026-12-10 | `pilot50-mini-pagetext-w8-paid200k-s1` (Inkling-2-Mini paid, the 29 SWE-rebench pilot50 instances that overflowed the free variant, rerun at a 200k cap; `vtc run`, git `614b682f`, `experiments/261210_pilot50/`) | not yet on a bill | $2.73 (recorded tokens × listed prices) |
| | **Spent** | **$7.90 billed**, plus $22.92 in estimates | |
| | **Left** | the user reported $11 on 2026-12-08 before the block-schedule runs, so about $4.93 (estimate), plus $40 added 2026-12-09: about $42.15 | |

**Modal (sandboxes and GPUs, $200 credit):** billed for `baseline-l0-paid-s1`: agent sandboxes $2.80, grading $0.36. Phase 1.5 GPU runs and the Phase 2 pilot's sandboxes were not taken from a bill. `experiments/261207_render_ladder/` (2026-12-07, 14 agent runs on easy15; four on Tinker paid, see the table above): agent sandboxes $5.26 in total (L0 $0.19, L1 k3 $0.22, L1 k0 $0.38, plainindent 10 px $0.19, half-packed $0.22, full packed k3 $0.20, L3 k3 $0.52, full packed k0 $0.79, half-packed k0 $0.65, plainindent 10 px k0 $0.49, Small L3 $0.25, Small plainindent k0 $0.36, Small full packed k0 $0.49, Small L3 k1 $0.31), grading $0.37 in total ($0.03 per run, $0.01 for full packed k0, $0.00 for half-packed k0); all estimates from wall time in the run logs, not from a bill.

`experiments/261208_block_rows/` (2026-12-08/09): agent sandboxes $0.55 (W = 5) + $0.31 (W = 8), grading $0.03 + $0.03; a first launch of both runs idled 14 sandboxes about 6 minutes each (about $0.3) before failing (wall time, not from a bill). `experiments/261209_daytona_smoke/`: grading $0.01 on Modal.

`experiments/261209_task_env/` (2026-12-09): agent sandboxes $0.21 (`modal-l0-free-taskenv-s2`) + $0.24 (`modal-l3w8-small-taskenv-s2`), grading $0.04 each, plus the env check (one sandbox, seconds); grading of the two Daytona runs on Modal $0.04 + $0.06 (wall time, not from a bill).

**Nebius Token Factory (Inkling-2-Small, $100 credit):** `pilot50-small-w8-nebius-s1` (2026-12-10, `vtc run`, 50 SWE-rebench pilot tasks, `experiments/261210_pilot50/`): $0.27 smoke + $6.21 first run + $6.46 rerun = $12.94 (recorded tokens × listed prices, not from a bill); $2.04 of it went to 23 attempts lost to Nebius HTTP 529 and a sandbox expiry, $7.25 to 15 tasks that hit the 2-hour wall limit while Nebius took 60–150 s per call (cache hits fell to 20% in the rerun). `experiments/261209_nebius_probe/` (2026-12-09): probe and replay about $0.02; `nebius-daytona-l3w8-small-s2` (easy15) $0.83 and `nebius-daytona-l3w8-small-cachekey-s2` $0.92 (recorded tokens at $0.30 / $0.06 cached / $1.00 per 1M; not from a bill).

**Baseten Model APIs ($100 credit):** `experiments/261210_judge_calibration/` (2026-12-10): `vtc judge` with GLM 5.4 (`zai-org/GLM-5.4`, judge `glm-5.4`) on the 41 resolved pilot50 Mini trajectories, 41 calls, 333,845 prompt tokens (15,360 cached), 12,841 completion tokens (12,335 reasoning): $0.51 (reported tokens × list prices $1.40 / $0.18 cached / $4.40 per 1M, given by the user; not from a bill). Git `a6bfd36d`, dirty tree (exploratory). Then, same 41 trajectories: GLM 5.4 with `reasoning_effort: high` (`glm-5.4-high`) $0.12 (332,352 of 333,845 prompt tokens cached from the first run; 13,298 completion); Kimi K3.1 Pro (`moonshotai/Kimi-K3.1-Pro`, judge `kimi-k3.1-pro`) $1.25 (333,792 prompt, 47,680 cached, 66,425 completion; list prices $2.00 / $0.20 cached / $10.00 per 1M, given by the user); `effort_probe.py` (12 calls on 3 trajectories) $0.38; `thinking_probe.py` (10 tiny calls) about $0.03 (completion tokens × list price; its usage wasn't recorded). Baseten total so far about $2.29 of $100 (estimates, not from a bill).

**Daytona (sandboxes, $300 credit, v0 API):** `experiments/261210_pilot50/` (2026-12-10, `vtc run`/`vtc grade`): `pilot50-small-w8-nebius-s1` agent $0.12 + $3.38 + $5.70; `batch200-mini-pagetext-w8-free-s1` agent $2.43, grading $0.11 (exploratory grade, dirty tree); `pilot50-mini-pagetext-w8-free-s1` agent $0.59, grading $0.02; `pilot50-mini-pagetext-w8-paid200k-s1` agent $0.64, grading $0.03 (wall time at list prices, not from a bill). `experiments/261209_mini_pagetext/` `mini-pagetext-w8-free-s2` $0.13 and `mini-pagetext-w8-paid200k-s2` $0.02; `experiments/261209_nebius_probe/` `nebius-daytona-l3w8-small-s2` $0.59, `nebius-daytona-l3w8-small-cachekey-s2` $0.81, `experiments/261209_caveman/` `daytona-l3w8-small-caveman-s2` $0.17 and `daytona-l3w8-small-ultracave-s2` $0.15 (wall time, not from a bill; grading on Modal $0.03, $0.03, $0.04). `experiments/261209_task_env/` (2026-12-09): `daytona-l3w8-small-s2` $0.31, `daytona-l3w8-small-rest20-s2` $1.95 (2 CPUs / 4 GiB / 10 GiB, wall time at list prices, assuming a v0 CPU bills as one vCPU; not from a bill). `experiments/261209_daytona_smoke/` (2026-12-09): agent sandboxes $0.03 (3 instances, 2 CPUs / 4 GiB / 10 GiB, wall time at list prices, assuming a v0 CPU bills as one vCPU), plus the environment check, the network test and two debugging sandboxes (each under a minute; well under $0.01 together). Image snapshots: storage not priced on the pricing page. Not from a bill.

`experiments/261207_graphic_markers/` (2026-12-08): agent sandboxes $0.42, grading $0.03 for `l3k3-stitch-bb-fill-reuse-small-s2` (wall time, not from a bill); its readback probes ran on the free Tinker variant ($0) with no Modal. `offline-l0-free-s2` (network blocked): agent sandboxes $0.19, grading $0.03 (wall time, not from a bill). `offline-l3k3-pk10w60-reuse-small-s2`: agent sandboxes $0.32, grading $0.03 (wall time, not from a bill). `offline-l0-note-free-s2`: agent sandboxes $0.19, grading $0.03 (wall time, not from a bill). `offline-l3k3-whole12-reuse-small-s2`/`-s3`: agent sandboxes $0.30 + $0.26, grading $0.04 + $0.03 (wall time, not from a bill). `offline-l3k3-whole12-reuse-small-rest20-s2`/`-s3`: agent sandboxes $2.53 + $2.88, grading $0.05 + $0.04 (wall time, not from a bill).
