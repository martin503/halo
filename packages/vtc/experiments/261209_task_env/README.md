# 261209 Task environment fixed on Modal; Modal vs Daytona with W = 8

## Question

1. With the agent's commands in the task's real environment (`bash -c`, swebench env added to the image's, so `BASH_ENV` activates the testbed conda env), how do Mini L0 and Small W = 8 do on easy15, against the same configs with Modal's old environment (`sh -c`, env replaced, system Python; PLAN.md decision log 2026-12-09)?
2. Does Daytona give the same results as Modal for the same config (W = 8, easy15), and does it hold on the harder rest20?

User decisions 2026-12-09: lock W = 8; fix Modal's environment; run W = 8 on Daytona for easy15 and rest20, and L0 and W = 8 on fixed Modal.

## Setup

- **The fix** (`src/`): `Sandbox.task_env: bool` (run config). On Modal with `block_network: true` it selects `vtc.agent.sandbox.TaskEnvModalEnvironment`, which runs each command through SWE-ReX as argv `['env', 'K=V', ..., 'bash', '-c', command]` with no `env` (so the runtime's, i.e. the image's, environment is inherited and swebench.yaml's variables are added). False (the default) keeps the old behaviour, so earlier configs mean what they ran with. Daytona configs must set it (Daytona always behaved this way).
- **Check** (`check_env.py configs/modal-l0-free-taskenv.yaml`, 2026-12-09): `docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest` on Modal with the fix: `python` → `/opt/miniconda3/envs/testbed/bin/python`, Python 3.6.13; `import django, asgiref` works; `CONDA_DEFAULT_ENV=testbed`, `PAGER=cat`, bash. Before the fix the same image gave `/usr/bin/python` 3.10.12 without the dependencies.
- **Configs** (`configs/`), each a copy of an earlier config with only the listed change:
  - `modal-l0-free-taskenv`: `offline-l0-free` (261207_graphic_markers; Mini, text, Tinker free, Modal 1 CPU / 2 GiB, 3300 s) + `task_env: true`.
  - `modal-l3w8-small-taskenv`: `offline-l3w8-whole12-reuse-small` (261208_block_rows; Small, W = 8, Modal 1 CPU / 2 GiB, 7200 s) + `task_env: true`.
  - `daytona-l3w8-small`: the same on Daytona, 2 CPUs / 4 GiB / 10 GiB disk (the Daytona smoke's shape; Modal's shapes are not the same units), 15 workers.
  - `daytona-l3w8-small-rest20`: the same on `swebench-verified-100-rest20`, 10 workers; launched after the Daytona easy15 run finishes cleanly.
- `src/` at `7df814fd`, dirty tree (the Daytona back-end and the fix). Run from the Claude Code sandbox with `SSL_CERT_FILE` = certifi's bundle.

```bash
cd packages/vtc
export SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem
HF_HUB_OFFLINE=1 uv run python experiments/261209_task_env/agent.py run configs/<config>.yaml --seed 2 --max-tasks <15|20>
HF_HUB_OFFLINE=1 uv run python experiments/261209_task_env/agent.py grade configs/<config>.yaml --seed 2 --max-tasks <15|20>
```

Cost caps from the dry runs (every sandbox to its timeout): Modal L0 $2.85, Modal W = 8 $5.94, Daytona W = 8 easy15 $5.19, rest20 $6.92. Expected Tinker: L0 $0 (free), W = 8 easy15 about $0.5 each (the earlier W = 8 run: $0.49), rest20 about $2–3 (k = 3 rest20: $2.27–2.52 per seed with a 55-minute limit).

## Results

### easy15 (seed 2, exploratory; `compare.py easy15`)

All five runs: 15/15 submitted, 0 infrastructure errors. Compaction = text-mode prompt tokens / sent prompt tokens; peak vs L0 = median over instances of the old-env Mini L0 run's peak prompt / this run's; failed commands = observations where the command did not run to an exit code; Tinker $ from recorded tokens at Small's list prices (Mini runs are on the free variant).

| Run | Resolved | Calls (median) | Compaction | Peak vs L0 | Prompt sent | Cached | Completion | Failed commands | Tinker $ |
|---|---|---|---|---|---|---|---|---|---|
| Mini L0, Modal old env (`offline-l0-free-s2`) | 14/15 | 513 (37) | 1.00 | 1.00 | 9.48M | 9.01M | 181k | 3 | free |
| **Mini L0, Modal fixed** | 13/15 | 434 (27) | 1.00 | 1.14 | 8.25M | 7.83M | 154k | 3 | free |
| Small W = 8, Modal old env (`offline-l3w8-whole12-reuse-small-s2`) | 14/15 | 535 (30) | 2.07 | 2.32 | 5.38M | 4.80M | 172k | 3 | 0.49 |
| **Small W = 8, Modal fixed** | 14/15 | 481 (35) | 1.99 | 2.01 | 4.60M | 4.07M | 147k | 4 | 0.43 |
| **Small W = 8, Daytona** | 14/15 | 533 (35) | 2.14 | 2.10 | 5.87M | 5.27M | 158k | 6 | 0.50 |

- The fixed environment cuts calls at L0 by 15% (513 → 434) and at W = 8 by 10% (535 → 481), with the same resolves within noise (Mini L0's two misses, `django__django-13925` and `django__django-11848`, are the two instances that flip between runs). Per-instance calls drop most where the old runs had to work around the missing test dependencies (e.g. `scikit-learn__scikit-learn-15100` 21 → 10, `scikit-learn__scikit-learn-14141` 21 → 9 at L0).
- Daytona and fixed Modal agree: 14/15 each, missing the same instance (`django__django-13925`), compaction 2.14 vs 1.99. Daytona's 533 calls include `scikit-learn__scikit-learn-14710` at 74 (Modal fixed: 24, 1,796 s); other instances swing both ways, as between Modal runs.
- Failed commands differ in kind: on Modal all 4 are SWE-ReX transport errors (`ContentLengthError`, a truncated runtime response; 1–6 per run in every Modal run so far), on Daytona all 6 are genuine 60 s command timeouts (`Timeout (60s) exceeded while running command`, the same wording as SWE-ReX's). Daytona had no infrastructure failure.
- Cost: Modal sandboxes $0.21 (L0) + $0.24 (W = 8), Daytona $0.31 (wall time at list prices); grading $0.04 each. Tinker $0.43 + $0.50 (estimates).

### rest20 (Daytona W = 8, seed 2, exploratory; `compare.py rest20`)

The comparison runs differ in more than the back-end: Mini's baseline had the network open, the old environment and the paid variant's 262k context; the k = 3 runs had a 55-minute limit (7 and 11 instances cut off) and the old environment. Peak vs L0 = median over instances of Mini's baseline peak / this run's.

| Run | Resolved | Exit statuses | Calls (median) | Compaction | Peak vs Mini L0 | Prompt sent | Cached | Completion | Tinker $ |
|---|---|---|---|---|---|---|---|---|---|
| Mini L0 paid, Modal old env, network (`baseline-l0-paid-s1`) | 18/20 | Submitted 20 | 1,636 (64) | 1.00 | 1.00 | 96.1M | 94.4M | 830k | (Mini, see ledger) |
| Small k = 3, Modal old env, 55 min, seed 2 | 12/20 | Submitted 13, TimeExceeded 7 | 1,380 (69) | 2.54 | 2.79 | 20.7M | 16.2M | 679k | 2.52 |
| Small k = 3, Modal old env, 55 min, seed 3 | 8/20 | Submitted 9, TimeExceeded 11 | 1,211 (67) | 2.46 | 3.04 | 17.4M | 13.2M | 613k | 2.27 |
| **Small W = 8, Daytona, 2 h** | **13/20** | Submitted 16, ContextOverflow 4 | 1,684 (70) | 2.86 | 2.27 | 45.2M | 42.4M | 1,073k | 3.19 |

- 20/20 instances ran without an infrastructure error (10 workers, 2 CPUs each, next to the last easy15 sandboxes; no Daytona quota error).
- Of the 7 misses, 4 are context overflows at the 65,536-token cap (`django__django-10554`, `django__django-15098`, `sphinx-doc__sphinx-10614`, `sympy__sympy-13878`; 133–188 calls, 57–106 min) and 3 submitted but unresolved (`django__django-14315`, `psf__requests-1921`, which Mini misses too, `sphinx-doc__sphinx-8265`). Every instance finished within the 2 h limit; `django__django-11555` (127 calls, 56 min) was resolved past the old 55-minute limit.
- Long trajectories: 45.2M prompt tokens sent (2.2× k = 3 seed 2), 94% cache hits, so $3.19 of Tinker against $2.52.
- Failed commands: 7, all genuine 60 s timeouts (none on Modal's transport).
- Cost: Daytona sandboxes $1.95 (wall time at list prices), grading $0.06 on Modal, Tinker $3.19 (estimate).

**SFT rows from the W = 8 trajectories** (`block_rows.py --windows 8`, resolved only):

| Run | Rows per trajectory, median (min–max) | Rows | Row tokens, median / max | Over H200 (19,155) | Over B300 (50,048) | Training tokens per trajectory, median |
|---|---|---|---|---|---|---|
| Modal fixed, easy15 | 5.0 (2–9) | 63 | 10,919 / 25,158 | 7 | 0 | 54,236 |
| Daytona, easy15 | 5.5 (2–11) | 75 | 13,146 / 28,283 | 14 | 0 | 55,014 |
| Daytona, rest20 | 8 (3–18) | 119 | 19,643 / 64,018 | 61 | **6** | 118,113 |

On harder tasks half the rows exceed H200's limit and 6 exceed B300's: either the Halo fused-loss fix (`../261208_halo_flce_inkling2/`) raises the limit, or rows above it are dropped or the context cap is lowered.

## Conclusion

The fixed environment works on both back-ends and saves 10–15% of calls on easy15 at the same resolve rate. Daytona matches fixed Modal on easy15 (14/15 each, same miss) and runs rest20 without infrastructure errors; it has none of Modal's transport errors. On rest20, W = 8 with a 2 h limit resolves 13/20 (k = 3 with 55 min: 12 and 8), and its remaining failures are mostly the 65,536-token context cap, not time. Data generation can run on Daytona with W = 8.
