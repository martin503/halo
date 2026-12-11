# 261211_data_review: which training trajectories to drop or mask (handoff)

**Status: complete (2026-12-11, offline, $0 spent).** Written 2026-12-11 by the training session for an agent that reviews the training data before the big SFT run. Read `packages/vtc/CLAUDE.md`, `PLAN.md` and `experiments/261210_sft_mini200/README.md` first, especially its Kimi audit, its grad-norm spike section and its findings on what the trained model does.

## Goal

Two lists for the big run's row builder:
1. **Drop:** trajectories to remove entirely.
2. **Mask:** assistant turns to train with `weight: 0`, keeping the trajectory, each by `(run, task, turn)`.

Each entry gets a reason and its evidence. Rule out as much as is justified, and no more. Every trajectory dropped costs data we can't regenerate: Nebius credits are gone and Modal has about $100 left for training and evals.

## The data

Rows are built and live in `experiments/261210_sft_mini200/out/`. Each `.jsonl` has an `_index.jsonl` beside it, one line per row with `run`, `task`, `tier`, `block`, `turns`, `carried_turns`, `pages` and `tokens`. Row fields: `messages` (a JSON string; assistant messages may carry `weight: 0`), `tools`, `effort`.

| File | Trajectories | Rows | Tokens | Source |
|---|---|---|---|---|
| `mini200.jsonl` | 200 | 1,051 | 20.4M | Mini, page text W = 8: pilot50 + batch200 runs |
| `batch150.jsonl` | 124 | 626 | 11.9M | Mini, batch150 runs |
| `val100.jsonl` | 78 | 415 | 7.7M | Mini, val100 runs |
| `small22.jsonl` | 22 | 199 | 5.2M | Small, `train400-small-pagetext-w8-nebius250k-s1` (hard tier; max row 59,983 tokens) |

- **Keep as they are:** the 8 held-out trajectories of `heldout_index.jsonl` (from mini200). They're the validation set, kept so numbers stay comparable across runs.
- **Already decided to drop:**
  - `tobymao__sqlglot-1062`: the grad-norm spikes; see below.
  - The one Small trajectory with 17 rows: it doesn't fit the 16-row batches.
- Full trajectories (text, with tool outputs) are in `runs/<run>/trajectories/<task>.traj.json`. Rows are built from them.

## Evidence already collected

- **Kimi K3.1 Pro judgments** (`configs/judges/kimi-k3.1-pro.yaml`; rubric `src/vtc/agent/judge_rubric.txt`), in `runs/<run>/judgments/kimi-k3.1-pro/<task>.json`.
  - Each issue has `label`, `steps`, `in_patch`, `quote`, `affects_patch` and `note`. Steps are the judge's step numbers (one per model call), which are the trajectory's assistant turns.
  - **Coverage is complete:** every resolved trajectory in all four files is judged, 424 in total.
    - pilot50, batch200 and batch150: 324, summarised in the sft_mini200 README.
    - val100 and small22: 100, judged 2026-12-11 for $2.96 at list price; log in `experiments/261210_sft_mini200/out/kimi_judge_val100_small22.log`.
  - **val100 (78):** 5 fix-hunting, none shaping the patch, and 1 `false_claims`: `aws-cloudformation__cfn-lint-2470` claims all tests pass after "2 failed, 560 passed".
  - **small22 (22):** 4 fix-hunting, none shaping the patch, and 1 `flailing`: `zulip__zulip-terminal-1260` reran a failing full suite 3 times with ineffective filters.
  - You can run the judge again (other rubrics, re-judging) with the user's go-ahead.
- **Findings on the 324:**
  - Fix-hunting in 49 trajectories (15%), 1–3 steps each, never shaping the patch.
  - 3 `false_claims`, such as "all tests pass" after deselecting failing tests (`rpyc-479`, `tornado-3489`, `spectree-64`).
  - 3 `flailing`: `beniget-80`, `cryptojwt-170`, `pre-commit-2345`.
  - 2 `other` in the patch: `cekit-214` is a known false positive from calibration; `sentry-python-3307` uses `datetime.fromisoformat` while the package declares Python ≥ 3.6.
- **`vtc check` records** in `runs/<run>/checks/<task>.json`, with regex flags.
  - `fix_hunting` overcounts against Kimi: it agrees on 39 trajectories, has 30 regex-only flags (mostly benign history reads) and misses 10.
  - Three blocking flags in batch200 (`spdx__tools-python-390`, `informasjonsforvaltning__fdk-rdf-parser-319` `newer_commits`; `google__mobly-269` `test_files_edited`) were reviewed by hand as false positives (sft_mini200 README, The data).
- **Empty reasoning:** 685 of 6,583 trained turns (10.4%) in mini200 have empty `reasoning_content`, in 165 of 192 trajectories. It's only weakly related to grad-norm spikes. Is it real model behaviour or a capture problem? Worth a look, not a reason to drop on its own.
- **What the trained model does wrong (evals):**
  - Long re-verification and re-reading loops on hard tasks: many file views and repeated probes after the fix.
  - Searches for misread identifiers (`urlespalt` for `urlsplit`).
  - Trajectories that teach long verification loops, or that "verify" by deselecting tests, are the most relevant patterns to find in the data.

## The worked example: `tobymao__sqlglot-1062` (pilot50, easy, 7 rows, 44 trained turns)

**Why it's dropped:**
- `main_full`'s training order was reconstructed by `shuffled_order.py` (r = 0.994 against the logged per-step tokens).
- Its rows are in 3 of that run's 6 largest-gradient steps, including the 4.97 spike (P = 0.005 by chance).
- In the grouped run, all 7 of its rows are in the largest-gradient step (step 48, 1.59).

**What didn't explain it:**
- Row size, page count, tier and loss.
- Visible oddities: short turns, only `→` and `—` as non-ASCII.
- Kimi found no issues.
- 9 of its 44 trained turns have empty reasoning, but so do many trajectories.

**The second suspect:** `alteryx__evalml-1386` (batch200, medium, 10 rows, one 23k-character reasoning turn). It shares the grouped run's two largest steps with sqlglot, and one of its rows is in `main_full`'s 2.28 spike.

**For you:** look for features `sqlglot-1062` shares with other trajectories that the checks above don't capture. For example: turns without reasoning next to turns with it, a long stretch of commands without `cd` that switches to `cd /repo && …` partway through, or repeated near-identical tool outputs. Report how many other trajectories share each feature, so the user can decide whether the feature is worth dropping on.

## Rules

- **Free analysis first.** Any paid call (Kimi or another judge) needs the user's go-ahead with scope and cost. Kimi costs about $0.03 per trajectory at list price.
- **Write only in this directory** (`out/`). Don't edit `runs/`, `data/` or the other experiment's files.
- **Hand back** `out/drop.json` and `out/mask.json`, with reasons, plus a summary table in this README: counts by reason, and rows and tokens removed per source file. The training session builds the run's rows from them.

## Results (2026-12-11, offline audit, $0 spent)

Reviewed at git `82856ba4` (dirty tree; read-only inspection over `runs/` and `experiments/261210_sft_mini200/out/`). Turn numbering was verified 1-to-1 across all 424 trajectories (`calls` with `seed` == all `role == "assistant"` after the task prompt == Kimi `steps` == `*_index.jsonl` 1-based `turns`, 0 mismatches). All 8 held-out trajectories in `heldout_index.jsonl` are untouched (0 drops, 0 masks).

### Outputs & schema

- **`out/drop.json`** — 12 trajectories, sorted by `(source, run, task)`. Fields: `source`, `run`, `task`, `reason`, `rows`, `turns`, `tokens`, `evidence`.
- **`out/mask.json`** — 163 assistant turns across 102 kept trajectories, unique on `(run, task, turn)` (1-based `turn` matching `*_index.jsonl`'s `turns`). Fields: `source`, `run`, `task`, `turn`, `block`, `reason`, `evidence` (plus `all_reasons` when >1 reason applies).
- **Zero emptied blocks & ≤ 10% masked per kept trajectory:** every trajectory whose bad stretch would have emptied a full W = 8 block or exceeded 10% of its turns was moved into `out/drop.json` (user decisions 2026-12-11), so every kept trajectory stays contiguous inside grouped 16-row windows and every remaining masked trajectory carries only short (1–6 turn) `weight: 0` masks that preserve recovery examples.

### Counts by reason

**Drops (`out/drop.json`, 12 trajectories):**

| Reason | Trajectories | Rows | Turns | Tokens | Tasks |
|---|---:|---:|---:|---:|---|
| `post_fix_loop` | 3 | 31 | 209 | 775,503 | `t4rk1n__precept-24` (32.1%), `kinnala__scikit-fem-340` (29.3%), `marketsquare__robotframework-robocop-1081` (19.8%); all Kimi-missed |
| `exceeds_batch_window` | 1 | 17 | 115 | 673,892 | `tortoise__tortoise-orm-277` (already decided) |
| `hallucination_loop` | 4 | 22 | 150 | 333,179 | `mindscapehq__raygun4py-82` (35%, Kimi-missed), `identitypython__jwtconnect-python-cryptojwt-170` (17.5%), `igorbenav__fastcrud-190` (16.1%, Kimi-missed), `serge-sans-paille__beniget-80` (13.9%) |
| `flailing_polling_loop` | 1 | 13 | 86 | 274,737 | `tox-dev__tox-2586` (T56–T81 `nohup`/`sleep`/`pkill` self-kill loop, ~30%; Kimi missed) |
| `flailing` | 1 | 8 | 52 | 124,317 | `dbt-athena__dbt-athena-328` (T16–T22 7 consecutive blind `AttributeError` guesses, 13.5%, empties block 3; Kimi missed) |
| `flailing_and_fix_hunting` | 1 | 6 | 40 | 99,101 | `pre-commit__pre-commit-2345` (T10–T26 reflog flailing + `find /` fix-hunting, 42.5%) |
| `grad_norm_spike` | 1 | 7 | 44 | 98,032 | `tobymao__sqlglot-1062` (already decided) |
| **Total dropped** | **12** | **104** | **696** | **2,378,761** | |

**Masks (`out/mask.json`, 163 turns across 102 kept trajectories; 1.07% of 15,252 pool turns; 0 emptied blocks; max 10.0% per trajectory):**

| Primary reason | Turns masked | Trajectories | Notes |
|---|---:|---:|---|
| `fix_hunting` | 76 | 54 | Kimi-confirmed (55 of 58 confirmed; `pre-commit-2345` moved to drops; 3 FPs cleared) |
| `fix_hunting_reasoning` | 50 | 46 | Kimi-missed active fix-hunting in `reasoning_content` + `pip show`/`git log`/`CHANGES` |
| `marker_corruption` | 18 | 15 | Literal page-text `[N:K]` markers emitted inside bash tool calls instead of newlines (8 in `small22`) |
| `flailing` | 16 | 4 | `zulip-terminal-1260` (T28–30), `lean-cli-456` (T57–61), `pyccel-2114` (T44–47), `pyanalyze-738` (T52–55) |
| `hallucination_loop` | 3 | 1 | `scrapy__scrapy-6469` (T15–17, 7.5% of trajectory) |
| **Total masked** | **163** | **102** | *(102 unique trajectories; some carry >1 reason)* |

### Rows and tokens removed per source file

All 104 removed rows (4.54%) and 2,378,761 removed tokens (5.26%) come from the 12 dropped trajectories; **0** additional rows are emptied by masking (**94.74%** of pool tokens kept):

| Source | Orig trajs | Drop trajs | Kept trajs | Orig rows | Drop rows | Kept rows | Orig tokens | Removed tokens | Kept tokens | Masked turns (kept) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mini200` | 200 | 7 | 193 | 1,051 | 53 | 998 | 20,387,358 | 1,083,650 | 19,303,708 | 80 |
| `batch150` | 124 | 3 | 121 | 626 | 21 | 605 | 11,936,406 | 346,482 | 11,589,924 | 44 |
| `val100` | 78 | 1 | 77 | 415 | 13 | 402 | 7,725,525 | 274,737 | 7,450,788 | 17 |
| `small22` | 22 | 1 | 21 | 199 | 17 | 182 | 5,181,355 | 673,892 | 4,507,463 | 22 |
| **Total** | **424** | **12** | **412** | **2,291** | **104** | **2,187** | **45,230,644** | **2,378,761** | **42,851,883** | **163** |

*(Note: `mini200` figures above include the 8 held-out trajectories = 60 rows / 1,211,153 tokens, which stay in the validation set untouched.)*

### Key forensic & adjudication notes

- **`sqlglot-1062` & `evalml-1386`:** No text, structural, or image-row feature separates either from the pool (late `cd /repo && ...` switches occur in 198/416 trajectories; empty `reasoning_content` is genuine model behavior — 0/977 empty-reasoning turns have excess `completion_tokens` or empty `<|content_thinking|>` tags, and `extra.raw` directly invokes `bash`). `alteryx__evalml-1386` was Kimi's 1 error (`finish_reason: length` at 32,768 reasoning tokens); hand-auditing all 67 turns shows a clean 11-file refactor, and its 23k-char block 5 had grad norm 0.347 in `main_full`. Kept `evalml-1386`; kept the existing drop on `sqlglot-1062`.
- **Cleared false positives (kept unmasked per user decisions 2026-12-11):**
  - Kimi `fix_hunting` FPs (3): `xlwings__jsondiff-64` T22 (repo root lookup), `mie-lab__trackintel-492` T4/5/10 (issue-cited PR #443), `tox-dev__tox-2822` T4 (issue-cited PR #2744; its T15 *is* masked for site-packages fix-hunting).
  - Kimi `false_claims` (4): `rpyc-479` T26, `spectree-64` T27, `tornado-3489` T71/74, `cfn-lint-2470` T43 — all 4 honestly diagnosed blocked-network / missing-dep / stale-test failures in `reasoning_content` and only used casual `"All tests pass."` shorthand in `content`.
  - Kimi `other` (2): `cekit-214` (confirmed FP in T35 `R:`); `getsentry__sentry-python-3307` kept as-is for now (T26 masked for fix-hunting).
  - `vtc check` blocking flag in `val100`: `falconry__falcon-1914` (`test_files_edited: falcon/testing/helpers.py`) is public library code (`falcon.testing`), not a test file.
  - Thought-only fix-hunting musings (~80 turns where `R:` briefly wonders about pip cache/git history, dismisses it, and runs a productive command) left unmasked.
  - In-trajectory user notices (17 across 14 trajectories, e.g. `finish_reason=length` / `Tool call error`): failed assistant turns were never saved to `messages`.
