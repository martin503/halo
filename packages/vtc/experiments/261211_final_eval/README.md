# 261211_final_eval: the final eval's 100 tasks (handoff)

**Status: done.** Final 100 in `configs/tasks/swebench-verified-final100.yaml`. Baselines on them: W8 page text 85/100, L0 text 88/100 (see Results). Open for the user: keep or replace `psf__requests-2317`. The selection rule changed from the handoff below: see Progress → Selection rule. The W8 run's overflows play no part in the selection. 30 of them were tiered on paid at 150k: 19 medium, 11 hard (see the last Results section). An L0 text-mode baseline on the final 100 (free, overflows on paid at 250k) follows the selection. Written 2026-12-11 by the training session for an agent that builds the final eval in parallel. Read `packages/vtc/CLAUDE.md` and `PLAN.md` first. Their rules on money, secrets and results apply.

## Progress (final-eval session, 2026-12-11)

- **Sample:** `configs/tasks/swebench-verified-final200.yaml`, written by `select_final.py sample` (run with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`, cached `princeton-nlp/SWE-bench_Verified` revision `c104f840cc67f8b6eec6f759ebc8b2693d585d4a`). **Seed 20261211.** Pool: the 400 test instances outside `swebench-verified-100`, in the dataset's order; `random.Random(20261211).sample(pool, 200)`, kept in sampled order. Repos: django 97, sympy 29, sphinx 19, matplotlib 14, xarray 11, sklearn 9, astropy 7, requests 4, pylint 4, pytest 4, seaborn 2.
- **Run configs:** `configs/runs/final200-mini-pagetext-w8-free.yaml` and `-paid150k.yaml`. Compared with val100's, they differ only in id, tasks, `wall_time_limit_seconds: 5400`, `runtime_timeout_seconds: 5700` and 24 workers (Daytona listed 0 live sandboxes at 12:28; batch150 ran 24 on an empty org).
- **Dry run:** `uv run vtc run configs/runs/final200-mini-pagetext-w8-free.yaml --seed 1 --max-tasks 200 --dry-run` → 200 to run, 24 workers, sandbox cost cap $52.61 (every sandbox for its full 5,700 s TTL).
- **Clock:** mini-swe-agent 2.4.6 starts the wall clock when the agent is built, after the sandbox exists, so Daytona snapshot builds don't count. It checks the limit at the start of each step, so a Submitted task can run past 5,400 s by its last step.
- `select_final.py` also writes the overflow task file (`overflow`, from the free run's records) and the final 100 (`final`, the first 100 Submitted in sampled order, free or paid). Each step asserts that no infrastructure errors are left and that the paid run covers exactly the free run's overflows. It never overwrites a task file.

### Finding: the 1 h 30 min cut on Tinker text time doesn't bound the B200 eval time

Teacher-setting runs on Tinker never come near 5,400 s. Longest wall time per run: val100 free 601 s, val100 paid 1,643 s, batch150 free 677 s, batch150 paid 1,263 s. On Verified, text mode L0 on paid Tinker (`baseline-l0-paid-s1`) submitted all 100, median 380 s, max 1,590 s, 64 calls median, 195 max. Its peak prompt was over 65,536 on 44 and over 150,000 on 3. So the rule as written keeps every task that doesn't overflow at 150k or hit 250 steps, probably about 95% of the sample.

The B200 image eval is much slower on the same instances. rest20, grouped 62, W = 8 images, 20 workers, against L0 Tinker on the same task:

| Instance | B200 images | L0 Tinker text |
|---|---|---|
| sphinx-10614 | LimitsExceeded, 5,112 s, 250 calls | 820 s, 165 calls |
| django-13449 | 3,856 s, 146 calls | 291 s, 53 calls |
| sphinx-8120 | 3,676 s, 181 calls | 410 s, 81 calls |
| sphinx-8265 | 2,932 s, 158 calls | 916 s, 140 calls |

On rest20 the B200 sampled for about 25 s per call, against about 3.4 s (median) on Tinker for L0. Five more rest20 tasks were still running when the GPU was stopped. Slower per call on the B200, plus more calls in image mode, make the per-task ratio of B200 to Tinker wall time 1.7–13× on rest20 (0.7–9.5× on easy15 with the same checkpoint, 13 workers). Whether the final eval finishes in 2 h depends on the eval's own `wall_time_limit_seconds` and on the server's throughput at 100 concurrent tasks, not on this cut.

**User's decisions after this finding (2026-12-11):**
- Find a rule from Tinker and Daytona runs that predicts which tasks finish within 2 h on the B200. That predicted B200 time is the only filter.
- Rerun all overflows on paid, so the chosen 100 have a teacher-setting baseline for the report.
- No 150k cap: `final200-mini-pagetext-w8-paid150k.yaml` was replaced by `final200-mini-pagetext-w8-paid262k.yaml` (no `context_tokens`, so the paid variant's 262,144).
- The free run was launched with `--allow-dirty` (only configs, docs and experiments uncommitted).

### Finding: what makes a task slow on the B200 (offline, $0)

`b200_calls.py` gives a per-call table of the five B200 runs (easy15 base / full13 / full65 / grouped62, rest20 grouped62), from each trajectory's `extra`. `sample_seconds` times only the HTTP request: rendering and token counting happen before it, under a lock. `b200_tasks.py` pairs each B200 grouped62 task with the same instance's Tinker runs. Those are L0 text (`runs/baseline-l0-paid-s1`, all 34) and, on easy15 only, the teacher setting (`261209_mini_pagetext` `mini-pagetext-w8-free-s2`).

- **Cold-server stall:** the first call of all 15 rest20 tasks that have trajectories took 460–479 s (about 2k-token prompts, 15 in flight), 27% of rest20's call time. Removed below. The eval should warm the server before starting tasks.
- **Per-call cost on the B200** (grouped62, easy15 + rest20, 1,684 calls, least squares, R² 0.55): about **6.9 s fixed + 0.28 s per 1k image tokens + 12.4 s per 1k completion tokens**, and nothing measurable per text token. vLLM reported no cached prompt tokens on any call. Tinker's L0 median is 3.4 s per call.
- **Not saturated at 15:** aggregate throughput grew almost linearly with in-flight requests (correlation 0.85–0.97 over 2-minute bins). The highest bin was about 16.6k prompt and 724 completion tokens/s at 14 in flight. Behaviour at the final eval's 100 concurrent tasks is unmeasured.
- **So B200 time ≈ calls × (7 s + image context) + decode.** Long trajectories pay twice: more calls, each carrying more pages. The adapter sometimes takes far more calls than text mode (django-13449: 53 → 146; sphinx-8120: 81 → 181).

Spearman correlation of L0 features with B200 task time (34 tasks: easy15's 14 with records, rest20's 20, the 5 still running at the GPU stop counted as slowest):

| L0 feature | Spearman |
|---|---|
| peak prompt | 0.90 |
| summed prompt over calls | 0.88 |
| cost model (calls·7 + completion·0.0124 + summed prompt·0.00014) | 0.84 |
| completion tokens | 0.81 |
| calls | 0.79 |
| Tinker wall time | 0.70 |

The 5 rest20 tasks still running at the GPU stop had L0 peaks of 225k, 158k, 127k, 125k and 60k (sphinx-8621). Keeping tasks by L0 peak, then the B200 times (stall removed) of the slowest kept:

| L0 peak ≤ | Kept of 34 | Slowest kept (s) |
|---|---|---|
| 50,000 | 21 | 1,457, 1,391, 1,316 |
| 56,000 | 22 | 3,206, 1,457, 1,391 |
| 65,536 | 25 | sphinx-8621 (still running at the stop), 3,386, 3,206, then ≤ 1,457 |

Teacher and L0 peaks of the same easy15 instance differ by sampling noise (e.g. 57,027 vs 27,099; 12,321 vs 18,712), so either is a proxy. Caveats: one sample per task on each side, 34 tasks, one checkpoint (grouped 62), 13–20 workers.

Sample extension: `random.Random(20261211).sample(pool, 400)[:200]` equals the 200 drawn, so the sample is a seeded permutation of the pool and can be extended in order if too few pass.

### Selection rule (user decision, 2026-12-11, after the finding above)

**The final 100 are the first 100 instances, in the sample's seeded order, that end `Submitted` in the free run** (`final200-mini-pagetext-w8-free`: base Mini, page text W = 8, free Tinker 65,536-token context, 5,400 s wall limit). That's the training data's easy tier. It replaces "Submitted within 1 h 30 min on free or paid": text-mode peak prompt is the best predictor of B200 time in the calibration above, and the 65,536 limit kept 25 of 34 calibration tasks, all but three at ≤ 1,457 s on the B200. Resolved status plays no part.

- **No paid rerun** (user decision): every overflowed task is excluded by the rule, so it would add nothing to the 100's teacher baseline. The paid config was deleted unrun.
- The 100's teacher-setting baseline comes from grading the free run over the sampled prefix that holds the 100 (overflows in it have empty patches and need no sandbox).
- `select_final.py final` writes `configs/tasks/swebench-verified-final100.yaml`. It asserts that every instance up to the 100th finisher has a free-run record without an infrastructure error.
- **For the training session:**
  - The rule lowers the risk but doesn't bound the eval. 2 of the 25 kept calibration tasks took about 56 min on the B200, and 1 was still running at the GPU stop. The eval needs its own `wall_time_limit_seconds` (TimeExceeded counts as unresolved, not dropped).
  - Warm the server before starting tasks (the 470 s stall).
  - The calibration ran at ≤ 15 concurrent requests. 100 is untested.
  - The 7 s fixed per-call cost and the absent prefix-cache hits are the levers that would let longer tasks in.
  - The kept tasks are the easy tier, where base Mini is near its ceiling (val100 easy: 51/56 resolved). That leaves little room to show differences.

### Results: W8 selection run and the final 100

`uv run vtc run configs/runs/final200-mini-pagetext-w8-free.yaml --seed 1 --max-tasks 200 --allow-dirty`, run `final200-mini-pagetext-w8-free-s1`. It ran 12:42–13:23 with 24 workers, at git `82856ba4` (`git_dirty: true`: only configs, docs and experiments uncommitted; `src/` clean).

| Stage | Count |
|---|---|
| Sampled | 200 |
| Submitted (free, 65,536) | 102 |
| ContextOverflow | 98 (49%) |
| Infrastructure errors | 0 |
| Other exits (LimitsExceeded, TimeExceeded) | 0 |
| Sampled prefix holding the 100th finisher | 196 (100 Submitted, 96 overflowed) |
| **Selected** | **100** |

- Longest wall time in the run: 579 s, far below the 5,400 s limit. Run summary: prompt 196,557,851 tokens (cached 178,792,064), completion 3,595,060, Tinker $0, Daytona $2.40 (list price from wall time, not a bill).
- `select_final.py final` wrote `configs/tasks/swebench-verified-final100.yaml`. Independently checked with grep over the records: the file equals the first 100 Submitted in the sampled order, 100 distinct ids, 0 shared with `swebench-verified-100`.
- Repos: django 52, sympy 14, sklearn 8, xarray 6, sphinx 6, matplotlib 4, pytest 4, astropy 2, requests 2, pylint 2.
- Teacher-run footprint of the 100 (median / p90 / max): calls 30 / 43 / 52; completion tokens 13,536 / 22,978 / 33,850; peak prompt 40,818 / 57,768 / 65,338; summed prompt 721k / 1.34M / 1.87M; Tinker wall 221 / 327 / 414 s.
- The B200 cost model (calls·7 + completion·0.0124 + summed prompt·0.00014) predicts a 500 s median and 899 s max. It ranks tasks but doesn't bound them: it misses the adapter's surges in calls (django-13449: model 932 s from its L0 run, actual 3,390 s).

### Results: teacher-setting baseline (W8 grading)

`uv run vtc grade configs/runs/final200-mini-pagetext-w8-free.yaml --seed 1 --max-tasks 200 --allow-dirty` graded on Daytona, 8 sandboxes, 13:24–13:32. Sandboxes ran 1,838 s, $0.14 list.
- All 200: 86 resolved, 16 unresolved, 98 empty patches (the overflows). No grading errors. No grade near the 1,800 s timeout (longest 432 s), so no Daytona sklearn slowdowns.
- **Final 100: 85/100 resolved** (base Mini, page text W = 8, free Tinker, one sample, dirty tree, so exploratory). By repo: django 45/52, sympy 12/14, sklearn 7/8, xarray 6/6, sphinx 5/6, pytest 4/4, matplotlib 3/4, astropy 1/2, requests 1/2, pylint 1/2. Unresolved: astropy-14182, django-11400, -14140, -14155, -14376, -15916, -16642, -16877, matplotlib-20859, requests-2317, pylint-4661, sklearn-12682, sphinx-9281, sympy-18199, -18763. Every one applied its patch and failed at least one FAIL_TO_PASS test.
- **`psf__requests-2317` can't be resolved in our grading environment.** Its FAIL_TO_PASS test `test_requests_history_is_saved` and 4 PASS_TO_PASS tests fail with `SSL: CERTIFICATE_VERIFY_FAILED` reaching httpbin.org: the old bundled CA store doesn't trust the site's current certificate. That happens whatever the patch, so it's unresolved for every arm. Keep it (equal penalty, ceiling 99/100) or replace it: user's decision.
- `vtc check`: the final 100 are all ok (flags: `dirty_tree` 100, `fix_hunting` 31, `network_blocked` 1). Outside the 100, `django__django-16502` (ContextOverflow) is not ok on `network_reached`. That's a false positive: the agent curled its own test server on `127.0.0.1:8791`.

### Second baseline: L0 text mode (user decisions, 2026-12-11)

Base Mini in plain text mode (L0, `InklingTinkerModel`) **on the final 100 only**, not used for selection. That gives two baselines on the final 100: text as it is (L0) and page text at W = 8 (the teacher setting, from the W8 run's records).
- `configs/runs/final100-mini-l0-free.yaml`: free Tinker 65,536, otherwise the same as the W8 run (effort high, 16,384-token replies, 250 steps, 5,400 s wall limit, Daytona with the network blocked and the task env), 24 workers.
- `configs/runs/final100-mini-l0-paid250k.yaml`: the free L0 run's ContextOverflow instances, rerun on paid Mini with `context_tokens: 250000`. Its task file `swebench-verified-final100-l0-overflow.yaml` comes from `select_final.py l0-overflow`. L0 keeps every observation as text, so it can overflow where the W8 run didn't. Verified L0 on paid peaked over 65,536 on 44 of 100, fewer expected on this easy tier.
- Order: W8 run done → `select_final.py final` → L0 free run (Daytona is free by then) → `l0-overflow` → paid L0 rerun → `vtc grade` on all three runs. The L0 baseline per instance is the paid record where the free one overflowed, else the free one, as the tiering runs did.
- Paid estimate: $0.05–0.15 per overflow (val100 and batch150 paid reruns at 150k averaged $0.09; overflows of easy-tier tasks should stop sooner, the 250k cap allows longer). That's roughly $1–5 for 10–30 overflows, plus about $0.03 Daytona each.

### Results: L0 runs on the final 100

- **Free:** `uv run vtc run configs/runs/final100-mini-l0-free.yaml --seed 1 --max-tasks 100 --allow-dirty`, 13:25–14:03, 20 workers. Outcome: 91 Submitted, 8 ContextOverflow, 1 `DaytonaBadGatewayError` (django-14771). The infrastructure error was retried by rerunning the same command (14:03–14:06): Submitted, 28 calls. **Final: 92 Submitted, 8 ContextOverflow.** Tokens: prompt 91,859,628 (cached 87,897,728), completion 1,631,562 (first pass). Tinker $0; Daytona $1.85 + $0.01 (list prices).
- **The 8 overflows** (`swebench-verified-final100-l0-overflow.yaml`, from `select_final.py l0-overflow`): django-12774, sphinx-9591, xarray-6461, django-14855, astropy-14182, sklearn-12682, sklearn-26323, sympy-24066. L0 peaks 63,547–65,484 tokens, against 37,924–56,790 for the same tasks in the W8 run. L0 also took more calls: 42–77, against 26–43.
- **Paid rerun:** `uv run vtc run configs/runs/final100-mini-l0-paid250k.yaml --seed 1 --max-tasks 8 --allow-dirty`. All 8 Submitted: calls 28–118, peaks 35,554–146,788, wall 125–1,124 s. Tokens: prompt 28,129,811 (cached 27,494,912), completion 282,039. **Tinker $0.65, Daytona $0.16** (list prices).
- **Grading:** free L0 on 92 patches, 81 resolved, 11 unresolved, $0.13 Daytona, longest grade 434 s. Paid L0 on 8 patches, 7 resolved (sklearn-12682 not), $0.01. `vtc check`: all 108 ok (informational flags only).

### Both baselines on the final 100 (exploratory: one sample each, dirty tree, Daytona grading)

| Baseline | Resolved |
|---|---|
| Teacher setting: page text W = 8, free Tinker 65,536 (`final200-mini-pagetext-w8-free-s1`) | **85/100** |
| L0 text: free Tinker 65,536, the 8 overflows on paid at 250k (`final100-mini-l0-free-s1` + `final100-mini-l0-paid250k-s1`) | **88/100** |

- Paired: 83 both resolved, 10 neither. Only W8: django-11728, sklearn-14629. Only L0: astropy-14182 (on the paid rerun), django-15916, django-16877, matplotlib-20859, sphinx-9281. With 5 vs 2 discordant, an exact McNemar test gives p ≈ 0.45, so no difference to claim. L0's figure includes a second sample on its 8 overflows, which W8 never needed: every one of the 100 finished on free by construction.
- Unresolved by both: django-11400, -14140, -14155, -14376, -16642, psf/requests-2317 (unresolvable in our grading environment, see above), pylint-4661, sklearn-12682, sympy-18199, -18763.
- Spend for this work, list prices: Tinker $0.65; Daytona $2.40 + $1.86 + $0.16 for the agent runs and $0.14 + $0.13 + $0.01 for grading. No Modal.

### Tiering 30 of the W8 overflows (user request, 2026-12-11)

The question: are the overflows medium (Submitted on paid under 150k) or hard (overflow again), as tiered in the training data? `select_final.py overflow30` wrote `configs/tasks/swebench-verified-final200-w8-overflow30.yaml`: the first 30 of the 98 overflows in the sample's seeded order (all within the first 58 sampled). None are in the final 100.
- Config `configs/runs/final200-mini-pagetext-w8-paid150k.yaml`: exactly `val100-mini-pagetext-w8-paid150k`'s settings (paid Mini, 150k cap, 2 h wall limit), apart from id, tasks and 24 workers.
- `uv run vtc run configs/runs/final200-mini-pagetext-w8-paid150k.yaml --seed 1 --max-tasks 30 --allow-dirty`. Dry-run Daytona cap $10.38. Estimate about $2.70 Tinker (val100 $0.091 and batch150 $0.086 per 150k rerun).
- **Result (run `final200-mini-pagetext-w8-paid150k-s1`): 19 medium (Submitted), 11 hard (ContextOverflow at 150k).** No errors or other exits. Hard share 11/30 = 0.37 (Wilson 95% 0.22–0.55), against 13/44 on val100 and 11/66 on batch150.
  - Medium: django-15278, -13821, -15375, -12965, -12754, -13344, -11964, -16315, -13964; sympy-15976, -21612, -24661, -19495; xarray-6938; matplotlib-22719, -20488; sphinx-8721, -7748, -10466. Peaks 45,178–135,903.
  - Hard: django-13112, -16263, -15280, -11087, -11433; sphinx-9229, -8548; matplotlib-20676, -25311; sympy-19040; xarray-4687.
  - **Resampling moves tasks across the 65,536 line.** 4 of the 19 medium peaked under 65,536 on this second sample (django-15278 53,096; matplotlib-22719 47,538; xarray-6938 56,326; sphinx-8721 45,178). They'd have been easy on another draw, so the selection's easy/overflow split is partly sampling luck, though still resolved-blind.
  - Tokens: prompt 123,045,881 (cached 117,037,568), completion 1,446,177. **Tinker $3.38** ($0.113 per task, above val100 and batch150), **Daytona $1.16** (list prices). Not graded.

## Goal

Build `configs/tasks/swebench-verified-final100.yaml`: **100 fresh SWE-bench Verified instances on which Inkling-2-Mini, in the training data's own setting, finishes within 1 h 30 min.** The trained adapter will be evaluated on these on our B200 vLLM server, and the competition requires each eval run to finish within 2 hours. The 30-minute margin covers model loading and our image mode's longer trajectories: on rest20 the adapter made about 1.3× the calls of text mode.

## Decisions already made (user, 2026-12-11)

- **Fresh tasks only.** Exclude every instance of `configs/tasks/swebench-verified-100.yaml`. That includes easy15 and rest20, which drove recipe and checkpoint decisions and will be the training's quick check (30mEval). Using them in the final eval would come close to the competition's "eval tuned on its own test items".
- **The selection rule is the run time, not the result.**
  1. Sample twice what's needed (200) from the remaining 400 Verified instances, with a fixed seed.
  2. Run base Mini on page text W = 8 (the teacher's setting), Tinker free first. Rerun the free run's context overflows on Tinker paid.
  3. Keep the instances that finish within 1 h 30 min (`exit_status` `Submitted`), whether resolved or not.
  4. Take the first 100 of those in the seeded order.
- **Document the selection** for the competition: seed, pool, rule, counts at each stage, and that resolved status played no part.
- Sandboxes on **Daytona** (Tinker serves the model). This work spends no Modal money.

## Overlap with the training data (done, free)

`overlap_check.py` → `out/overlap.json` compares all 500 training tasks with Verified's 500:
- the 9 generation runs: pilot50, batch200 and batch150 Mini runs, val100 Mini runs, and `train400-small-pagetext-w8-nebius250k`;
- every generated task, resolved or not.

Results:
- **No shared repository** (so no shared PR or issue number).
- **No near-duplicate issue text:** the maximum Jaccard similarity of character 8-gram shingles is 0.031.
- The 33 pairs flagged at containment ≥ 0.3 come from 7 very short training issues (for example `crossgl__crosstl-207`), whose generic wording is contained in many longer texts. They aren't duplicates.

Run it again if the training data changes.

## How

(The original handoff plan. Superseded where it mentions the paid rerun, the 1 h 30 min rule and the overflow config: see Progress → Selection rule.)

1. **Task file** `configs/tasks/swebench-verified-final200.yaml`: copy the format of `configs/tasks/swebench-verified-easy15.yaml`. Put the selection, seed and pool in `selection:`. Use `random.Random(<seed>).sample(pool, 200)`, with the pool in the dataset's order. Record the seed in this README.
2. **Run configs**, templated on `configs/runs/val100-mini-pagetext-w8-free.yaml` and `-paid150k.yaml` (the training data's generation: `BlockModel`, W = 8, `pack_as: text`, effort high, 16,384-token replies, step limit 250, Daytona with the network blocked and the task env):
   - `final200-mini-pagetext-w8-free.yaml`: `wall_time_limit_seconds: 5400`, `tasks:` the new file.
   - `final200-mini-pagetext-w8-paid150k.yaml`: the same, on the free run's `ContextOverflow` instances (as `configs/tasks/swe-rebench-v2.1-val100-mini-overflow.yaml` was made), with `wall_time_limit_seconds: 5400`.
   - Keep `runtime_timeout_seconds` above the wall limit (for example 5700).
3. **Workers:** size them to free Daytona capacity: 300 GiB of disk, 10 GiB each, so about 30 at most, less whatever other runs hold. List with `vtc.agent.proxy.route_daytona_through_proxy(os.environ)` and `Daytona().v0.list()`.
4. **Commands:** `--dry-run` first, then `uv run vtc run <config> --seed 1 --max-tasks 200`, then the paid rerun, then `vtc grade` on both.
   - Grading isn't needed for selection, but it gives the teacher-setting baseline on the final tasks for free.
   - Caveat: Daytona grades OpenMP-heavy sklearn tests about 50× slower than Modal, and they can time out at 1,800 s (`261210_sft_mini200` README). Note any such timeouts rather than counting them silently.
5. **Write `configs/tasks/swebench-verified-final100.yaml`** with the first 100 finishers. Report counts in this README: sampled; finished free; overflowed; finished paid; over the time limit; selected.

## Money (needs the user's go-ahead before running)

- **Tinker free:** $0.
- **Tinker paid:** only the overflows. val100's 44% overflow rate is the rough guide, priced from the val100 paid run's records.
- **Daytona:** sandbox time, capped by the dry run.

State the scope, hardware and estimate to the user before launching.

## Hand back

The task file, the counts, the teacher-setting resolved rate on the 100, and any infrastructure errors. The training session then writes `configs/runs/final100-mini-images-w8-vllm-<checkpoint>.yaml` on Modal sandboxes.

### The final 50 (user decisions 2026-12-11: 3 seeds of the trained model, so 40 easy + 10 medium)

- **Medium tier:** `final200-mini-pagetext-w8-paid150k-s1`, run by the user from another session (this session can't read the Tinker credentials). It reran the first 30 free-run overflows (`configs/tasks/swebench-verified-final200-w8-overflow30.yaml`, in final200's seeded order) on paid Tinker at 150k, the training data's medium-tier definition.
  - Result: **19 Submitted (medium), 11 ContextOverflow (hard)**, 0 infrastructure errors. Not graded yet.
- **Draw:** `select_final50.py` with `random.Random(20261211)`: 40 easy from `swebench-verified-final100`, then 10 medium from the 19. Resolved status played no part.
  - Medium drawn: django-16315, sympy-15976, django-13344, sphinx-8721, matplotlib-20488, sympy-24661, sphinx-10466, xarray-6938, django-11964, sympy-19495.
  - Repos of the 50: django 24, sympy 11, sklearn 5, xarray 4, sphinx 2, matplotlib 2, pylint 1, pytest 1.
- **Task file:** `configs/tasks/swebench-verified-final50.yaml`, longest predicted first, by the B200 cost model on each teacher record (the free record for easy, the paid one for medium). Predicted total 31,818 s at the calibration's per-call speed (an estimate; the run will be slower under load). Details in `out/final50.json`.
- **Runs:**
  - Trained: `configs/runs/final50-mini-images-w8-vllm-grouped62.yaml`, 3 seeds, B300 (`experiments/261211_final_b300`).
  - Baseline: L0 text, `final50-mini-l0-free.yaml` for 3 seeds, with each seed's overflows rerun by `final50-mini-l0-paid250k-ov<seed>.yaml` (overflow lists from `select_final50.py l0-overflow <seed>`).
  - Both dry-run fine.
- `psf__requests-2317` (unresolvable in our grading environment) is not among the 50.
