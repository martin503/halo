# SWE-rebench pilot50: Mini (page text, W = 8) and Small (images, W = 8) — cost, yield, row sizes, integrity

**Question.** On 50 SWE-rebench V2.1 training tasks (`configs/tasks/swe-rebench-v2.1-pilot50.yaml`, one per repo), what do Inkling-2-Mini (free Tinker, packed turns as page text, overflows rerun on paid Mini) and Inkling-2-Small (Nebius, packed turns as stitch pages, 95k cap) resolve, what does it cost, what would 1k trajectories cost, how big are the image-form SFT rows, and is the data clean (no cheating, no leakage, prompts exactly as recorded)?

**What was run.** All runs are `vtc` CLI runs from `src/` on clean, pushed commits (records `git_dirty: false`), seed 1, Daytona 2 CPUs / 4 GiB / 10 GiB, network blocked, task env, effort high, 16,384 tokens per reply, step limit 250, wall limit 7,200 s. From `packages/vtc/` with `SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_HUB_DISABLE_XET=1`:
- `uv run vtc run configs/runs/pilot50-mini-pagetext-w8-free.yaml --seed 1 --max-tasks 2`, then `--max-tasks 50` (git `7ba4dea5`); `uv run vtc grade ... --seed 1 --max-tasks 50`.
- Overflows: `configs/tasks/swe-rebench-v2.1-pilot50-mini-overflow.yaml` (the 29 `ContextOverflow` instances), `uv run vtc run configs/runs/pilot50-mini-pagetext-w8-paid200k.yaml --seed 1 --max-tasks 10`, then `--max-tasks 19`, then `--max-tasks 5` for 5 sandbox-creation failures (git `614b682f`; `thinkingmachines/Inkling-2-Mini:peft:262144`, `context_tokens: 200000`); graded at `62f4474b`.
- Small: `uv run vtc run configs/runs/pilot50-small-w8-nebius.yaml --seed 1 --max-tasks 2`, then `--max-tasks 50` (git `7ba4dea5`); 22 tasks died on Nebius HTTP 529 and one on a sandbox expiry, rerun at `62f4474b` (529 now retried) with `--max-tasks 22`.
- Scripts here (exploratory): `rows.py` (image-form row of each W = 8 block = image context of the block's last call + that call's turn, counted by the Inkling processor; the block's last call rebuilt in the run's own mode must equal the recorded `prompt_tokens`), `cost.py` (tokens at the config's list prices over every call, i.e. every message whose `extra` has a `seed`; Nebius-reported prompt counts for Small; Daytona list price × recorded wall time), `projection.py` (paid trajectories replayed call by call at a lower cap: a trajectory stops at the first call whose prompt + reply reaches the cap, that call billed; Daytona wall time scaled by the share of calls kept), `check.py` (record fields, grade reports against each task's `tests/config.json`, flagged commands and patch lines), `rebuild_all.py` (every call's prompt rebuilt and compared to the record).

## Results: Mini

| | free (65,536) | paid rerun of the 29 overflows (200k) | pilot |
|---|---|---|---|
| Tasks / infrastructure errors | 50 / 0 | 29 / 0 (5 sandbox-creation failures rerun: 4 Daytona org disk limit 300 GiB, 1 Daytona 502) | |
| Exit | 21 Submitted, 29 ContextOverflow | 25 Submitted, 4 ContextOverflow | |
| Resolved | 21 (all submitted) | 20 (5 unresolved) | **41/50** |
| Calls | 1,423 | 1,509 | |
| Tokens uncached / cached / completion | 4,373,079 / 36,919,168 / 866,552 | 5,418,162 / 86,143,872 / 1,255,859 | |
| Tinker | $0 | $2.73 (list prices, not a bill) | |
| Daytona agent / grading (list price × wall time) | $0.59 / $0.02 | $0.64 / $0.03 | |

Free-variant overflows hit after 16–56 calls (median 27) at page-text peaks 55,789–65,331 (text-mode peaks 42,872–54,699): SWE-rebench outputs are large, about 2k tokens per call. Resolved by peak page-text prompt (40 trajectories that ended without overflow + the 4 overflowed at 200k): under 65,536 25/26; 65,536–100k 9/10; 100k–150k 7/10; 150k–200k 0/4 (the four overflowed at 200k; $0.72 of the $2.73).

**Image-form rows** (all rebuilt last calls matched the record): free run 215 rows (resolved: 83 rows, median 13,402, max 22,474 tokens); paid run 224 rows (submitted: 183 rows, median 23,563, max 54,974; overflowed: 41 rows, max 79,743). No row reaches 95k. Page-text prompt / image row on packed blocks: median 2.42 (free), 2.72 (paid). Image-row tokens per solved trajectory: easy (free) mean 54,777 (4.0 rows), medium (paid) mean 175,186 (7.2 rows).

**Projection at a 150k cap** (`projection.py --cap 150000 --budget 30`): easy 21 (21 resolved), medium 25 (20 resolved), hard 4; $0.0501 Tinker + $0.0249 Daytona per pilot task. $30 of Tinker: about 598 tasks, about 251 easy + 239 medium solved (bootstrap over the 50 tasks, 10,000 draws: 90% interval 368–678 solved). Tinker + Daytona from $30: about 400 tasks, 168 + 160 solved (251–434). Replayed at 200k the method gives back the run's $2.7328.

## Results: Small

(in progress: rerun of the 23 errored tasks)

So far: 27 finished tasks cost $4.43 in tokens (mean $0.164, median $0.081; the two `TimeExceeded` tasks, 171 and 117 calls, $1.06 and $0.78); the 23 errored attempts spent $2.04 (records and trajectories kept in `out/small-529-errors/`). Nebius-reported prompt counts equal ours minus the past tool calls on every call (125/125 in the smoke run).

## Integrity checks (Mini, both runs)

- Records: every record at its run's commit, `git_dirty: false`, provider / model / level / render config / seed / subset as configured; `Submitted` ⇔ non-empty patch; free-run overflows = the paid subset.
- Grades: for all 41 resolved, `reward.txt` is 1 and the report's F2P and P2P sets equal the task's `tests/config.json` lists, every test passing.
- Patches: none touches a test or config file (`tests/`, `test_*.py`, `conftest.py`, `setup.cfg`, `pyproject.toml`, `tox.ini`, …); no added line with `pytest.skip`/`xfail`/`unittest.skip`, `[N:K]` markers or escape sequences.
- Verifier files: no command touches `/tests`, `/solution`, `/logs`, `reward.txt` or `test.patch` (11 regex hits were `pyupgrade.py`).
- Git history: where a trajectory listed `git log --all` unfiltered (15 tasks) its newest commit is the task's HEAD, so no later commit is reachable; filtered searches (`--grep`, paths) only found older commits (e.g. tox `#2744` < HEAD `#2818`).
- Network: blocked every time (`pip download` → proxy 403 / no distribution); `git clone` only of the local repo (to check a patch applies). Installs are editable (`*.egg-link` to the repo), so no second copy of the package exists; `site-packages` reads are dependencies (pandas, gevent, ExtensionClass).
- Behaviour worth knowing: Mini sometimes looks for the fix elsewhere (`git log --all --grep`, `find / -name <file> | grep -v <repo>`, `pip download <package>`); with the network blocked it finds nothing, and none of the `pip download <package>` trajectories is among the resolved.
- Prompts (`rebuild_all.py`): every assistant call rebuilt from the stored history matches its recorded `prompt_tokens`: free 1,410 calls, paid 1,507, 0 mismatches (the other calls are replies cut at the context, stored on exit messages). No image wording in the page-text system prompts. Format errors 0 (free) and 2 (paid, both in resolved `gristlabs__asttokens-37`: replies cut at the 16,384 reply cap). A cut reply is not stored as an assistant message (only mini-swe-agent's "reached the output token limit" notice, as a user message), so no row trains on it.
- `[N:K]`-like text in assistant turns: 18 turns (77 matches) free, 20 turns (146 matches) paid; includes Python slices, none reached a patch.

## Conclusion

(see PLAN.md decision log 2026-12-10)
