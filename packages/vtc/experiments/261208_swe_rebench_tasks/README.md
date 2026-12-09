# 261208 SWE-rebench v2.1-rl task list for training data

## Question

Which SWE-rebench v2.1-rl tasks can we use for training-data generation: Python, permissive licence, none of SWE-bench Verified's 12 repos, with repos held out for validation? PLAN.md Phase 4, decision log 2026-12-08 (training data).

## What was run

No `src/` code. Free (no paid API).

1. **Harbor CLI does not work from the Claude Code sandbox as shipped.** `uvx --python 3.12 harbor==0.28.0` (PyPI `harbor`, author Alex Shaw, Laude's Harbor; plain `uvx harbor` resolves on Python 3.10 and fails, Harbor needs >=3.12). `harbor datasets download ibragim-badertdinov/swe-rebench-v2.1-rl` failed with a DNS error: Harbor's API client (`harbor/api/client.py`, `_ClientScope`) builds a bare `httpx.HTTPTransport()`, which ignores proxy variables. `harbor_proxy.py` (in this folder) runs the CLI with `httpx.HTTPTransport` subclassed to default `proxy=HTTPS_PROXY`; with it the request reaches the server, but **the dataset manifest endpoint returns HTTP 500** for every revision (`GET https://api.harborframework.com/functions/v1/api/v1/packages/ibragim-badertdinov/swe-rebench-v2.1-rl/versions/{latest,4,1}/manifest`, header `Harbor-API-Version: 2026-09-10.preview`); `versions/latest` works: revision 4, version 2.0.0, 21,272 tasks, public, published 2026-11-13. A server-side fault, not the sandbox.
2. **Used the Hugging Face mirrors instead** (both CC-BY-4.0, by the dataset author): `ibragim-bad/SWE-rebench-V2.1-harbor` (`manifest.parquet`: one row per task with `task_dir, instance_id, repo, language, license, created_at, image_name, tags, quality_flags, source, digest`, plus every task directory) and `ibragim-bad/SWE-rebench-V2.1` (6 Parquet files, 22 columns incl. `problem_statement`, `patch`, `test_patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, `workdir`, `install_config`, `license`). Its README says each row renders byte-identically into the Harbor task (same content digests). Downloaded with `curl` from `https://huggingface.co/datasets/<repo>/resolve/main/<file>` into `raw/` (gitignored).

## Results

**Task format** (sample `0b01001001__spectree-64`, and the dataset READMEs):
- `task.toml`: `[metadata] repo, language, log_parser, tags` (`swe-rebench-v1` marks V1 tasks); `[environment] docker_image` (Docker Hub `swerebenchv2/...` pinned by digest), `workdir` (e.g. `/spectree`, not `/testbed`), `cpus = 6`, `memory_mb = 24576`, `storage_mb = 32768`; `[agent] timeout_sec = 3000`; `[verifier] timeout_sec = 2400`.
- `instruction.md` = `problem_statement`. `tests/test.sh` restores the test files, applies `tests/test.patch`, runs the test command under `timeout 1800`, and grades with `tests/grade.py` (standard library only) against `tests/config.json` (FAIL_TO_PASS, PASS_TO_PASS); writes `/logs/verifier/reward.txt`. "Nothing is downloaded at verification time", so grading can run with the network blocked.
- Every task was verified by the authors with the reference patch (must pass) and without (must fail); images audited for leaked fixes.

**Counts** (`manifest.parquet`):
- Python: 11,925 tasks (V1 7,935, V2 3,990).
- Licences (SPDX, Python): MIT 4,656; Apache-2.0 2,705; BSD-3-Clause 2,268; **custom-check-github 922**; BSD 634; BSD-2-Clause 341; MIT-0 110; ZPL-2.1 77; MIT-CMU 76; ISC 37; Apache-2.0 OR MIT 27; CC0-1.0 17; Unlicense 12; Apache-2.0 OR BSD-3-Clause 9; AFL-3.0 6; BSD-2-Clause-Patent 4; PostgreSQL 2; NCSA, BSD-3-Clause-Clear, Apache-2.0 AND MIT, PSF-2.0, public-domain 1 each. No GPL/LGPL/MPL label. `custom-check-github` is all V2, 128 repos (aiohttp 82, hypothesis 55, OpenMDAO 40, pystac 36, pynwb 34, vyper 31, pyomo 29, ...); some are permissive (aiohttp, networkx, celery), some not obviously (hypothesis is MPL-2.0, dulwich dual Apache/GPL).
- SWE-bench Verified repos in the Python set: 638 tasks, all V1 (sympy 390, xarray 105, sphinx 65, astropy 57, seaborn 21). No repo shares a Verified repo's name under another owner.
- `quality_flags`: `weak_f2p` on 20 Python tasks, nothing else.
- **Pool after dropping custom-check-github, Verified repos and flagged tasks: 10,346 tasks (V1 7,289, V2 3,057), 2,358 repos.** Long tail: 1,085 repos with 1 task, 837 with 2–5 (2,404 tasks), 363 with 6–20 (3,670), 60 with 21–50 (1,895), 10 with 51–100 (740), 3 over 100 (552: sqlglot 276, moto 175, pandas 101). Created 2014–2025, V2 skewed recent (2025: 93 V1, 413 V2).

**Cost per Small trajectory at Nebius list prices** ($0.30 input, $0.06 cached, $1.00 output per 1M), from the token records of the whole-turn Small runs in `261207_graphic_markers` (Tinker cache hits assumed to carry over): easy15 $0.046–0.055 per instance, rest20 $0.133–0.150; without any cache hits $0.093–0.116 and $0.291–0.344. Resolved trajectories there sum 209k (easy15) to 596k–621k (rest20) prompt tokens over their calls (median), peak 11.6k–20.3k.

## Conclusion

The task list comes from the HF mirror, not the Harbor CLI. Splits and the licence choice for `custom-check-github` pending (PLAN.md decision log).
