# SWE-rebench V2.1 on Daytona: do tasks run and grade at our sandbox shape, network blocked?

**Question (PLAN.md Phase 4 smoke).** Do SWE-rebench V2.1 tasks start on Daytona from their digest-pinned images, give the agent the tests' Python environment, and grade correctly (gold patch passes, no patch fails) at our small sandbox shape (2 CPUs, 4 GiB, 10 GiB; `task.toml` asks 6 CPUs, 24 GiB, 32 GiB) with the network blocked?

**What was run** (2026-12-09, `src/` at `710c6d09` plus uncommitted grading changes; this script imports only `vtc.agent.proxy`). `uv run python experiments/261209_swe_rebench_smoke/smoke.py <task dirs>` on 10 tasks: the two samples (`0b01001001__spectree-64`, V1; `3yourmind__django-migration-linter-186`, V2) and 8 drawn from the training pool with `random.Random(20261209)` (4 V1, 4 V2). Task directories downloaded from `https://huggingface.co/datasets/ibragim-bad/SWE-rebench-V2.1-harbor/resolve/main/tasks/<id>/<file>` into `261208_swe_rebench_tasks/raw/tasks/`. Per task, sync Daytona v0 SDK, sandboxes `network_block_all=True`, 2 CPUs / 4 GiB / 10 GiB, ephemeral, TTL 60 min:
1. One sandbox: `which python`, version and an import of the package guessed from the repo name, under `bash -c` and `bash -lc` in the task's `workdir`; `bash -c "echo probe"` with `BASH_ENV=/root/.bashrc` (mini-swe-agent's swebench.yaml sets it); `curl https://pypi.org`.
2. Two fresh sandboxes, grading the Harbor way: optional `solution/gold.patch` applied with `git apply` in the workdir; `tests/*` uploaded to `/tests/`; `bash /tests/test.sh`; `cat /logs/verifier/reward.txt`.

Daytona cost: 30 short sandboxes, well under $0.10 (estimate from wall time).

## Results

| Task | Create (s) | Python (`bash -c`) | Same under `bash -lc` | `BASH_ENV` probe | Network | Gold | No patch | Grade (s) |
|---|---|---|---|---|---|---|---|---|
| 0b01001001__spectree-64 | 2.8 | /opt/conda/envs/testbed/bin/python | yes | `probe` only | blocked | 1 | 0 | 10.2 / 4.6 |
| 3yourmind__django-migration-linter-186 | 1.1 | /usr/local/bin/python | yes | `probe` only | blocked | 1 | 0 | 3.6 / 3.8 |
| googleapis__python-pubsub-488 | 22.4 | /opt/conda/envs/testbed/bin/python | yes | `probe` only | blocked | 1 | 0 | 3.5 / 3.2 |
| openmdao__dymos-1127 | 46.6 | /usr/local/bin/python | yes | `probe` only | blocked | 1 | 0 | 8.6 / 7.0 |
| pandas-dev__pandas-57169 | 37.5 | /usr/local/bin/python | yes | `probe` only | blocked | 1 | 0 | 5.8 / 6.7 |
| pythainlp__pythainlp-399 | 23.9 | /usr/local/bin/python | yes | `probe` only | blocked | 1 | 0 | 10.2 / 10.2 |
| serge-sans-paille__beniget-80 | 43.1 | /opt/conda/envs/testbed/bin/python | yes | `probe` only | blocked | 1 | 0 | 9.4 / 4.2 |
| textualize__textual-5135 | 49.3 | /opt/conda/envs/testbed/bin/python | yes | `probe` only | blocked | 1 | 0 | 5.0 / 5.8 |
| textualize__textual-5237 | 68.4 | /opt/conda/envs/testbed/bin/python | yes | `probe` only | blocked | 1 | 0 | 7.5 / 7.6 |
| yukinarit__pyserde-618 | 23.0 | /usr/local/bin/python | yes | `probe` only | blocked | 1 | 0 | 11.9 / 11.9 |

Create times are the first sandbox per image (Daytona builds a snapshot); the first two tasks had been created in an earlier pass. The package import probe failed only for `python-pubsub` and `pyserde`, whose import names differ from the repo names (`google.cloud.pubsub`, `serde`); not a task problem. `test.sh` printed the grader's summary on every run (e.g. `F2P 1/1 P2P 7/7`, `RESOLVED`).

## Conclusion

- SWE-rebench V2.1 tasks run and grade on Daytona at 2 CPUs / 4 GiB / 10 GiB with the network blocked: gold 10/10 resolved, no patch 10/10 unresolved.
- The agent needs no shell change: `bash -c` already gives the tests' Python (conda `testbed` or `/usr/local/bin/python`), and `BASH_ENV=/root/.bashrc` is harmless where the file is missing.
- The verifier needs no network, despite the Harbor README's "network access during tests".
- Implemented in `src/`: `vtc.tasks.swe_rebench` (task fetch at a pinned Hub revision, pool filter, split), `vtc run` support (task workdir as cwd and in the prompt), and `vtc grade`'s SWE-rebench grader (the task's own `test.sh`), checked by a network test with the gold patch.
