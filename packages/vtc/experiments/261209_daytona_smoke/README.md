# 261209 Daytona smoke: SWE-bench Verified instances on Daytona sandboxes

## Question

Does `vtc run` work end to end with `sandbox.backend: daytona` (PLAN.md decision log 2026-12-08/09), and do the agent's commands get the task's real environment there? On Modal they don't: mini-swe-agent's SWE-ReX Modal environment runs `sh -c` with its `env` replacing the environment, so `python` is the system Python without the repo's dependencies (decision log 2026-12-09).

## What was run

`src/` at `7df814fd` with a dirty tree (the uncommitted Daytona back-end: `vtc/agent/daytona_sandbox.py`, `vtc/agent/proxy.py`, `vtc/agent/run.py`). Daytona v0 API (the competition key), `daytona` 2.9.0 with the `v0-sdk` extra. Run from the Claude Code sandbox: `SSL_CERT_FILE` = certifi's `cacert.pem` (Tinker's TLS check), Daytona requests through HTTPS_PROXY (`route_daytona_through_proxy`).

1. **Environment check** (`check_env.py`): one sandbox from `docker.io/swebench/sweb.eval.x86_64.django_1776_django-11119:latest` with the run config's exact environment settings (`build_mini_config(...)['environment']`: cwd `/testbed`, timeout 60, swebench.yaml's env incl. `BASH_ENV=/root/.bashrc`), commands through `DaytonaEnvironment.execute` (`bash -c`, env added to the image's).
2. **Agent smoke** (`configs/daytona-l0-free.yaml`): `offline-l0-free` (Mini, text mode, Tinker free, effort high, network blocked) with `sandbox: {backend: daytona, cpu: 2, memory_mib: 4096, disk_gib: 10, runtime_timeout_seconds: 3600, block_network: true}`, the first 3 instances of `swebench-verified-easy15`, seed 2:

```bash
cd packages/vtc
export SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem
uv run python experiments/261209_daytona_smoke/check_env.py
HF_HUB_OFFLINE=1 uv run python experiments/261209_daytona_smoke/agent.py run configs/daytona-l0-free.yaml --seed 2 --max-tasks 3
uv run python experiments/261209_daytona_smoke/agent.py grade configs/daytona-l0-free.yaml --seed 2 --max-tasks 3
```

## Results

**Environment check (2026-12-09):** sandbox ready 21 s after the create call (first use of that image on this account, snapshot build included). `which python` → `/opt/miniconda3/envs/testbed/bin/python`, Python 3.6.13; `import django, asgiref` works (`/testbed/django/__init__.py`, 3.0.dev); `CONDA_DEFAULT_ENV=testbed`; `/root/.bashrc` ends with `source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed`; cwd `/testbed`, clean tree. On Modal the same image gave `/usr/bin/python` 3.10.12 without the dependencies.

**Agent smoke (2026-12-09):** `daytona-l0-free-s2`, 3 instances: all `Submitted` (`django__django-11119` 25 calls / 128 s, `django__django-11603` 29 / 201 s, `django__django-11848` 25 / 243 s), 0 infrastructure errors, `sandboxes_terminated` 0 on each (the environment deletes its own; the label sweep found nothing). Graded on Modal (`vtc grade`, swebench 5.0.2): **2/3 resolved** (11848 unresolved; Mini L0 on Modal misses it too). Tokens: prompt 1,320,530 (cached 1,239,680), completion 27,930; Daytona estimated $0.03 from wall time at list prices (assumes a v0 CPU bills as one vCPU; not from a bill). Trajectories: tests ran in every instance; the only `No module named` errors name test modules the agent mistyped (raised by the testbed's Python 3.6), not missing packages.

## Conclusion

Daytona works as a `vtc run` back-end with the network blocked, and gives the agent the task's real environment, which Modal does not. Next: the SWE-rebench task adapter (Harbor instruction, image, `workdir`, grading with `tests/test.sh`), then the ~10-task smoke.
