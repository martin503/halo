# 261211_hf_jobs: SFT training on H200s through Hugging Face Jobs

**Status (2026-12-12 00:00 CET): done, ready for the warmdown.**
- **Parity:** the H200 parity run on HF Jobs reproduces the grouped run's first 4 steps at every logged digit (loss, grad norm, LR, token counts, memory). Its step-0 held-out eval is bit-identical to `main_full`'s, per token. Throughput is 2% lower.
- **Spend:** $1.79 of H200 for parity, about $0.003 for two CPU smoke jobs, and about $0.02 for the image Space.
- **Image:** HF's H200 nodes can't pull the Halo image from ECR Public, so jobs use a private Docker Space copy (see Image).
- **Next:** the warmdown runbook is below. The handoff (below "Handoff") is kept as the training session wrote it.

**Question:** can our Halo SFT training run on HF Jobs (`--flavor h200`) with the same results as on Modal (same Halo code, data bytes and config), with checkpoints landing on the `vtc-halo` Modal volume where export and the B200/B300 evals read them?

## Design (user decisions 2026-12-11)

- **The `vtc-halo` Modal volume is the hub** for code, data and checkpoints. The HF job runs the Modal CLI itself (`uv tool run --from modal==1.7.0 modal volume get|put`), with `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET` passed as job secrets.
  - Why not an HF bucket: bucket uploads go through `hf_xet`, which hangs in the Claude Code sandbox (with or without `HF_HUB_DISABLE_XET=1`; buckets are Xet-only), so nothing goes laptop → bucket from here. The private bucket `m6rtine/vtc-halo` was created for that test and is empty and unused.
  - Cost of the hub: Modal egress is $0.04/GiB beyond the plan's free 1 TiB/month (modal.com/pricing, read 2026-12-11). A parity run pulls about 0.64 GB, a warmdown about 4 GB (checkpoint 62 is 2.46 GB). Puts into Modal are ingress.
- **Nothing on the volume is overwritten (user):** no `modal volume put --force` anywhere. Code goes to content-addressed `stage/261211_hf_jobs/{workspace,exp}-<sha16>.tar.gz`, and data uploads only to missing paths. The launcher and the job both refuse to start when the run's output directory already exists on the volume, so a rerun needs a new `output_dir`.
- **Same paths as Modal:** the job fetches each input to the same path under a local `/mnt/vtc`, so configs keep their Modal paths (`dataset: /mnt/vtc/data/…`, `output_dir: /mnt/vtc/runs/…`, `resume_from_checkpoint: /mnt/vtc/runs/…`), and the output directory is put back to the same volume path.
- **Same Halo as Modal:** the checkout's top-level `MOUNTED` entries (the Modal apps' list; `packages/` and `.git` excluded) go into a deterministic `workspace.tar.gz`:
  - sorted entries, uid 0, gzip mtime 0;
  - file mtimes kept, so the image's stale `.pyc` files can't shadow changed sources;
  - `__pycache__` and `*.pyc` excluded.

  The job checks its sha256 and extracts it over the image's `/workspace`, as Modal's `add_local_dir` mounts did: checkout files replace the image's, and image files the checkout lacks stay. Then the Modal apps' `VERIFY` must pass (`halo.__file__ == /workspace/halo/__init__.py`, the `inkling2_loop` fused-head spec, `resolve_unweighted_ranges`).
- **Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, served to HF Jobs from the private Docker Space `m6rtine/halo-hopper` (see Image, below).

## Files (experiment code, untracked)

| File | What it does |
|---|---|
| `hf_app.py` | Local launcher. `RUNS` holds each run's flavor, timeout, image, inputs and dataset build, and its config. An input is a volume path with a sha256, or `dir: True` with an optional per-file sha256 list; it can also name a `local` file to upload if it's missing on the volume. Dry run by default; `--submit` stages the run and submits it detached; `--fetch` saves `hf jobs inspect`/`logs` and the job's record. |
| `job.py` | Runs in the job: overlay + VERIFY, version and W&B probes, fetch the inputs (sha-checked), build the `save_to_disk` dataset, `hf download` the model, and train with `launch.py` under a 15-min stall watchdog and a wall limit (timeout − 15 min) while sampling `nvidia-smi`. Then it always puts the output directory back to the volume: checkpoints, `hf_job.log`, `hf_job_record.json`. Standard library only. |
| `launch.py` | Byte-identical copy of `261211_sft_cont/launch.py` (= `261210_sft_mini200/launch.py`): `VTC_SEQUENTIAL_SAMPLER=1` and the `VTC_DUMP_LOGPROBS` eval dump. |
| `prepare_parity.py` | `out/parity4.jsonl` = the first 64 lines of mini200's `train_grouped.jsonl` (whole-file sha256 `c847b708…0ffd` checked), plus `configs/parity4.yaml`. |
| `compare.py` | Parity report: an HF job log against the Modal logs (`out/parity_report.json`). |

The job's command is `hf jobs run … <image> bash -c '…'`, with this script:

```bash
set -euo pipefail && mkdir -p /stage /exp \
 && uv tool run --from modal==1.7.0 modal volume get vtc-halo stage/261211_hf_jobs/exp-<sha16>.tar.gz /stage/exp.tar.gz \
 && uv tool run --from modal==1.7.0 modal volume get vtc-halo stage/261211_hf_jobs/workspace-<sha16>.tar.gz /stage/workspace.tar.gz \
 && echo "<exp sha256>  /stage/exp.tar.gz" | sha256sum -c - && tar -xzf /stage/exp.tar.gz -C /exp \
 && exec python /exp/job.py /exp/runs/<run>.json
```

**Job environment,** as on Modal:
- always: `PYTHONPATH=/workspace:/exp`, `HF_HOME=/mnt/vtc/hf` (local disk), `HF_DATASETS_CACHE=/tmp/hf_datasets`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `WANDB_DIR=/tmp/wandb`, `WANDB_PROJECT=sft-tuning`;
- training adds `HF_HUB_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=0` and the run's env (`VTC_SEQUENTIAL_SAMPLER=1`, `VTC_DUMP_MAX_TOKENS=11000`, `VTC_DUMP_LOGPROBS=<output_dir>/eval_logprobs.jsonl`).

**Secrets:** `HF_TOKEN`, `WANDB_API_KEY`, `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, passed by name from the local environment.

## Commands

From `packages/vtc/`. In the Claude Code sandbox, first:

```bash
export HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem
```

Without `SSL_CERT_FILE`, `hf jobs` fails with `OSStatus -26276`. Use the venv's `hf` (2.6.0, which has `--dry-run`), not `~/.local/bin/hf` (1.24.0).

```bash
uv run python experiments/261211_hf_jobs/prepare_parity.py                 # parity data + config (free, local)
uv run python experiments/261211_hf_jobs/hf_app.py parity4                 # dry run: checks, `hf jobs run --dry-run`, cap
uv run python experiments/261211_hf_jobs/hf_app.py parity4 --submit        # stage (new paths only) + submit, detached
.venv/bin/hf jobs logs -f <job_id>                                          # stream; `hf jobs inspect <job_id>` for status
uv run python experiments/261211_hf_jobs/hf_app.py parity4 --fetch         # out/hf/parity4{.log,_inspect.txt,_record.json}
uv run python experiments/261211_hf_jobs/compare.py out/hf/parity4.log     # parity report
```

**Transfers.** Volume → job and job → volume are automatic (inputs, output directory). By hand:
- **Local file → volume** (new path only): `.venv/bin/modal volume put vtc-halo <local file> <new remote path>`, never with `--force`. `hf_app.py` does this itself for `RUNS` inputs that name a `local` file.
- **Volume → local:** `.venv/bin/modal volume get vtc-halo <remote file> <local file>`. For a directory, give an existing local parent directory (`… get vtc-halo runs/x/checkpoint-4 ./dir/` creates `dir/checkpoint-4/`).

## Image

- **Two failed pulls.** The two H200 parity attempts failed at the image pull, after 76 s and 90 s of scheduling, and never ran (no running time, so no charge). The error: `Back-off pulling image "public.ecr.aws/whitecircle/halo:hopper-1.3.0": … GET …/manifests/sha256:aaeab65b…: 429 Too Many Requests toomanyrequests: Data limit exceeded`.
- **The quota.** ECR Public allows unauthenticated users 500 GB/month, not adjustable (AWS's ECR Public service quotas page). The image is 14.57 GB compressed (118 layers), so about 34 pulls use up a month.
- **My reading (not verified):** HF's H200 nodes pull from egress IPs that other Halo users have already used up this month. The CPU node pulled fine.
- **Other sources:** Docker Hub and GHCR have no copy. HF Jobs accepts no registry credentials; its images come from public registries or HF Spaces.
- **The workaround** (user decision): a private Docker Space `m6rtine/halo-hopper`, used as `hf.co/spaces/m6rtine/halo-hopper`, whose whole Dockerfile is:

  ```dockerfile
  FROM public.ecr.aws/whitecircle/halo:hopper-1.3.0
  CMD ["python", "-m", "http.server", "7860", "--directory", "/tmp"]
  ```

  - The image's own entrypoint (`/opt/nvidia/nvidia_entrypoint.sh`) stays. Its CMD only printed a message, and jobs pass their own command anyway.
  - Docker Spaces on free `cpu-basic` need HF PRO (`402 Payment Required`), so the Space runs on `cpu-upgrade` ($0.03/h) with a 1 h sleep time, and is paused after the build (user OK).
- **Build and use.** The Space built in 31 s and was RUNNING after 181 s.
  - `smoke_space` (job `6b1c78cdcc12545d656329db`, CPU) on `hf.co/spaces/m6rtine/halo-hopper`: COMPLETED after 304 s of scheduling (the image pull) and 117 s running. The job runs as root (`uid 0`, `HOME /root`). VERIFY passes, with the same versions as the ECR image.
  - The directory input `runs/261210_sft_mini200/grouped/checkpoint-62` arrived with all 11 files matching `out/grouped62.sha256`, in 33.5 s together with the two JSONLs.
  - parity4's third attempt (job `6b1c7a7ccc12545d65633287`) got its H200 after 6 s of scheduling.
- **Paused 2026-12-11 23:58 CET** after parity4, about 34 min after creation (about $0.02). **Open: whether a job can pull the image while the Space is paused.**
  - A failed pull costs nothing (jobs that fail at the pull never run).
  - If the warmdown's pull fails, restart the Space (`HfApi().restart_space('m6rtine/halo-hopper')`, $0.03/h) and pause it again after the job starts.

## Smoke job (CPU, `cpu-upgrade`, ECR image, job `6b1c75b383f78225c49ec314`, 2026-12-11)

Passed in 100 s of running time (8 s scheduling). Code `workspace-c1f6ec230ea5241e`: checkout `35817604`, Halo tree clean and identical to `deeb5899`, the grouped run's.
- **VERIFY:** `mounted halo: /workspace/halo/__init__.py`.
- **Image versions:** transformers 5.24.1, torch 2.11.0+cu130, datasets 5.0.1.
- **Its trainer saves and evaluates at the last step.** `DefaultFlowCallback.on_step_end` has both "Save the model at the end" and "Evaluate at the end", so a run whose `save_steps`/`eval_steps` don't divide `max_steps` still ends with a checkpoint and a held-out eval.
- **W&B:** the key's default entity is `m6rcin53-marcin-mazur`, the Modal runs' entity.
- **Inputs:** `parity4.jsonl` (338,493,383 bytes, sha256 `b822a5bc…d924`) and `heldout.jsonl` (274,749,036 bytes, `69ba53cf…4d60`) fetched and checked in 16.8 s.
- **Dataset:** built in 11.7 s (`{'train': 64, 'test': 60}`).
- **Output:** the record was put to `vtc-halo:/runs/261211_hf_jobs/smoke/`.
- **Cost:** 100 s at $0.03/h, about $0.001.

## Parity run (`parity4`, 1× H200)

**Config:** `configs/parity4.yaml` is `261210_sft_mini200/configs/main_grouped.yaml` except four keys: `dataset`, `output_dir` (`/mnt/vtc/runs/261211_hf_jobs/parity4`), `run_name` (`261211_hf_jobs-parity4`) and `eval_on_start: true`.

**Data:** the grouped run's first 4 windows, 64 rows. The index's token sums per window equal the grouped run's logged `num_input_tokens_seen` exactly. With `constant_with_warmup`, the LR of steps 1–4 doesn't depend on the total step count, so 1 epoch over 64 rows trains exactly the grouped run's steps 1–4. The image's trainer also evaluates at the last step, so there is a held-out eval at step 4 (no Modal reference for it).

**References** (Modal, 1× H200, the same Halo tree):
- **Grouped run** (`261210_sft_mini200/out/modal/main_grouped.log`):

  | step | loss | grad norm | LR | trained tokens (cum.) | input tokens (cum.) | step tokens/s |
  |---|---|---|---|---|---|---|
  | 1 | 0.4116 | 0.2094 | 0 | 68,410 | 361,354 | |
  | 2 | 0.3781 | 0.1459 | 3e-5 | 135,165 | 660,577 | |
  | 3 | 0.5465 | 0.1981 | 6e-5 | 208,197 | 1,070,920 | 2,104 |
  | 4 | 0.5226 | 0.2430 | 9e-5 | 258,768 | 1,531,332 | 2,074 |

  The handoff's "step-1 grad norm 0.23" is the median over steps 1–10.
- **Step-0 held-out eval of `main_full`** (`main_full_stream.log`): the base model on the same 60 rows, with the same dump settings.
  - Loss 0.501, entropy 0.2311, accuracy 0.8139, runtime 211 s.
  - Per-row dumps (tokens / mean NLL): 688 / 0.18141, 1,876 / 0.23800, 2,078 / 0.33012, 170 / 0.17401, 680 / 0.11215.

**Attempts:** jobs `6b1c7667cc12545d65631f51` and `6b1c770c83f78225c49ec90f` both failed at the image pull (see Image) and never ran.

**The run:** job `6b1c7a7ccc12545d65633287`, on the Space image, 2026-12-11 23:34–23:56 CET.
- Code `workspace-c1f6ec230ea5241e` (checkout `35817604`; Halo identical to the grouped run's `deeb5899`).
- COMPLETED, exit 0, no OOM. 6 s of scheduling, then 1,287 s running, so **$1.79 at $5.00/h**.
- W&B: `m6rcin53-marcin-mazur/sft-tuning`, run `fb8ea4f6` (`261211_hf_jobs-parity4`).
- Output on the volume: `runs/261211_hf_jobs/parity4/`, holding `checkpoint-4` (full state: adapter, optimizer, scheduler, trainer state, rng), `eval_logprobs.jsonl`, `hf_job.log` and `hf_job_record.json`.
- Local records: `out/hf/parity4{.json,.log,_record.json,_inspect.txt}`, `out/parity_report.json`, and `out/dumps/` (both runs' per-token dumps).

**Result: identical to the Modal runs at every logged digit, and bit-identical where full precision is available** (`compare.py`).

| step | loss (Modal / HF) | grad norm | LR | input tokens (cum.) | trained tokens (cum.) | step tokens/s | training peak allocated GB |
|---|---|---|---|---|---|---|---|
| 1 | 0.4116 / 0.4116 | 0.2094 / 0.2094 | 0 / 0 | 361,354 / 361,354 | 68,410 / 68,410 | | |
| 2 | 0.3781 / 0.3781 | 0.1459 / 0.1459 | 3e-5 / 3e-5 | 660,577 / 660,577 | 135,165 / 135,165 | | |
| 3 | 0.5465 / 0.5465 | 0.1981 / 0.1981 | 6e-5 / 6e-5 | 1,070,920 / 1,070,920 | 208,197 / 208,197 | 2,104 / 2,061 | 98.56 / 98.56 |
| 4 | 0.5226 / 0.5226 | 0.2430 / 0.2430 | 9e-5 / 9e-5 | 1,531,332 / 1,531,332 | 258,768 / 258,768 | 2,074 / 2,042 | 103.1 / 103.1 |

- **Step-0 held-out eval** against `main_full`'s: loss 0.501 / 0.501, entropy 0.2311 / 0.2311, accuracy 0.8139 / 0.8139, runtime 211.3 / 211.0 s.
- **Per-token dumps at step 0** (the 5 held-out rows up to 11k tokens): input ids and supervised positions are equal, and **every per-token log-prob is bit-identical** (max |diff| 0). Row losses, Modal / HF, e.g. 0.18141163885593414 / 0.18141163885593414 on the 6,642-token row.
- **Step-4 held-out eval** (the image's evaluate-at-the-end): loss 0.494, runtime 189.6 s. No Modal reference.
- **Throughput:** 2% below Modal on steps 3–4 (2,061 and 2,042 vs 2,104 and 2,074 tokens/s). Data wait per step is 12.7 s vs Modal's 9.6–10.1 s. Memory is the same: training peak 103.1 GB allocated, `nvidia-smi` peak 108,530 MiB of 143,771.
- **Where the 1,287 s went:** `job.py` phases before training took 55 s:
  - bootstrap checks 21 s;
  - inputs 10.0 s (613 MB from the volume);
  - dataset 5.7 s;
  - **model download 17.7 s** (20.2 GB from the Hub inside HF);
  - the `train` phase 1,209 s: `train_runtime` 1,133 s, which includes the two evals (211 + 190 s) and the 4 steps; the rest is model load and save;
  - outside `job.py`, 23 s (1,287 s running − 1,264 s of `job.py` wall time): the bootstrap (Modal CLI install, two tarball gets) plus putting the 2.5 GB output back to the volume.

**Conclusion:** HF Jobs with this launcher reproduces the Modal training path exactly: same Halo code, data bytes, config, numerics and memory, at about 2% lower throughput. Price: $5.00/h all-in. For comparison, the Modal apps' cost cap counts $4.99/h of GPU plus up to $2.67/h of host at the non-preemptible rate (8 cores, 64 GiB).

## Gotchas

- **Submitting from this sandbox (2026-12-12, warmdown arms):** `--submit` needs `HF_HUB_OFFLINE=0` (the session sets `1`; `hf jobs run` then fails with "offline mode is enabled" *after* the uploads) and `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` = the venv's certifi `cacert.pem` (otherwise `httpx2.ConnectError: OSStatus -26276`, a macOS keychain TLS failure). Inputs uploaded by a failed submit stay on the volume and are skipped on the next one. `watch_jobs.py` follows running jobs (status, steps, evals, tracebacks).

- **ECR Public's anonymous quota** (500 GB/month) blocks HF's H200 nodes, so jobs use the Space image. The CPU node pulled ECR fine.
- **Docker Spaces need PRO on free hardware;** on `cpu-upgrade` they bill $0.03/h until paused.
- **The sandbox can't upload to HF buckets** (hf_xet hangs). `hf jobs …` needs `SSL_CERT_FILE`. Use the venv's `hf` 2.6.0 for `--dry-run`.
- **`modal volume get <dir> <missing path>`** writes one file. Get into an existing parent directory instead (`job.py` does).
- **`hf jobs logs -f`** ends when the stream ends, not when the job does; check `hf jobs inspect`. Running time starts after the image pull: smoke_space spent 304 s pulling while "scheduling".
- **Resuming a checkpoint:** HF takes `save_steps`/`eval_steps` from the restored trainer state. This image's transformers 5.24.1 also saves and evaluates at the last step.
- **Reruns** need a new `output_dir`: the volume is never overwritten.

## Runbook: the warmdown of grouped 62 (for the training session)

1. **Data:** build the training JSONL (20 windows × 16 rows, grouped order) locally and record its sha256. No need to put it on the volume by hand: an input with `local` is uploaded by `--submit` if its volume path is missing. A path that already exists is never replaced; the job's sha256 check then fails if the content differs.
2. **Config** `configs/warmdown.yaml`: `main_grouped.yaml` plus
   - `resume_from_checkpoint: /mnt/vtc/runs/261210_sft_mini200/grouped/checkpoint-62` (fetched as a directory input, each file checked against `out/grouped62.sha256`);
   - `ignore_data_skip: true`, `max_steps: 82`, no `num_train_epochs`;
   - `lr_scheduler_type: warmup_stable_decay`, `warmup_steps: 10`, `lr_scheduler_kwargs: {num_stable_steps: 52, num_decay_steps: 20, decay_type: cosine}`;
   - `dataset: /mnt/vtc/data/261211_warmdown/split_warmdown`;
   - a new `output_dir` such as `/mnt/vtc/runs/261211_warmdown/<arm>`, and a new `run_name`.

   Saving: HF takes `save_steps`/`eval_steps` from the restored trainer state (31), so nothing saves between 63 and 82. This image's trainer still saves and evaluates at step 82 (smoke: "saves at the end: True | evaluates at the end: True").
3. **`RUNS` entry** in `hf_app.py`:

   ```python
   WARMDOWN = {'path': 'data/261211_warmdown/train_<arm>.jsonl', 'local': '../261211_warmdown_data/out/train_<arm>.jsonl',
               'sha256': '<sha256 of that file>'}
   'warmdown_<arm>': {'flavor': 'h200', 'timeout_min': 100, 'config': 'warmdown_<arm>.yaml',
                      'inputs': [WARMDOWN, HELDOUT, GROUPED62], 'env': GROUPED_ENV,
                      'dataset': {'train': '/mnt/vtc/data/261211_warmdown/train_<arm>.jsonl',
                                  'test': '/mnt/vtc/' + HELDOUT['path'],
                                  'target': '/mnt/vtc/data/261211_warmdown/split_warmdown'}},
   ```

4. **Run it:** dry run, then the user's go-ahead, then `--submit`. Check that the first logged step is 63 with LR 3e-4, and that `num_input_tokens_seen` continues from 19,176,205.

   **Timeout and cost.**
   - Training: 6–8M tokens at parity4's 2,040–2,060 tokens/s is 49–65 min.
   - Overheads measured in parity4: about 1 min of bootstrap and inputs (add about 30 s for the 2.46 GB checkpoint, per `smoke_space`), about 1 min of model load, 3.2 min for the step-82 eval, and about 1 min for the save and put.
   - So 55–72 min in all, about $4.6–6.0 at $5.00/h.
   - A 100-min timeout caps it at $8.33. The training wall limit is then 85 min, leaving 15 min to put the outputs back.
5. **Afterwards:** `runs/261211_warmdown/<arm>/checkpoint-82` is on the volume, ready for `export_vllm.py` (a Modal CPU job) and the B200/B300 evals.

## Handoff (2026-12-11, as written by the training session)

Written 2026-12-11 by the training session for an agent that moves our Halo SFT training from Modal to Hugging Face Jobs. Read `packages/vtc/CLAUDE.md`, `PLAN.md`, Halo's `human-docs/huggingface-jobs.md`, and the "Locked training recipe" section of `experiments/261210_sft_mini200/README.md` first.

## Why (user decision 2026-12-11)

Modal is the only place we can get B200/B300, which our vLLM eval needs (expert LoRA serving works only on SM100/SM103). Modal money is now reserved for **evals only**. All training (1× H200 so far) moves to HF Jobs (`--flavor h200`).

## Goal

1. A way to run our training jobs on HF Jobs that gives the **same results as our Modal jobs**: same Halo code, same data bytes, same config. Prove it with a short parity run.
2. Then run **the warmdown of grouped 62** (below) there. The training session prepares its data and config.
3. Put the resulting checkpoints where the Modal eval path can read them (the `vtc-halo` Modal volume), because export and eval stay on Modal.

## How training runs on Modal today (what to reproduce)

Reference implementations (experiment code, untracked; read them): `experiments/261211_sft_cont/modal_app.py` (the latest: resume from a checkpoint), `experiments/261211_sft_full/modal_app.py`, `launch.py`, `assemble.py`, `make_configs.py`.

### Image and Halo code

- **Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, **with this checkout mounted over `/workspace`.** The Modal app adds every top-level entry in `MOUNTED` (`halo`, `scripts`, `examples`, `jinja-templates`, `pyproject.toml` …; `packages/` and `.git` excluded).
- **This matters, because the image's Halo 1.3.0 is not enough.** Before training, `VERIFY` in `modal_app.py` asserts that Python imports the mounted Halo, which includes the fused linear cross-entropy head for Inkling 2 (`7b08742d`) and per-message weights (`f5831cec`).
  - Our rows depend on per-message `weight: 0` for carried turns.
  - The fused head is what fits 52–60k-token rows on one H200.
- **HF Jobs run the image's `/workspace` copy** (`human-docs/huggingface-jobs.md`: "changes you made to Halo do not reach it"). So the job must bring the checkout's Halo, for example:
  - upload a tarball of the `MOUNTED` entries to a bucket and extract it over `/workspace` before launching; or
  - mount it read-only and point `PYTHONPATH` at it, the same as Modal's `PYTHONPATH=/workspace:/exp`.
- **Keep the same check:** print `halo.__file__` and the `VERIFY` assertions in the job log, and fail if they don't hold.

### Launch

- `python /exp/launch.py <config.yaml>` runs `scripts/training/sft.py` with `runpy` after two optional patches, both env-gated:
  - `VTC_SEQUENTIAL_SAMPLER=1` reads the training rows in file order, so step k trains window k-1. **Required for every grouped run.**
  - `VTC_DUMP_LOGPROBS` / `VTC_DUMP_MAX_TOKENS` dump per-token held-out log-probs for parity checks (optional).
- **Environment on Modal:**
  - `PYTHONPATH=/workspace:/exp`
  - `HF_HOME=/mnt/vtc/hf` (model cache), `HF_DATASETS_CACHE=/tmp/hf_datasets`, `HF_HUB_OFFLINE=1`
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `CUDA_DEVICE_MAX_CONNECTIONS=1`
  - W&B secret: `report_to: wandb`, project `sft-tuning`
- **Host:** 8 cores and 64 GiB (`dataset_num_proc: 8` for the VLM row map).

### Data and checkpoints (on the Modal volume `vtc-halo`, mounted at `/mnt/vtc`)

- **Model:** `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, cached under `/mnt/vtc/hf`. On HF Jobs, download it from the Hub into a bucket `HF_HOME` once.
- **Rows** (JSONL, one row per line, `messages` a JSON string with images as data URIs):
  - `/mnt/vtc/data/261210_sft_mini200/{train,heldout,batch150,val100,small22}.jsonl`, about 9 GB together.
  - Built locally under `experiments/261210_sft_mini200/out/`; the sizes and sha256 values are in that README.
- **Datasets:** `save_to_disk` splits are built in a CPU job from the JSONLs (`assemble.py`: a training file in a given order, checked against an expected sha256, plus `heldout.jsonl` as the test split).
  - Moving the JSONLs to a private HF bucket (`hf buckets create … --private`) and assembling in the job is the natural port.
  - **The held-out set is always the same `heldout.jsonl`** (sha256 `69ba53cf…4d60`, 60 rows): every run's held-out loss is compared on it.
- **Checkpoints:** `/mnt/vtc/runs/<experiment>/<run>/checkpoint-<N>/`, full state (adapter, optimizer, scheduler, trainer state).
  - **The warmdown needs grouped's `checkpoint-62`. A local copy already exists** (downloaded 2026-12-11; git-ignored, under `experiments/261211_hf_jobs/out/`):
    - `grouped-checkpoint-62/`: the full training state, 2.3 GB (adapter 812 MB, optimizer 1.62 GB, scheduler, trainer state at `global_step` 62 with held-out evals 0.4592 / 0.4586).
    - `engine-main_grouped-62/`: the vLLM export, 784 MB.
    - `grouped62.sha256`: sha256 of every file. Check uploads against it.
    - Source: `vtc-halo:/runs/261210_sft_mini200/grouped/checkpoint-62` and `…/engine/main_grouped-62`.
    - Gotcha: `modal volume get <dir> <local>` into a path that doesn't exist writes every file to that one path, each overwriting the last. Download into an existing directory.
- **Moving results back:** a finished HF checkpoint has to return to the Modal volume (`uv run modal volume put vtc-halo …`). Export (`export_vllm.py`, a CPU Modal job) and the B200/B300 eval servers read it from there.

## Known-good numbers to check parity against (Modal, 1× H200, the grouped recipe)

- **Throughput:** about 2,200–2,300 trained tokens/s on mini200-sized rows (16-row steps of about 100–400k tokens). 1,707 tokens/s on the 59,983-token row.
- **Peak memory:** 108.3 GB training peak at `max_length` 52,000; 116.4 GB on the 60k row (of 143.8 GB).
- **The grouped run** (`runs/261210_sft_mini200/grouped`):
  - Step-1 loss 0.4116 and grad norm 0.23.
  - Held-out loss 0.4592 at step 31 and 0.4586 at step 62.
- **Resume check** (`261211_sft_cont`): resuming `checkpoint-31` with `ignore_data_skip: true` continued HF's `num_input_tokens_seen` from 9,108,292.
  - Halo's `num_unmasked_output_tokens_seen` restarts at 0 on resume; that's cosmetic.
  - **HF takes `save_steps` and `eval_steps` from the restored trainer state** (31 for grouped checkpoints), not from the config. Plan saves around that, or edit the copied `trainer_state.json`.
- **Parity run suggestion:** 4 steps of the grouped config from scratch on the first 4 windows of `train_grouped_index.jsonl`, compared with the grouped run's first 4 logged steps (loss, grad norm, trained tokens).
  - Bit-exact isn't expected (different host), but losses should match to about 3 decimals.
  - About 15 min of H200.

## The first real job: warmdown of grouped 62 (data and config come from the training session)

- **Resume:** `grouped/checkpoint-62` with `ignore_data_skip: true` and `max_steps: 82`.
- **Schedule:** `lr_scheduler_type: warmup_stable_decay`, `warmup_steps: 10`, `lr_scheduler_kwargs: {num_stable_steps: 52, num_decay_steps: 20, decay_type: cosine}`. That's 3e-4 through step 62, then cosine to 0 over steps 63–82. Halo accepts this; `probe_long` in `261210_sft_mini200` checked it.
- **Data:** 20 windows of 16 rows from the new `warmdown100` trajectories (`experiments/261211_warmdown_data`, being generated now), grouped packing, unmasked.
  - Possibly a second arm replaying 20 mini200 windows.
- **Everything else:** grouped's config (`261210_sft_mini200/configs/main_grouped.yaml`): LoRA r 16 / α 32 on attention, gate and experts (list form), `max_length` 52,000, `gradient_accumulation_steps` 16, `VTC_SEQUENTIAL_SAMPLER=1`.
- **Size:** about 6–8M tokens, so about 50 min of H200 with loading.

## Money and rules

- **Every HF Jobs run needs the user's go-ahead** with scope, flavor, timeout and a cost estimate. Check current prices with `hf jobs hardware`.
- Use `hf jobs run --dry-run` first, and always set `--timeout`.
- **Secrets from environment variables only** (`HF_TOKEN`, `WANDB_API_KEY`, passed with `--secrets`). Nothing secret in configs, logs or the repo.
- **This sandbox:** Hub calls need `HF_HUB_DISABLE_XET=1`, and `HF_HUB_OFFLINE=0` / `HF_DATASETS_OFFLINE=0` overriding the session's `1` (`HF_HUB_OFFLINE=1` is set in the environment). Modal calls need the certifi CA bundle (see memory notes).
- **Don't use Modal GPUs for training** any more. Modal CPU jobs (volume transfer, export) are fine.
- Experiment code goes in this directory only. Nothing in `src/` unless the user asks.

## Hand back

- A launcher (`hf_app.py` or a shell script) with a dry-run mode.
- The parity run's numbers against the grouped run's first steps.
- The data and checkpoint transfer commands both ways.
- This README updated with exact commands, costs and gotchas.
