# 261212_submission: what `competition/submission.yaml` needs, and what's still missing

**Decisions (user, 2026-12-12):**
- Repo name `vtc`: model `m6rtine/vtc` and dataset `m6rtine/vtc`.
- The baseline stays base Mini L0. The older base-Mini-on-images runs (easy15) go into the writeup as supporting evidence.
- `agents`: Claude Code (built the repo), plus Neon for the blog.
- Publishing waits until everything else is ready.

**Done (2026-12-12):**
- Gap 1: `recipes/grouped62/` holds the scripts as they ran, with a README of the pipeline and of the changes. `recipes/` is excluded from ruff/ty because the scripts import `halo`.
- Gap 2: `ServerConfig.source: hub` (`src/vtc/serving/modal_vllm.py`) is a separate Modal app that downloads the base model, and the adapter (`hub_repo` + pinned `hub_revision` + `hub_subfolder`), into the volume `vtc-eval-hub`, created on first use. `configs/servers/b300-base-hub.yaml` is ready. `b300-grouped62-hub.yaml` waits for the upload's commit sha. The default `volume` source is unchanged. The hub path is unit-tested but hasn't run on Modal yet.
- The page-id equivalence is shown (`261211_final_b300` README): seeds 2 and 3 stand.

**Done, second pass (2026-12-12 afternoon):**
- Uploaded to private Hugging Face repos (`upload_hf.py --go`, log `out_upload.log`). Model `m6rtine/vtc`, commit `6f74a9d7f83ec1e8955899916864d998d65c360d`: `vllm/` and `halo/` adapters plus the card. Dataset `m6rtine/vtc`: train/heldout rows and indexes, `split.json`, the 4 teacher runs and the card.
  - The cards still say "link added when published" in place of the fork and writeup links; re-upload `README.md` once those exist.
  - The credential scan before upload found 46 matches, all false positives (BIDS `task-…` file names, one place name).
- `configs/servers/b300-grouped62-hub.yaml` is pinned to that commit, and `vtc eval --dry-run` accepts it.
- The hub path was checked on Modal (`hub_check.py configs/servers/b300-base-hub.yaml`, log `out_hub_check.log`, about $2):
  - cold volume; the 20 GB base model downloaded in 63 s;
  - warm after 8.8 min; replied over the tunnel;
  - KV cache 650,580 tokens, the same as the volume path.
  - The adapter's hub download can only run in a container once the repo is public (the container has no token). It was checked from this machine instead.
- `competition/submission.yaml` and `competition/SUBMISSION.md` are filled. Headline: mean peak prompt tokens (user decision), 43,743.65 base vs 24,482.45 ours.
  - Seed 1's 2 capped tasks use their measured records (peak at the cap), not the seed 2–3 imputation the blog uses (24,635).
  - All 18 points are listed, with slowdowns.
  - Validated against the tip's template: same keys and types.
  - Still empty: `partner_tracks`, `builds_on`, `trajectories`, `writeup`, `finetune.post`, `artifacts`, the fork branch.

**Published (2026-12-12, user's go-ahead):**
- The user pushed `work` to the public fork `martin503/halo`.
- Both HF repos `m6rtine/vtc` (model and dataset) are public. Their cards link the recipe in the fork; the writeup link is still "added when published".
- The adapter at the pinned commit `6f74a9d7…` downloads without a token, so the hub eval path needs no HF token.
- `packages/vtc/README.md` was rewritten: setup, keys, `vtc eval`, the other commands, the training recipe, the layout.

**Final (2026-12-12, user decisions):**
- `finetune.post` is set to the X post, `builds_on` lists 6 entries (mini-swe-agent, SWE-rebench V2.1, SWE-bench Verified, Glyph, TraceLite, CAPS), and `final_review: true`.
- No trajectories: the submission enters `ft-inkling` only; `trajectories` stays `[]`.
- The staged, email-redacted archive of the session logs (`/tmp/claude-501/traj/`) was not uploaded.

**Status (2026-12-12): prep only.** Nothing has been uploaded, published or written into `competition/`. Every publishing step (Hugging Face, public fork, writeup, X post) is the user's call. Cutoff: **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)**, per the `competition` branch tip `f46dfdbb`. The tip's template has the same keys as ours; only the comments changed.

## Blocking gaps (a submission without these is incomplete or can't be rerun)

1. **The training code isn't in the repo.**
   - Missing: the recipe's helpers live in `experiments/261210_sft_mini200/`, where only the README is tracked: `build_rows.py`, `split.py`, `group_rows.py`, `reorder_rows.py`, `make_configs.py`, `launch.py` (sequential sampler), `modal_app.py` (prep/train/export on Modal) and `export_vllm.py`.
   - Rule: AGENTS.md requires training code, configs, data generation and eval code to be in the public fork.
   - Proposal: promote them into a tracked recipe directory. The trainer needs only the Halo config, `launch.py` and the ordered dataset. Data generation needs the `vtc run` configs (already tracked), `build_rows.py`, `split.py` and `group_rows.py`.
2. **The eval can't run outside our Modal account.**
   - The problem: `vtc eval` serves the base weights from the HF cache on our private Modal volume `vtc-halo` (`HF_HUB_OFFLINE=1`) and the adapter from `vtc-halo:/runs/261210_sft_mini200/engine/main_grouped-62`.
   - The judges also need a Modal account with B300 access, a Modal secret `vllm-eval` with `VLLM_API_KEY`, the same key in their shell, and a Daytona API key (30 sandboxes, 300 GiB).
   - Proposal: download the base model and the adapter from the Hub into a volume created on first use, with the adapter named by HF repo and revision in `configs/servers/b300-grouped62.yaml`. Document the secrets.
3. **Nothing is on Hugging Face yet** (account `m6rtine`). See "Uploads" below.

## Field by field (draft values; sources in brackets)

| field | draft | source / open question |
|---|---|---|
| `track` | `ft-inkling` | set |
| `partner_tracks` | `[]` unless the user enters any | **decision**: Modal ran the training (1× H200), the eval servers (B300) and checkpoint evals; Nebius ran Small generation, which wasn't in grouped 62's data |
| `title` | e.g. "Inkling-2-Mini reads its own old turns as images: 44% smaller peak context on SWE-bench Verified at the base model's resolve rate" | **decision** |
| `description` | method in 3–6 sentences (see "Method in one paragraph") | draft below |
| `base_commit` | `bbf58212…` | unchanged; the tip moved to `f46dfdbb`, so moving it is optional |
| `run.command` | the eval command (see `finetune.eval_command`) | the ft rerun is "retrain + eval" |
| `run.config` | `packages/vtc/configs/runs/final50-mini-images-w8-vllm-grouped62.yaml` | |
| `run.gpus` / `hardware` | `1` / `B300` | |
| `run.minutes` | measured `vtc eval` wall time per seed; see the open question below | `out/eval_*` logs in `261211_final_b300` |
| `result.metric` | **decision**: "SWE-bench Verified tasks resolved (final50)" or "mean peak prompt tokens per task" | both measured, 3 seeds each; every point goes in `points` either way |
| `result.baseline` / `value` | resolved: `40.67` / `39.0`. Peak prompt: `43744` / `24635` | `261211_final_b300` README, "All three seeds"; grouped 62 s1's 2 unfinished tasks count as unresolved |
| `result.repeats` | `3` | |
| `result.seed` | `20261210` (the training seed) | the template says the training command's seed goes here |
| `result.conditions` | final50 (40 easy + 10 medium), 95k context cap, temperature 1.0, effort high, 250-call step limit, 95 min per task, 30 Daytona workers, vLLM on 1× B300, eval seeds 1–3 | |
| `result.points` | per seed and model: resolved, easy, medium, calls, completion tokens, mean peak prompt | table in `261211_final_b300` |
| `finetune.checkpoint` | `https://huggingface.co/m6rtine/<model repo>` | **decision**: repo name |
| `finetune.recipe` | the promoted Halo config | gap 1 |
| `finetune.command` | the promoted launch line (`python launch.py <config>` in the Halo image on 1× H200, `VTC_SEQUENTIAL_SAMPLER=1`) | gap 1 |
| `finetune.dataset` | `https://huggingface.co/datasets/m6rtine/<dataset repo>` | **decision**: repo name |
| `finetune.dataset_code` | the promoted build/split/group scripts + `src/vtc` | gap 1 |
| `finetune.generated_with` | `["Tinker: thinkingmachines/Inkling-2-Mini"]` | the teacher trajectories (pilot50, batch200; page text W = 8) |
| `finetune.eval_command` | `cd packages/vtc && uv run vtc eval configs/runs/final50-mini-images-w8-vllm-grouped62.yaml --server configs/servers/b300-grouped62.yaml --seed <1,2,3> --max-tasks 50`; base: `final50-mini-l0-vllm-base.yaml` + `b300-base.yaml` | **decision**: keep two configs, or add a single `--model base|grouped62` |
| `finetune.eval_data` | `packages/vtc/configs/tasks/swebench-verified-final50.yaml` (instance ids of `princeton-nlp/SWE-bench_Verified`) | |
| `finetune.post` | X post address | user |
| `final_review` | `false` until the user says so | |
| `trajectories` | sessions of the coding agents, scanned with trufflehog, on HF | **decision** |
| `builds_on` | candidates: mini-swe-agent (harness), SWE-rebench V2.1 (training tasks, CC-BY-4.0), SWE-bench Verified (eval), the CAPS idea (teacher on text, student on images) if it's a published method | **ask the user**; don't guess |
| `writeup` | HF Space or Lovable address | user |
| `artifacts` | eval logs (`*.log` needs `git add -f`) or a link to the uploaded run records | **decision** |
| `agents` | `{name: "Claude Code", model: "claude-opus-5-5"}` plus any others used | **ask the user** |
| `limitations` | see below | draft |
| `extra` | `{model: "thinkingmachines/Inkling-2-Mini"}` | set |

**Open question: `run.minutes`.**
- Measured wall times of `vtc eval`:
  - grouped 62: s2 48.5 min (with the page-id fix; s1 was 102 min before it); s3 from its log.
  - base L0: s1 18 min; s2 and s3 from their logs.
- Server warm-up was 4.4–8.2 min of each. Read the remaining numbers from the logs before writing them.

## Method in one paragraph (draft for `description`)

Coding agents re-send their whole history every turn. We keep the last turns as text and render older turns as page images (W = 8: each block of 7 old turns becomes stitched pages), which Inkling-2-Mini reads through its vision tower. We fine-tuned Inkling-2-Mini with Halo (LoRA r 16 on attention, gate and experts; 1 epoch, 62 steps) on 192 of its own resolved SWE-rebench V2.1 trajectories. Those were generated in text form and replayed with the old turns as the exact pages that text draws (teacher on text, student on images). On 50 fresh SWE-bench Verified tasks (no shared repository with the training data), served by vLLM on one B300, the fine-tuned model resolves 39.0/50 against base Mini's 40.67/50 in plain text mode (3 seeds each), with a mean peak prompt of 24,635 tokens against 43,744. It costs 1.62× the calls and 1.55× the completion tokens.

## Limitations (draft)

- **Resolve rate:** 1.7 tasks fewer than base text mode (39.0 vs 40.67 of 50); within seed noise (L0 seeds range 38–44), but not better.
- **Cost:** 62% more model calls and 55% more completion tokens than base text mode.
- **Speed:** image requests are slower to serve. Until the page-id fix, re-sending every page per call made grouped 62 about 5× slower end to end on a home uplink.
- **Eval set:** 50 tasks, selected among instances base Mini finishes in the teacher's setting (`261211_final_eval`). One task family (SWE-bench Verified), Python only.
- **Seed 1 of grouped 62** ran before the page-id fix. Its 2 tasks that hit the 95 min cap count as unresolved; both were unresolved in seeds 2 and 3.
- **Untested:** no general-ability regression check, no base model in image mode on final50, no other harness.

## Uploads (prepared, not run): `upload_hf.py`, dry run by default

- **Model repo** (`m6rtine/<name>`, private first):
  - `vllm/`: the exported adapter `engine/main_grouped-62` (784 MB, what `vtc eval` serves).
  - `halo/`: the Halo checkpoint's adapter, `adapter_config.json` and `trainer_state.json`, without `optimizer.pt`, `scheduler.pt` and `rng_state.pth`.
  - The card: `cards/model.md`.
  - Local copies: `experiments/261211_hf_jobs/out/{engine-main_grouped-62,grouped-checkpoint-62}`, checksums in `grouped62.sha256`.
- **Dataset repo** (`m6rtine/<name>`, private first):
  - `train_grouped.jsonl` (991 rows, 3.4 GB, in training order) and `train_grouped_index.jsonl`.
  - `heldout.jsonl` (60 rows) and its index.
  - `split.json`.
  - The card: `cards/dataset.md`.
  - Optionally the teacher runs' text trajectories (`runs/{pilot50,batch200}-mini-pagetext-w8-*-s1`).
- **Eval records** (optional, for `artifacts`): the 6 final50 runs' `records/`, `trajectories/`, `grades/` and `eval_summary.json`.
- **Sandbox note:** `HF_HUB_DISABLE_XET=1` is needed here (Xet uploads hang); 3.4 GB over LFS takes a while on this uplink.
