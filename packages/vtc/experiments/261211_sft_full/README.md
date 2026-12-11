# 261211_sft_full: one SFT run over all reviewed data, in two stages

**Question:** does the locked grouped recipe (`261210_sft_mini200`, `main_grouped`) get better with all the reviewed data (mini200 + batch150 + val100 + small22) in one run with a stage-2 decay?

**Answer so far: no, not against grouped 62.**
- Held-out loss ends at 0.4631, against grouped 62's 0.4586.
- The stage-boundary checkpoint (58) is 2× less efficient than grouped 62 on 30mEval, at 16/20 resolved against grouped's 17/20.
- The final checkpoint (132) has not been evaluated (user: maybe not).
- The plan moved on to `261211_sft_cont`: grouped 31 continued on the remaining Mini data, unmasked, with grouped's packing.

Exploratory: git `82856ba4` with a dirty tree (this experiment and the review are uncommitted), Halo 1.3.0 image with the checkout mounted (Halo tree clean). User decisions are in `PLAN.md` (2026-12-11) and in `261210_sft_mini200`'s README, "Preparing the big run".

## Data (`build_order.py`, `assemble.py`)

- **Sources:** rows built by `261210_sft_mini200/build_rows.py`: `mini200.jsonl` (its training rows, uploaded earlier as `train.jsonl`), `batch150.jsonl`, `val100.jsonl` and `small22.jsonl`. The 8 held-out mini200 trajectories (`heldout.jsonl`, 60 rows) stay the validation set.
- **Review:** `261211_data_review/out/drop.json` (12 trajectories, including `tobymao__sqlglot-1062` and the 17-row Small trajectory `tortoise__tortoise-orm-277`). `mask.json`: 163 turns set to `weight: 0`.
  - A row's assistant messages are its carried turns (already weight 0) followed by its trained turns in `turns` order. Checked on all 2,291 rows.
  - 162 masks landed: one was in `falconry__falcon-1914`, which was cut (below).
- **Order:** 16-row windows of whole trajectories, read in file order (`launch.py` with `VTC_SEQUENTIAL_SAMPLER=1`), seed 20261211.
  - **Stage 1:** Mini only (mini200 + batch150), every window filled exactly. A window starts from the next trajectory and is completed by an exact subset sum over the remaining ones, earliest preferred; a starting trajectory nothing completes moves to stage 2. Stage 1 stops at 60% of the Mini rows.
  - **Stage 2:** the rest, plus val100 and small22, also filled exactly.
  - The one short window left over (15 rows: `falconry__falcon-1914`) was dropped (user), so all 132 steps have exactly 16 rows.
- **Result:**

  | | Steps | Rows | Trajectories | Tokens |
  |---|---|---|---|---|
  | Stage 1 | 58 | 928 | 190 | 17.7M |
  | Stage 2 | 74 | 1,184 | 213 | 23.6M |
  | **Total** | **132** | **2,112** | 403 | 41.2M |

  No trajectory is split across windows. Assembled on Modal from the volume's sources (`prep_full`), sha256 `ef0aa1ee609f3335c6b49ca4f1329b4a179f8a9a40f39e718162bdc0bec6c09c`. Dataset `/mnt/vtc/data/261210_sft_mini200/split_full`.
- **Collator check (`build_check.py`, `check`):** 8 rows, one per mask reason, a masked Small row, the longest row (56,067 tokens), and val100 and batch150 rows. Halo's data path and the hand count agree on all 8; masked turns count as weight 0.

## Config (`make_configs.py`, `configs/main.yaml`)

The grouped recipe with these changes:
- `max_length` 60,000 (`probe_long` in `261210_sft_mini200`: the 59,983-token row peaks at 116.4 GB).
- `lr_scheduler_type: warmup_stable_decay`, `warmup_steps` 10, `lr_scheduler_kwargs: {num_stable_steps: 48, num_decay_steps: 74, decay_type: cosine}`: 3e-4 through step 58, cosine to 0 over steps 59–132.
- `save_steps` / `eval_steps` 58, so saves and evals at 58 and 116, plus at 132 through HF's end-of-training save and eval (checked present in the image's transformers 5.24.1).
- 1× H200, 8 cores / 64 GiB host, W&B `261211_sft_full`.

## Run (`modal_app.py --only main`, app `ap-0BOHtdUoHWpRFNqAKpLfh6`)

**Overall:** 2026-12-11 14:14–19:35 CET. Return code 0. Wall 19,237 s, of which 18,880 s training (about 2,200 tokens/s). Peak 125.4 GB of 143.8 GB. About $41 at the upper-bound rate (estimate).

**Held-out loss** on the same 60 rows as every run:

| Step | Held-out loss | Accuracy | Entropy |
|---|---|---|---|
| 58 | 0.468 | 0.8178 | 0.2619 |
| 116 | 0.4627 | 0.8197 | 0.2588 |
| 132 | 0.4631 | 0.8198 | 0.2559 |

For comparison: grouped 0.4592 at step 31 and 0.4586 at 62; `main_full` 0.4613 at 65.

**Train loss:** stage 1 mean 0.413; stage 2 mean 0.435.
- Stage 2's level is set by small22 windows: Spearman +0.76 between a window's small22 share and its loss over steps 59–73. Step 65, a single small22 trajectory (`diofant__diofant-726`), had loss 0.699. Windows without small22 average 0.40, the same as stage 1.

**Grad norm:** median 0.44 in stage 1 and 0.57 in stage 2, against grouped's 0.32. 19 steps went above 1 (5 in stage 1, 14 in stage 2): 19, 28, **36 (3.53)**, 52, 53, 59, 67, 71, 75, 83, 84, 90, 92, 100, 103, 110, 116, 125, 128. All were clipped at HF's default `max_grad_norm` 1.0, and the loss recovered at once each time.
- **Small doesn't drive the spikes:** the small22 share correlates *negatively* with grad norm in stage 2 (−0.47), and small22 windows had grad norms of 0.39–0.50.
- **Masked trajectories don't either:** 64% of windows contain one, so their presence in 2 of the first 3 spike windows is the base rate.
- **The mini200 trajectories in spike windows** (steps 28 and 36) were in calm steps of both earlier runs (`main_full`'s order is reconstructed in `261210_sft_mini200/shuffled_order.py`).
- **One exception:** `jcmgray__quimb-255` (batch150) is in this run's step-19 spike (1.54) and in `261211_sft_cont`'s step 63 (3.56). That's the second trajectory after `sqlglot-1062` to recur across orders; drop it next time.

## 30mEval of checkpoint 58 (`configs/runs/30m20-mini-images-w8-vllm-full58.yaml`)

**Setup:**
- 30mEval = `configs/tasks/swebench-verified-30m20.yaml`: the 21 easy15 + rest20 instances grouped 62 finished in under 30 minutes, minus `psf__requests-1921`, which every run so far has failed.
- Served by `eval_server.py`: this experiment's engine directory, adapters named `full-*`, app `vtc-sft-full-eval`.
- Modal sandboxes for all 20 at once (user decision 2026-12-11), 45-minute wall cap per instance. Exported as `engine/full-58`.
- B200 16:37–17:33 CET (about $10), Modal sandboxes $1.56, grading $0.09.

**Results:**
- **Resolved 16/20**, against grouped 62's 17/20 on the same instances.
  - Gains: `django-11848`, and `sklearn-14710` (lost by grouped 62 to the Daytona grading timeout).
  - Losses: `django-11119`, `django-13279` and `django-16136`. All three hit the 45-minute cap with no patch, at 126, 91 and 81 calls.
- **Totals:** 1,137 calls, 530,707 completion tokens, mean peak prompt 22,996.

On the 16 instances first finished (all 16 also finished by grouped 62; the rest20 ones compared with Mini text L0):

| | Completion tokens | Mean peak prompt |
|---|---|---|
| Checkpoint 58 | 318,916 | 20,089 (as text: 47,184, so images are 2.23× smaller) |
| Grouped 62 | 149,606 | 14,526 (as text: 27,635, 1.79×) |
| Mini text | 177,570 | 32,338 (text L0) |

On the 12 easy15 instances: checkpoint 58 200,237 completion tokens, grouped 62 85,871, teacher (page text W = 8) 100,209. Mean peak prompt there: 16,772, 11,723 and 27,671.

**Infrastructure:** 272 vLLM requests got HTTP 408 from the Modal web endpoint ("Missing request, possibly due to expiry or cancellation"), mostly while all 20 agents ran (16:48–17:04).
- Each was retried after a growing wait (5, 15, 30, 60 s and up), which likely pushed some of the three cap-outs over 45 minutes.
- None in the earlier runs on the old server.
- Probably Modal's 150 s synchronous limit and redirect expiry under load (not verified).
- **For the final eval, reach vLLM through a `modal.forward` tunnel instead of the web endpoint** (no 150 s limit, no redirects).

## Not done

The final checkpoint (132) is neither exported nor evaluated.
