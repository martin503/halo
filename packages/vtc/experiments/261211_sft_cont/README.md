# 261211_sft_cont: grouped checkpoint 31 continued on the remaining Mini data

**Question:** does continuing the locked grouped recipe from its checkpoint 31 on the rest of the Mini data (mini200 remainder + batch150 + val100, unmasked) with a final cosine decay beat grouped 62?

**Answer: no.** Grouped 62 stays the best checkpoint (user, 2026-12-12).
- Final held-out loss ties grouped 62 exactly (0.4586).
- On 30mEval under the same conditions it uses about 2× grouped 62's completion tokens.

Exploratory: git `82856ba4`, dirty tree.

## Setup

- **Data (`build_order.py`):** every Mini trajectory (mini200, batch150, val100) not in `261211_data_review/out/drop.json`, not held out, and not trained by grouped steps 1–31. That's 285 trajectories, 1,456 rows, 28.1M tokens.
  - Rows exactly as built: carried turns weight 0, no review masks.
  - Packed with `group_rows.py`'s algorithm (seed 20261211): 91 windows of 16, 3.11 trajectories per window, 38 split.
  - The short last window (10 rows) was dropped.
  - Assembled on Modal (`assemble.py`, sha256 `ccb9fe0a…826b`) as `split_cont`.
- **Config (`make_configs.py`):** `main_grouped.yaml` plus:
  - `resume_from_checkpoint` = grouped `checkpoint-31`, copied into `/mnt/vtc/runs/261211_sft_cont/main/`;
  - `ignore_data_skip: true`, `max_steps: 122`;
  - `warmup_stable_decay`: stable to step 76, cosine to 0 over steps 77–122.
  - **Gotcha:** HF took `save_steps` / `eval_steps` (31) from the restored trainer state, not the config (76). So it saved and evaluated at **62, 93, 122**, not 76.
- **Run:** Modal H200 app `ap-cMjT8vpE5dkPPvef1JjItx`, 2026-12-11 18:02–21:40 CET. Return code 0, wall 13,190 s (about $26), peak 113 GB.
  - Resume verified: HF's `num_input_tokens_seen` continued from 9,108,292. Halo's `num_unmasked_output_tokens_seen` restarts at 0 on resume (cosmetic).

## Results

**Held-out loss** (same 60 rows as every run): 0.4607 (step 62), 0.4606 (93), **0.4586 (122)**. Grouped 62: 0.4586.

**Grad norm:** median about 0.31, the same as grouped's 0.32. Spikes are clipped and spread across data sources, none tied to val100:

| | Spearman (val100 share vs grad norm) | Spike rate with val100 | Spike rate without |
|---|---|---|---|
| Continuation | +0.02 | 11% | 14% |
| Big run, stage 2 | +0.05 | 18% | 22% |

`jcmgray__quimb-255` (batch150) recurred in spikes across runs (big-run step 19 and continuation step 63); drop it next time.

**30mEval** (`configs/tasks/swebench-verified-30m20.yaml`, Modal B200 server `eval_server.py`):

| Run | Instances | Calls | Completion tokens | Mean peak prompt | Resolved |
|---|---|---|---|---|---|
| Checkpoint 62, Modal sandboxes | 20 (2 hit the 45-min cap) | 1,025 | 558,266 | 23,440 | 12 of 13 graded |
| Checkpoint 62, Daytona (stopped at 16) | 16 | 683 | 320,272 | 19,661 | not graded |
| Checkpoint 122, Daytona (stopped at 13) | 13 | 422 | 189,456 | 15,692 | not graded |

**Same backend, same instances:**
- **Checkpoint 62 vs grouped 62, Daytona, 13 instances:**
  - Checkpoint 62: 442 calls, 206,596 completion tokens, mean peak 16,967.
  - Grouped 62: 314 calls, 107,845 completion tokens, mean peak 12,602.
  - Checkpoint 62 used more completion tokens on **12 of 13**.
  - Backend effect for the same checkpoint: Modal costs about 17% more completion tokens than Daytona.
- **Checkpoint 122 vs grouped 62, Daytona, 11 instances:**
  - Checkpoint 122: 353 calls, 146,522 completion tokens, mean peak 15,047.
  - Grouped 62: 267 calls, 72,478 completion tokens, mean peak 11,615.
  - The decay cut 22% of checkpoint 62's tokens, but checkpoint 122 still used about 2× grouped 62's, and more on 9 of 11.

**Why:** the continuation's steps 32–62 trained on trajectories that were *not* longer by the teacher's own statistics (32.6 calls and 19.7k completion tokens per trajectory, against grouped's slice at 36.3 and 23.9k). The generation process is identical across batches; `261211_warmdown_data`'s arm C tests batch150 directly.

**Also:** the eval-server web endpoint returned 0 HTTP 408s on these runs (272 on `261211_sft_full`'s checkpoint 58 eval).

**Exported adapters:** `engine/cont-62`, `engine/cont-122` (eval server `vtc-sft-cont-eval`, stopped).
