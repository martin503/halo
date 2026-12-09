# Mini generates its own W = 8 data on page text

**Question (user design, 2026-12-09).** Can Inkling-2-Mini solve tasks under the W = 8 block schedule when its packed old turns are given as the exact text their pages draw (instead of images), so that its trajectories become on-policy SFT rows by swapping that text for the page images (CAPS: text teacher, image student)? Reading questions can then be run on the same contexts.

**Setup.** Exploratory, seed 2, easy15, `src/` at `710c6d09` (clean; this directory untracked).
- `pagetext_model.PageTextBlockModel`: builds the prompt with the image pipeline (`BlockTurnModel.prepare`, whole-turn pages 12 px / 1.25, 60-character rows, `max_image_to_text` 1.0, reuse and no-internet notes), so packed turns, text fallbacks and block boundaries are identical to the image version; then replaces each image message by the rows its pages draw, one row per line, glyphs only (`[N:K]` markers as characters, headers as bare text at the start of a row, escapes as on the page, a turn's pages simply continuing). No added notation.
- System note rewritten for text by exact sentence replacements (`NOTE_EDITS`, each asserted to occur once): "shown in a packed text format", "the oldest 7 are packed together", headers "always start a new row", no colours, no red fill, no columns; "The text is cut into rows of at most 60 characters, one row per line of the message. When a row ends and the next row does not start with a marker or a header, the text simply continues"; escapes "written as Python escape sequences … each stands for exactly one character"; "What those packed turns show is complete and accurate".
- Tests (`uv run pytest experiments/261209_mini_pagetext`, 4 pass): page text decodes back to each turn's sections; page counts equal the image messages' pages; text and image prompts have the same messages apart from packed turns; no image wording in the note; rows ≤ 60 characters.
- Runs (Daytona, network blocked, task env, effort high, 16,384 per reply; from `packages/vtc/` with `SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1`):
  - `uv run python experiments/261209_mini_pagetext/agent.py run configs/mini-pagetext-w8-free.yaml --seed 2 --max-tasks 15` (free variant, 65,536), then `grade`.
  - Overflows rerun on paid Mini (user policy): `configs/mini-pagetext-w8-paid200k.yaml` (`thinkingmachines/Inkling-2-Mini:peft:262144`, `context_tokens: 200000`, tasks `easy15-mini-pagetext-overflow.yaml`), `--max-tasks 1`.
- Rows: `uv run python experiments/261209_mini_pagetext/rows.py --run mini-pagetext-w8-free-s2` → `out/rows/<run>/rows.jsonl` (+ PNGs). A row = the image-version context of a block's last call + that call's turn. Checked for every call of every block: its image context is a prefix of the row (messages and pages); the page-text prompt rebuilt from the stored trajectory has the length the run recorded; text and image contexts differ only in packed turns.

## Results

| | Mini text mode (`261209_task_env` `modal-l0-free-taskenv-s2`) | Mini page text W = 8 (free) |
|---|---|---|
| Resolved | 13/15 (missed 11848, 13925) | 13/15 (missed 11848; 13925 ran out of context, empty patch) |
| Calls | 434 | 388 |
| `sed -n` commands | 76 | 101 |
| Peak prompt per instance, median / max | 25,253 / 58,066 | 28,796 / 62,559 |
| Reasoning turns quoting `[N:K]` | 0 | 1 (8 markers) |
| Cost (estimates) | $0 Tinker | $0 Tinker, Daytona $0.13, grading $0.03 |

Paid rerun of `django__django-13925` (200k cap): resolved, 41 calls, peak 68,907 tokens, Tinker $0.05, Daytona $0.02 (estimates). It is not a continuation of the free trajectory: the first call is identical, then the sandbox output differs (the first `ls -la` shows the root directory's creation time, 20:48 vs 20:59), so the prompts diverge. Sampling repeats; the environment doesn't.

**SFT rows** (free run): 60 rows, all checks passed. From the 13 resolved trajectories: 51 rows (median 4 per trajectory), image row length median 11,913, p90 15,709, max 21,083 tokens (609,570 in all). Page-text prompt at a block's last call / its image row (blocks after the first): median 2.45×, min 1.55×, max 3.34×. Trained assistant turns 368, of which 38 (10.3%) are carried turns that Halo would train twice until per-message weights land (`261209_halo_message_weight/`).

## Conclusion

- Mini on page text performs like Mini on plain text at this sample size (13/15, same misses), with fewer calls but a third more `sed -n` re-reads and about 14% higher peak context (page text costs more tokens than plain text).
- The `[N:K]` marker vs literal-slice ambiguity didn't show up as a problem here: Mini copied markers into its reasoning in 1 of 388 turns. Keep monitoring it in generated data (user decision).
- Rows line up exactly with what Mini saw. A 200k page-text cap can give image rows above 95k tokens (at the 1.55× ratio seen: about 129k), so rows over the trainable limit will need dropping or an extra split. The cap is provisional (user, 2026-12-09): revisit it if trajectories near it rarely resolve or rows often exceed 95k after rendering.
