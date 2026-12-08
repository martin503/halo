# 261207 Rendering ladder: does Inkling-2-Mini still solve tasks when old observations are images?

## Question

PLAN.md Phase 3, first rung. With mini-swe-agent and the Phase 2 harness unchanged, render the tool outputs of older turns as `plainindent` pages (`plainindent-dejavu-12px-ls125-c40-v0`, the Phase 1 target). Does Inkling-2-Mini still resolve instances, how much context does it save, and does it think longer? Start from the simplest level (L1, k = 3), then build up (L2, denser layouts, rendered assistant turns) as long as performance holds.

Exploratory: the subset is picked using seed-1 outcomes and runs on the free variant. Numbers here decide what to run next and are not reported.

## Setup

Code: `src/` at `6af5522c` plus uncommitted changes (dirty tree), and this experiment's files.

**`src/` changes made for this experiment (generic, kept):**
- `vtc.agent.model.InklingTinkerModel.query` builds the prompt from chat-template messages plus PNGs (`vtc.providers.tinker.template_model_input`, which asserts the Tinker prompt length equals the processor's count) through a `prepare(text_messages) -> (messages, pngs, counts)` hook. The base class returns the history unchanged (L0). Each call's usage also records `text_prompt_tokens` (the same history in text mode), `image_tokens` (image patches) and the hook's counts. Prompt building runs under one lock shared by the worker threads.
- `vtc.render.tokens.render_chat` / `count_prompt_tokens` take `tools` (the bash tool is declared in the system segment).
- `TaskRecord` gains `text_prompt_tokens`, `peak_text_prompt_tokens`, `image_tokens` (None in older records).
- `RunConfig`: `level` L0–L5 (a render config is required above L0), `model_class` (dotted path) and `model_options` (passed to the model), and `run`/`grade` take `runs_dir`.

**Rendering (`ladder_model.py`, class `LadderModel(InklingTinkerModel)`):**
- **Which observations:** tool messages before the k-th last assistant message are "old" (L1 with k = 3; L2 is k = 1). Everything else is passed through unchanged.
- **What renders:** in an old observation, the body of each `<output>…</output>`, `<output_head>…</output_head>` and `<output_tail>…</output_tail>` block (regex `<(output|output_head|output_tail)>\n(.*?)</\1>`, DOTALL). The body is split on `\n`, dropping one trailing empty line, and rendered with `render_plainindent(lines, 1, config)`: rows `N│K│text`, N counted from 1 within each block. The tags, `<returncode>`, `<exception>` and `<warning>` text stay text. The tool message becomes a list of parts: text, one image part per page, text. The template writes each part as its own `<|message_tool|>bash…<|end_message|>` segment.
- **A block stays text** if the renderer refuses it (a line wider than 1,800 px, a tab or another control character, a glyph DejaVu lacks or draws at another width) or if its pages cost at least `max_image_to_text` (1.0) × its text tokens (pages: `image_cost`, patches + 3 per page; text: tokenizer without special tokens). An observation with no rendered block is passed through unchanged.
- Each observation is rendered once per instance, cached by SHA-256 of its content, so its pages stay byte-identical across calls (prefix cache).
- **System prompt note** (appended after a blank line to the system message, at every call of a rendered level):

  ```
  Older tool outputs may be shown as images instead of text, one output line per row, written as `N│K│text`: N numbers the rows of that output from 1 (it is not a line number in any file), K is how many spaces the line is indented by, and text is the line without that indentation.
  ```

**Subset (`select_subset.py` → `swebench-verified-easy15.yaml`, id `swebench-verified-easy15`):** instances of `configs/tasks/swebench-verified-100.yaml` whose seed-1 calls (`runs/baseline-l0-paid-s1`) would all still fit 65,536 tokens if every completion were 3× as long. Per call: prompt + 2 × (completion tokens of all earlier calls) + min(3 × its own completion, 16,384). Rendering savings are not subtracted. 15 instances, 14 resolved in seed 1 (`django__django-11848` was not):

`django__django-11119`, `django__django-11603`, `django__django-11848`, `django__django-13279`, `django__django-13363`, `django__django-13786`, `django__django-13925`, `django__django-15851`, `django__django-16429`, `django__django-16493`, `django__django-16801`, `pytest-dev__pytest-7982`, `scikit-learn__scikit-learn-14141`, `scikit-learn__scikit-learn-14710`, `scikit-learn__scikit-learn-15100`.

**Run configs (`configs/`):** as `configs/runs/baseline-l0-paid.yaml` (effort high, temperature 1.0, 16,384-token reply cap, past thinking kept, step limit 250, 3,300 s wall time, 1 CPU + 2 GiB sandboxes), except model `thinkingmachines/Inkling-2-Mini:peft:65536:free`, 5 workers, prices 0, and the subset above.
- `ladder-l0-free`: level L0.
- `ladder-l1k3-free`: level L1, render config `plainindent-dejavu-12px-ls125-c40-v0`, `model_class: ladder_model.LadderModel`, `model_options: {recent_turns: 3, max_image_to_text: 1.0}`.

## Commands

```bash
cd packages/vtc
uv run pytest experiments/261207_render_ladder/test_ladder_model.py
uv run python experiments/261207_render_ladder/select_subset.py
uv run python experiments/261207_render_ladder/compaction.py --subset easy15 --recent-turns 3
uv run python experiments/261207_render_ladder/compaction.py --subset all100 --recent-turns 3 --every 5
uv run python experiments/261207_render_ladder/compaction.py --subset all100 --recent-turns 1 --every 5
SSL_CERT_FILE=.venv/lib/python3.12/site-packages/certifi/cacert.pem uv run python experiments/261207_render_ladder/cache_check.py
uv run python experiments/261207_render_ladder/ladder.py run configs/ladder-l0-free.yaml --seed 2 --max-tasks 15 --dry-run
uv run python experiments/261207_render_ladder/ladder.py run configs/ladder-l1k3-free.yaml --seed 2 --max-tasks 15 --dry-run
```

`ladder.py run|grade <config> --seed --max-tasks [--dry-run]` calls `vtc.agent.run.run` / `vtc.agent.grade.grade` with `runs_dir=out/runs` (always allowing a dirty tree; records carry the SHA and dirty flag), after putting this directory on `sys.path` so mini-swe-agent can import `ladder_model.LadderModel`.

## Results

### Offline compaction on seed-1 trajectories (`compaction.py`, no API calls)

For each model call, the history it was sent is rebuilt in text mode and at L1. Both prompts are counted by the processor. The rebuilt text prompt is asserted equal to the `prompt_tokens` seed 1 recorded, and it was for every call (all calls of the 15 instances, every 5th call of all 100), so the text path is unchanged by the `src/` changes. Ratio = sum of text tokens / sum of rendered tokens over calls.

| Subset | Level | Calls used | Prompt-weighted ratio | Median of per-instance peak ratios | Slowest prompt build |
|---|---|---|---|---|---|
| easy15 | L1, k = 3 | all | 1.210 (7,912,149 / 6,539,952) | 1.197 | 0.24 s |
| all100 | L1, k = 3 | every 5th | 1.208 (70,040,512 / 57,984,508) | 1.189 | 0.84 s |
| all100 | L2 (k = 1) | every 5th | 1.217 (70,040,512 / 57,561,556) | 1.196 | 0.79 s |

L1 and L2 differ by under 1%: the last few turns' observations are a small part of the context. The ceiling of observation rendering at this config is about 1.2×, below a character-count estimate made beforehand (about 1.35×, assuming observations shrink 1.84× like whole files). Kept past thinking (about 30% of the context by characters) and tool calls stay text at L1/L2.

Per instance, at its last call (easy15, every 5th call): 10–49 pages; 0–10 old observations per instance passed through as text (no block rendered: not smaller, unrenderable or empty), 0–2 blocks unrenderable.

### Offline compaction of denser layouts at k = 0 (`compaction.py --recent-turns 0`)

Candidate configs (in this experiment's `configs/render/`, loaded before `configs/render/`): `plainindent-dejavu-10px-ls{100,125}-c40-v0` (the target with `font_size_px: 10`, `line_spacing` 1.0 / 1.25) and `halfpacked-dejavu-12px-w40-bracket-c40-v0` (`layout: packed`, DejaVu 12 px, line spacing 1.0, margin 4, `column_chars: 40`, `gutter_px: 14`, `line_starts_row: true`, `marker: bracket`, 40 px cells, `max_cells: 4096`, `max_width_px: 1800`). The sweep varies the last one with `--set` (`line_starts_row`, `font_size_px`, `column_chars`). Packed lines containing a full `[N:K]` are refused, so those blocks stay text. Every 5th call; ratio = text / rendered, prompt-weighted; in brackets the median of per-instance peak ratios.

| Layout | easy15 | all100 |
|---|---|---|
| plainindent 12 px, ls 1.25 (target) | 1.250 (1.207) | 1.221 (1.198) |
| plainindent 10 px, ls 1.25 | 1.379 (1.311) | 1.338 (1.302) |
| plainindent 10 px, ls 1.0 | 1.507 (1.420) | 1.445 (1.398) |
| half-packed `[N:K]` 12 px, width 40 | 1.534 (1.471) | 1.480 (1.428) |

Sweep on easy15, k = 0 (columns: characters per column):

| Layout | 30 | 40 | 60 | 80 | 120 |
|---|---|---|---|---|---|
| half-packed 12 px | 1.548 | 1.534 | 1.469 | 1.393 | 1.227 |
| half-packed 10 px | 1.675 | 1.657 | 1.588 | 1.530 | 1.374 |
| full packed 12 px | 1.658 | 1.684 | 1.710 | 1.694 | 1.686 |
| full packed 10 px | 1.769 | 1.782 | 1.796 | 1.795 | 1.786 |

Half-packed gains from narrow columns (short lines waste less of a row); full packed barely depends on width (the text flows). Packed pages use a fixed column width and add a column only when a single column would pass 1,800 px, so short outputs still pay for a full-width column; fitting each output's page (several widths, trimmed to the longest row) is not tried yet.

### Prefix cache with images (`cache_check.py`, free variant, `django__django-11119` calls 12–15, 1 sampled token each)

| Mode | Step | Prompt | Images | Shared with previous prompt | Cache hit |
|---|---|---|---|---|---|
| text | 0 | 14,271 | 0 | 0 | 0 |
| text | 1 | 14,409 | 0 | 14,271 | 14,208 |
| text | 2 | 14,671 | 0 | 14,409 | 14,336 |
| text | 3 | 15,520 | 0 | 14,671 | 14,592 |
| L1 k=3 | 0 | 10,580 | 14 | 0 | 0 |
| L1 k=3 | 1 | 10,441 | 15 | 8,336 | 8,320 |
| L1 k=3 | 2 | 10,688 | 16 | 8,816 | 8,704 |
| L1 k=3 | 3 | 11,520 | 17 | 10,228 | 10,112 |
| L1 k=3 | 4 (step 3 again) | 11,520 | 17 | 11,520 | 11,520 |

The cache works across image chunks: hits equal the shared prefix rounded down to 128-token blocks. At L1 the shared prefix stops where the observation that just aged past k turns into an image, so each call re-sends about 2k uncached tokens (text mode: a few hundred).

### Agent runs: L0 vs L1 (k = 3) on easy15, Tinker free, seed 2

Run 2026-12-07 from the Claude Code sandbox, both runs in parallel (5 workers each), `src/` at `6af5522c` with the changes above uncommitted (`git_dirty: true`). Graded with `ladder.py grade` (swebench 5.0.2 grading in Modal sandboxes). Grading in the sandbox needed `HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 HF_HUB_DISABLE_XET=1` (the session sets HF offline mode, and Xet downloads fail behind the proxy); two earlier grading attempts failed before starting any sandbox.

| | L0 (`ladder-l0-free-s2`) | L1 k = 3 (`ladder-l1k3-free-s2`) |
|---|---|---|
| Resolved | 14 / 15 | 13 / 15 |
| Exit statuses | 15 Submitted | 14 Submitted, 1 ContextOverflow |
| Model calls | 534 | 595 |
| Completion tokens | 157,817 | 187,250 |
| Prompt tokens sent (sum over calls) | 9,928,587 | 10,693,223 |
| Same histories in text mode | 9,928,587 | 12,923,129 |
| Compaction (text mode / sent) | 1.000 | 1.209 |
| Image tokens | 0 | 3,912,732 |
| Cache hits | 9,478,272 (95.5%) | 9,303,936 (87.0%) |
| Format errors / replies at the 16,384 cap | 0 / 0 | 0 / 0 |
| Wall time per instance, median | 209 s | 252 s |
| Grading sandbox time | 170 s | 180 s |

Per instance (resolved / calls / completion tokens / peak prompt; L1 also its compaction):

| Instance | L0 | L1 k = 3 |
|---|---|---|
| django__django-11119 | yes / 34 / 6,071 / 21,063 | yes / 37 / 6,535 / 22,285 / 1.245 |
| django__django-11603 | yes / 32 / 9,273 / 22,322 | yes / 27 / 10,690 / 21,537 / 1.162 |
| django__django-11848 | no / 35 / 15,458 / 33,918 | no / 37 / 17,125 / 26,445 / 1.172 |
| django__django-13279 | yes / 36 / 12,495 / 31,918 | yes / 49 / 17,373 / 37,815 / 1.182 |
| django__django-13363 | yes / 35 / 9,487 / 27,744 | yes / 26 / 12,819 / 25,813 / 1.176 |
| django__django-13786 | yes / 35 / 8,871 / 30,853 | yes / 46 / 16,973 / 34,515 / 1.181 |
| django__django-13925 | yes / 52 / 17,365 / 41,899 | **no, ContextOverflow** / 83 / 33,479 / 64,648 / 1.201 |
| django__django-15851 | yes / 31 / 9,727 / 27,461 | yes / 30 / 6,528 / 17,288 / 1.228 |
| django__django-16429 | yes / 25 / 5,887 / 14,251 | yes / 27 / 6,068 / 13,549 / 1.180 |
| django__django-16493 | yes / 33 / 10,108 / 27,437 | yes / 36 / 9,438 / 20,726 / 1.208 |
| django__django-16801 | yes / 53 / 15,522 / 38,355 | yes / 47 / 11,379 / 26,591 / 1.224 |
| pytest-dev__pytest-7982 | yes / 69 / 19,353 / 49,249 | yes / 74 / 13,057 / 31,181 / 1.251 |
| scikit-learn__scikit-learn-14141 | yes / 15 / 3,887 / 10,616 | yes / 17 / 6,406 / 12,067 / 1.115 |
| scikit-learn__scikit-learn-14710 | yes / 25 / 8,990 / 28,226 | yes / 41 / 11,971 / 29,702 / 1.305 |
| scikit-learn__scikit-learn-15100 | yes / 24 / 5,323 / 13,855 | yes / 18 / 7,409 / 13,399 / 1.118 |

**The one difference:** `django__django-13925` at L1 spent most of its 89 tool calls getting a standalone reproduction script to run (`repro4.py` … `repro9.py`, app-registry setup) and ran out of the 65,536-token context; at L0 it submitted in 52 calls. No file was re-read in a loop. Nothing in it points at misread images, but one instance can't separate that from sampling noise (temperature 1.0). The unresolved instance is the same in both (`django__django-11848`, also unresolved in seed 1).

**Line numbers:** across both runs, one `sed -i` edit was addressed by line number (L1: inserting at line 1 of a repro script, harmless). No sign that the relative row numbers misled edits, but the agent rarely edits by line number at all. L1 used `sed -n` 124 times against 82 at L0, and its thinking says "re-read" 9 times against 4: it reads files again somewhat more.

### Agent run: L1 with k = 0 (every observation rendered, the latest included), easy15, free, seed 2

Asked for because k = 0 would let SFT train a trajectory as one row (every observation has one form throughout). Config `ladder-l1k0-free`: as `ladder-l1k3-free` with `recent_turns: 0`; the note starts "Tool outputs may be shown…" instead of "Older tool outputs…". Same setup, run after the two above.

| | L0 | L1 k = 3 | L1 k = 0 |
|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | 13 / 15 |
| ContextOverflow | 0 | 1 | 2 (`django__django-13279`, `django__django-13925`) |
| Model calls | 534 | 595 | 921 |
| Completion tokens | 157,817 | 187,250 | 298,159 |
| Prompt tokens sent | 9,928,587 | 10,693,223 | 21,435,751 |
| Same histories in text mode | 9,928,587 | 12,923,129 | 26,475,816 |
| Compaction | 1.000 | 1.209 | 1.235 |
| Wall time per instance, median | 209 s | 252 s | 445 s |
| `.replace(`/`sed -i` commands | 22 | 23 | 28 |
| … whose output says the pattern was not found | 0 | 0 | 6 |

k = 0 resolved `django__django-11848`, which L0, k = 3 and seed 1 did not, and lost `django__django-13279` and `django__django-13925` to context overflow. It took more calls than L0 on all 15 instances (e.g. `django__django-13363`: 80 vs 35 at L0, `django__django-11603`: 65 vs 32).

**What goes wrong at k = 0:** exact strings copied from the latest output, now an image, don't match the file. Six edits failed with "pattern not found" (e.g. `django__django-13786`: `AssertionError: pattern not found exactly once: 0` on a multi-line `old = """…"""` block), none at L0 or k = 3. The agent compensates with more calls: Python heredocs/`-c` 200 vs 66 at L0, `sed -n` 182 vs 82, `head`/`tail` 393 vs 256, and smaller outputs (median observation 568 characters vs 613, p90 2,580 vs 3,262). This is Phase 1's rule ("never render the region the model is about to edit") showing up in agent runs. Score held on these easy instances, but cost doubled (prompt tokens 2.16× L0) and overflows doubled; on longer instances this would cost more resolves.

(A first count of "failed edits" that also counted any non-zero exit after an edit gave 12 of 24 at k = 0 and 2–3 at L0/k = 3; most of those were scripts failing after a successful edit, so the "pattern not found" count above is the one to use.)

### Agent runs: denser layouts at k = 3, easy15, free, seed 2

Configs `ladder-l1k3-pi10-free` (render config `plainindent-dejavu-10px-ls100-c40-v0`) and `ladder-l1k3-hp10w30-free` (`halfpacked-dejavu-10px-w30-bracket-c40-v0`: packed, DejaVu 10 px, line spacing 1.0, margin 4, `column_chars: 30`, `gutter_px: 14`, `line_starts_row: true`, `marker: bracket`, 40 px cells, `max_cells: 4096`, `max_width_px: 1800`), otherwise as `ladder-l1k3-free`. The half-packed run's system note is `NOTE_HALFPACKED` in `ladder_model.py`:

```
Older tool outputs may be shown as images instead of text. Each output line is written as `[N:K]text`: N numbers the lines of that output from 1 (it is not a line number in any file), K is how many spaces the line is indented by, and text is the line without that indentation. A new line starts only at a `[N:K]` marker; a row that does not start with one continues the line above, joined with nothing added. The image has columns separated by thin vertical lines: read a column top to bottom, then the next column.
```

Run in parallel, each graded right after. Offline estimates at k = 3 on easy15 (all calls): 1.417× and 1.543×.

| | L0 | k = 3, 12 px plainindent | k = 3, 10 px plainindent ls 1.0 | k = 3, 10 px half-packed w30 | k = 0, 12 px plainindent |
|---|---|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | 14 / 15 | 14 / 15 | 13 / 15 |
| ContextOverflow | 0 | 1 | 0 | 0 | 2 |
| Compaction (matched states) | 1.000 | 1.209 | 1.441 | 1.606 | 1.235 |
| Model calls | 534 | 595 | 636 | 710 | 921 |
| Completion tokens | 157,817 | 187,250 | 198,584 | 212,037 | 298,159 |
| Prompt tokens sent | 9,928,587 | 10,693,223 | 10,586,422 | 11,229,834 | 21,435,751 |
| Same histories in text mode | 9,928,587 | 12,923,129 | 15,254,074 | 18,035,949 | 26,475,816 |
| Edits with "pattern not found" (of `.replace(`/`sed -i` commands) | 0 / 22 | 0 / 23 | 0 / 21 | 0 / 27 | 6 / 28 |
| `sed -n` commands | 82 | 124 | 147 | 179 | 182 |
| Python heredoc / `-c` commands | 66 | 60 | 59 | 86 | 200 |
| Wall time per instance, median | 209 s | 252 s | 208 s | 248 s | 445 s |

Per instance: both denser runs resolved `django__django-11848` (L0 and 12 px k = 3 did not) and missed `django__django-13925` (L0 resolved it; both submitted a patch that fails its tests). `django__django-13925` is unresolved in all four rendered runs; `django__django-11848` is resolved by three of the four rendered runs and by neither text run (L0 here, seed 1).

### Agent run: full packed 10 px at k = 3, easy15, free, seed 2

Config `ladder-l1k3-pk10w60-free`, render config `packed-dejavu-10px-w60-bracket-c40-v0` (packed, DejaVu 10 px, line spacing 1.0, margin 4, `column_chars: 60`, `gutter_px: 14`, `line_starts_row: false`, `marker: bracket`, 40 px cells, `max_cells: 4096`, `max_width_px: 1800`). Offline estimate at k = 3 on easy15: 1.630×. System note `NOTE_PACKED` in `ladder_model.py`:

```
Older tool outputs may be shown as images instead of text, in a packed format. Each output line is written as `[N:K]text`: N numbers the lines of that output from 1 (it is not a line number in any file), K is how many spaces the line is indented by, and text is the line without that indentation. Lines follow each other without line breaks; a new line starts only at a `[N:K]` marker. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. The image has columns separated by thin vertical lines: read a column top to bottom, then the next column.
```

| | L0 | half-packed 10 px w30, k = 3 | full packed 10 px w60, k = 3 |
|---|---|---|---|
| Resolved | 14 / 15 | 14 / 15 | 13 / 15 |
| ContextOverflow | 0 | 0 | 0 |
| Compaction (matched states) | 1.000 | 1.606 | 1.785 |
| Model calls | 534 | 710 | 689 |
| Completion tokens | 157,817 | 212,037 | 179,393 |
| Prompt tokens sent | 9,928,587 | 11,229,834 | 9,134,711 |
| Same histories in text mode | 9,928,587 | 18,035,949 | 16,308,413 |
| Image tokens | 0 | 2,283,020 | 1,714,915 |
| Cache hits | 9,478,272 (95.5%) | 9,661,056 (86.0%) | 7,664,000 (83.9%) |
| Edits with "pattern not found" | 0 / 22 | 0 / 27 | 0 / 26 |
| `sed -n` commands | 82 | 179 | 185 |
| Wall time per instance, median | 209 s | 248 s | 218 s |

Unresolved: `django__django-11848` (also unresolved at L0 and in seed 1) and `django__django-13925` (unresolved in every rendered run, 5 of 5). Full packed is the first configuration that sent fewer prompt tokens in total than L0 (0.92×), with 14% more completion tokens.

### Smaller fonts and the ceiling of rendering observations (offline, easy15, every 5th call)

Full packed `[N:K]` at k = 3 (`--set font_size_px`, `column_chars`): 10 px w60 1.632 (peak median 1.659); 9 px w60 1.698, w80 1.687; 8 px w60 1.730, w80 1.719. With a 4 px font and 200 characters per column, which makes the rendered observations nearly free (not readable; an upper bound only): k = 3 1.855, k = 0 2.117. Rendering observations alone can't go much past about 1.9× at k = 3: the rest of the context is kept thinking, tool calls, the system prompt, the issue and the last 3 turns' outputs. (The agent run of 10 px full packed measured 1.785× because its own trajectories re-read more, so they hold more observation text.)

### L3 offline: whole old turns rendered (`compaction.py --level L3`)

`prepare_l3` in `ladder_model.py`: every assistant turn older than the last k (its reasoning, message, tool calls, their outputs, any environment message such as a format error) becomes one user message; the system prompt, the issue and the last k turns stay native. The user message is text labels plus pieces: `Earlier turn {n}:` then `Your reasoning:` / `Your message:` / `Your bash call:` / `Its output:` (with the observation's tags and return code as text) / `Message from the environment:`, each piece rendered with the packed layout and kept as text if the renderer refuses it or its pages cost at least its text tokens. Each old turn is rendered once (cached by its number and content). System note (`note_l3`, with k filled in):

```
Earlier turns of this conversation (your reasoning, your commands and their outputs) are shown as images in user messages, each starting with a label such as "Earlier turn 4:"; the last 3 turns stay as normal messages. The images use a packed format. Each line is written as `[N:K]text`: N numbers the lines of that piece of text from 1 (it is not a line number in any file), K is how many spaces the line is indented by, and text is the line without that indentation. Lines follow each other without line breaks; a new line starts only at a `[N:K]` marker. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. The image has columns separated by thin vertical lines: read a column top to bottom, then the next column.
```

L3 k = 3 with `packed-dejavu-10px-w60-bracket-c40-v0`, easy15, all calls: **2.175×** prompt-weighted (7,912,149 / 3,637,117), median of per-instance peak ratios 2.477, slowest prompt build 0.24 s. For comparison, L1 k = 3 with the same layout: 1.630× (every 5th call), and the ceiling of rendering observations alone at k = 3 is about 1.86×.

### Agent run: L3 k = 3, full packed 10 px, easy15, free, seed 2

Config `ladder-l3k3-pk10w60-free` (as `ladder-l1k3-pk10w60-free` with `level: L3`).

| | L0 | L1 k = 3, full packed 10 px | L3 k = 3, full packed 10 px |
|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | 12 / 15 |
| Submitted / ContextOverflow | 15 / 0 | 15 / 0 | 12 / 3 |
| Compaction (matched states) | 1.000 | 1.785 | 3.291 |
| Model calls | 534 | 689 | 1,392 |
| Completion tokens | 157,817 | 179,393 | 389,497 |
| Prompt tokens sent | 9,928,587 | 9,134,711 | 32,392,348 |
| Same histories in text mode | 9,928,587 | 16,308,413 | 106,598,185 |
| Image tokens | 0 | 1,714,915 | 18,316,943 |
| Edits with "pattern not found" | 0 / 22 | 0 / 26 | 0 / 16 |
| `sed -n` commands | 82 | 185 | 708 |
| Wall time per instance, median | 209 s | 218 s | 412 s |

All 12 submitted patches resolve; the 3 misses are context overflows after 195, 218 and 232 calls (`django__django-13279`, `django__django-13925`, `scikit-learn__scikit-learn-14710`). `django__django-11848` resolved again (unresolved in both text runs).

**What goes wrong:** the agent stops relying on its own past work once it is an image. `scikit-learn__scikit-learn-14710`: 232 commands, 191 distinct, the same `sed -n '83,180p' …gradient_boosting.py` 6 times and two other ranges 6 and 5 times, with its reasoning restarting the same plan ("Now let me look at the classifier's `predict` method and `score` method", turn 200); the same instance at L1 full packed took 54 commands, all distinct. `django__django-16493`: 159 commands vs 60 at L1. This matches the Phase 2 pilot with past thinking dropped (it re-derived and looped). Compaction at matched states is 3.29×, but the run sent 3.3× L0's prompt tokens and 2.5× its completion tokens.

### Agent run: L1 full packed 10 px w60 at k = 0, easy15, free, seed 2

Asked for because k = 0 gives one SFT row per trajectory. Config `ladder-l1k0-pk10w60-free`: as `ladder-l1k3-pk10w60-free` with `recent_turns: 0`; the note is `NOTE_PACKED` with "Older tool outputs" replaced by "Tool outputs". Offline estimate (easy15, k = 0, every 5th call): 1.796×.

| | L0 | L1 full packed k = 3 | L1 plainindent 12 px k = 0 | L1 full packed k = 0 |
|---|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | 13 / 15 | **5 / 15** |
| Submitted / ContextOverflow / LimitsExceeded (250 steps) | 15 / 0 / 0 | 15 / 0 / 0 | 13 / 2 / 0 | 5 / 8 / 2 |
| Compaction (matched states) | 1.000 | 1.785 | 1.235 | 1.467 |
| Model calls | 534 | 689 | 921 | 2,710 |
| Completion tokens | 157,817 | 179,393 | 298,159 | 639,024 |
| Prompt tokens sent | 9,928,587 | 9,134,711 | 21,435,751 | 88,248,058 |
| Image tokens | 0 | 1,714,915 | 7,965,275 | 11,294,740 |
| `sed -n` commands | 82 | 185 | 182 | 762 |
| Commands starting with `grep` | 39 | 78 | 103 | 304 |
| Outputs containing `[Pp]attern not found` | 0 | 0 | 5 | 0 |
| Turns whose reasoning matches `truncat\|\bcut off\b\|getting cut\|garbled` (instances) | 5 (4) | 10 (7) | 39 (10) | **351 (15)** |
| Wall time per instance, median | 209 s | 218 s | 445 s | 1,008 s |

All 5 submissions resolve (`django__django-16429`, `django__django-16801`, `pytest-dev__pytest-7982`, `scikit-learn__scikit-learn-14141`, `scikit-learn__scikit-learn-15100`), each with 98–204 calls vs 15–69 at L0. Modal: sandboxes $0.79 estimated from wall time, grading $0.01 (not from a bill); Tinker $0. (The count script here uses only `[Pp]attern not found`; it finds 5 at plainindent k = 0 where the earlier section's count gave 6.)

**What goes wrong:** the model doesn't recognise a full-packed page as the whole output. Pages are 60 characters wide and lines flow into each other, so every line longer than the row breaks wherever the row ends. At k = 3 the model only looks back at such pages and reads every new output as text. At k = 0 everything it just asked for comes back like this. `django__django-11119` (250 steps, unresolved): after `sed -n '150,156p' django/template/engine.py` the page reads `[1:8]"""[2:8]Render the template specified by template_nam` / `e with the given context.[3:8]For use in…`, and a one-line `sed -n '149p'` (56 characters) is still rendered, as `[1:4]def render_to_string(self, template_name, context=None)` / `:` (it costs fewer tokens than the text, so the break-even rule renders it). The reasoning: "The output is being truncated due to line length", "The output is still getting cut (~200 chars per output). Let me print even fewer lines at a time, or print each line individually", and later "garbled. This is going to be painful." It then reads files line by line and with `print(repr(lines[158]))`. Edits never fail; the agent just never trusts what it read. Compaction at matched states (1.467×) is below the offline 1.796× because the histories fill up with tiny outputs that compress poorly.

The images: `out/k0pk-a30-0.png`, `out/k0pk-a31-0.png` (re-rendered from the trajectory with `render_observation`, packed-dejavu-10px-w60-bracket-c40-v0).

### Agent run: L1 half-packed 10 px w30 at k = 0, easy15, free, seed 2

Asked for to tell whether the full-packed collapse came from lines starting mid-row (half-packed starts every line on a new row) or from wrapping itself. Config `ladder-l1k0-hp10w30-free`: as `ladder-l1k3-hp10w30-free` with `recent_turns: 0`; the note is `NOTE_HALFPACKED` with "Older tool outputs" replaced by "Tool outputs".

Offline first (`compaction.py --subset easy15 --recent-turns 0 --every 5`, half-packed 10 px, by `column_chars`), together with the share of output lines in the seed-1 easy15 trajectories longer than the column (`len('[N:K]') + len(line) - K > column_chars`, 15,669 lines):

| Columns | 30 | 40 | 60 | 80 | 120 | plainindent 10 px ls 1.0 |
|---|---|---|---|---|---|---|
| Compaction at k = 0 | 1.675 | 1.657 | 1.588 | 1.530 | 1.374 | 1.507 |
| Output lines that wrap | 57.9% | 45.4% | 24.6% | 8.1% | 1.0% | 0 (a too-wide line keeps its block as text) |

Half-packed is only clearly denser than plainindent where it wraps most lines, so w30 was the one run.

| | L0 | half-packed k = 3 | full packed k = 0 | half-packed k = 0 |
|---|---|---|---|---|
| Resolved | 14 / 15 | 14 / 15 | 5 / 15 | **2 / 15** |
| Submitted / ContextOverflow / LimitsExceeded | 15 / 0 / 0 | 15 / 0 / 0 | 5 / 8 / 2 | 2 / 13 / 0 |
| Compaction (matched states) | 1.000 | 1.606 | 1.467 | 1.490 |
| Model calls | 534 | 710 | 2,710 | 2,039 |
| Completion tokens | 157,817 | 212,037 | 639,024 | 638,801 |
| Prompt tokens sent | 9,928,587 | 11,229,834 | 88,248,058 | 67,202,426 |
| Image tokens | 0 | 2,283,020 | 11,294,740 | 11,347,905 |
| `sed -n` commands | 82 | 179 | 762 | 464 |
| Outputs containing `[Pp]attern not found` | 0 | 0 | 0 | 0 |
| Turns whose reasoning says truncated / cut off / garbled (instances) | 5 (4) | 5 (4) | 351 (15) | **335 (15)** |
| Wall time per instance, median | 209 s | 248 s | 1,008 s | 829 s |

Resolved: `scikit-learn__scikit-learn-14141`, `scikit-learn__scikit-learn-15100` (76 and 75 calls vs 15 and 24 at L0). Modal: sandboxes $0.65, grading $0.00, both estimated from wall time, not from a bill; Tinker $0.

**Same failure as full packed:** `django__django-16801`: "The listing is truncated and wrapped oddly", "the first grep … seems truncated", then "let me stop obsessing. I have enough understanding of the design. The exact code, from modern-Django-like structure, is:" and it writes the class from memory. Starting each line on a new row doesn't help; a wrapped row reads as a cut-off line. Fewer calls than full packed only because the context fills sooner (13 overflows).

### Agent run: L1 plainindent 10 px ls 1.0 at k = 0, easy15, free, seed 2

The densest layout that never wraps (offline 1.507× at k = 0 on easy15). Config `ladder-l1k0-pi10-free`: as `ladder-l1k3-pi10-free` with `recent_turns: 0`; note `NOTE_ALL`.

| | L0 | plainindent 10 px k = 3 | plainindent 12 px k = 0 | **plainindent 10 px k = 0** |
|---|---|---|---|---|
| Resolved | 14 / 15 | 14 / 15 | 13 / 15 | **10 / 15** |
| Submitted / ContextOverflow | 15 / 0 | 15 / 0 | 13 / 2 | 10 / 5 |
| Compaction (matched states) | 1.000 | 1.441 | 1.235 | 1.476 |
| Model calls | 534 | 636 | 921 | 1,409 |
| Completion tokens | 157,817 | 198,584 | 298,159 | 449,360 |
| Prompt tokens sent | 9,928,587 | 10,586,422 | 21,435,751 | 38,563,391 |
| `sed -n` commands | 82 | 147 | 182 | 301 |
| Outputs containing `[Pp]attern not found` | 0 | 0 | 5 | 3 |
| Turns whose reasoning says truncated / cut off / garbled (instances) | 5 (4) | 14 (7) | 39 (10) | 126 (14) |
| Wall time per instance, median | 209 s | 208 s | 445 s | 661 s |

All 10 submissions resolve; the 5 misses are context overflows (`django__django-11848`, `-13279`, `-13925`, `-15851`, `pytest-dev__pytest-7982`). Without wrapping the model still distrusts what it reads at 10 px: "The output is interleaved oddly. It seems the tool output rendering is truncating/wrapping" (`django__django-11119`), "where's the `distinct=True`? Maybe the grep output truncated" (`django__django-11603`). Modal: sandboxes $0.49, grading $0.03 (wall time, not from a bill).

### Agent run: Inkling-2-Small at L3 k = 3, full packed 10 px, with the reuse note, easy15, Tinker paid, seed 2

Asked for to see whether Inkling-2-Small could serve as a teacher for L3: does it use its rendered past instead of re-reading? Config `ladder-l3k3-pk10w60-reuse-small`: as `ladder-l3k3-pk10w60-free` with `model: thinkingmachines/Inkling-2-Small` (paid; no free variant), `reuse_note: true`, and prices $0.30 prefill / $0.03 cached / $1.00 sampled per 1M tokens (Tinker's models and pricing page, checked 2026-12-07).

- **Same processor:** Small's `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `tiktoken/tokenizer.model` and `chat_template.jinja` are byte-identical to Mini's at our pinned revision; `processor_config.json` differs in bytes but every key has the same value. So `template_model_input` and the token counts are valid for Small unchanged.
- **Context capped at 65,536** (`CONTEXT_TOKENS.setdefault(SMALL_MODEL, 65_536)` in `ladder_model.py`): Small's paid ID samples up to 1M; the cap makes it overflow where the free Mini does.
- **`REUSE_NOTE`**, appended to L3's system note: "What those images show is complete and accurate, the same as when you first saw it: rely on it instead of looking again. Do not re-run a command or re-read a file to see something an earlier turn already shows; read a file again only to copy the exact lines you are about to edit."

| | Mini L0 (text) | Mini L3 k = 3 | **Small L3 k = 3 + note** |
|---|---|---|---|
| Resolved | 14 / 15 | 12 / 15 | **13 / 15** |
| Submitted / ContextOverflow | 15 / 0 | 12 / 3 | 15 / 0 |
| Compaction (matched states) | 1.000 | 3.291 | 2.486 |
| Model calls | 534 | 1,392 | 676 |
| Completion tokens | 157,817 | 389,497 | 223,353 |
| Prompt tokens sent | 9,928,587 | 32,392,348 | 7,350,832 |
| Same histories in text mode | 9,928,587 | 106,598,185 | 18,272,650 |
| Image tokens | 0 | 18,316,943 | 2,907,722 |
| Cached prompt tokens | 9,478,272 | 28,135,168 | 5,595,008 |
| `sed -n` commands | 82 | 708 | 223 |
| Repeated commands (same string again) | 16 | 82 | 17 |
| Turns whose reasoning says truncated / cut off / garbled (instances) | 5 (4) | 35 (12) | 16 (6) |
| Wall time per instance, median | 209 s | 412 s | 225 s |

Misses: `django__django-11848` (Mini L0 misses it too) and `django__django-13925` (missed by every rendered run). Tinker: $0.92 estimated from the recorded tokens at the listed prices (not from a bill); Modal: sandboxes $0.25, grading $0.03 (wall time, not from a bill).

Compaction at matched states is lower than Mini's L3 (2.49× vs 3.29×) because the trajectories are shorter: less old history to render per call. In total the run sent 0.74× the prompt tokens of Mini's text-mode L0 run.

**Confounded:** this changes two things at once (model and note). Mini with the note (`ladder-l3k3-pk10w60-reuse-free`, free) separates them, and Small in text mode (L0) is not measured, so how much of the gap is Small being a stronger agent in general is unknown.

### Where Small L3 k = 3's prompt tokens go, and what adaptive page shapes would save (offline, $0)

`token_breakdown.py ladder-l3k3-pk10w60-reuse-small-s2 --reuse-note` rebuilds all 676 prompts from the run's text trajectories (each equals its recorded prompt tokens) and attributes them. Native parts and the old-turn block are exact prompt-length differences; inside the old turns, images are exact (`image_cost` per page) and text pieces are tokenized one by one, the remainder being labels and template formatting.

| Part | All calls (7,350,832 tokens) | Each instance's largest call (220,446 tokens in total) |
|---|---|---|
| Images (old turns) | 41.5% | 41.8% |
| Native: last 3 turns | 21.5% | 22.5% |
| Native: issue | 14.6% | 10.4% |
| Old turns: labels and template formatting | 7.3% | 8.1% |
| Old turns, text: unrenderable, contains `[N:K]` | 6.1% | 7.6% |
| Old turns, text: output wrapper (tags, return code, warnings) | 5.1% | 5.5% |
| Native: system prompt, note, tool spec | 3.5% | 2.6% |
| Old turns, text: unrenderable, tab | 0.2% | 1.0% |
| Old turns, text: below break-even | 0.2% | 0.2% |
| Old turns, text: unrenderable, glyph or other | 0.1% | 0.4% |

The `[N:K]` pieces are mostly Small's own reasoning: it copies markers from the pages into its thinking (`[106:0]:class Count(Aggregate):[107:4]…`, 17 reasoning pieces), and Python slices such as `SECRET_KEY[10:93]` match the pattern too. The packed renderer refuses any piece containing one, so these long pieces stay text.

`adaptive.py` (same run, every rendered old-turn piece weighted by the calls it was in, layouts computed without drawing; it reproduces the run's 3,050,711 image tokens exactly at fixed width): choosing the column width per piece from 30–120 characters cuts image tokens to 0.881× (2,688,261), prompt tokens to 6,988,382, compaction 2.486 → **2.615**. Choosing the column count per page for fewest cells instead of fewest columns adds nothing (0.978× alone, 0.881× together with width).

### Agent run: Inkling-2-Small at L3 k = 1, full packed 10 px, with the reuse note, easy15, Tinker paid, seed 2

Config `ladder-l3k1-pk10w60-reuse-small`: as `ladder-l3k3-pk10w60-reuse-small` with `recent_turns: 1` (the L3 note now says "the last turn stays as a normal message" for k = 1).

| | Mini L0 (text) | Small L3 k = 3 + note | **Small L3 k = 1 + note** |
|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | **14 / 15** |
| Submitted / ContextOverflow | 15 / 0 | 15 / 0 | 15 / 0 |
| Compaction (matched states, prompt-weighted) | 1.000 | 2.486 | 2.627 |
| Model calls | 534 | 676 | 852 |
| Completion tokens | 157,817 | 223,353 | 275,654 |
| Prompt tokens sent | 9,928,587 | 7,350,832 | 9,526,297 |
| Mean context per call | 18,593 | 10,874 | 11,181 |
| Peak context, median over instances | 27,744 | 11,809 | 13,124 |
| Peak context, largest | 49,249 | 32,800 | 47,283 |
| Mini L0 peak / this run's peak, per-instance median (range) | 1 | 2.348 (0.77–6.01) | 1.631 (1.04–4.05) |
| This run's peak as text / as rendered, per-instance median | 1 | 2.367 | 2.484 |
| Instances peaking above 19,155 (H200 row limit) | | 5 | 5 |
| `sed -n` commands | 82 | 223 | 299 |
| Turns whose reasoning says truncated / cut off / garbled (instances) | 5 (4) | 16 (6) | 24 (10) |
| Wall time per instance, median | 209 s | 225 s | 287 s |
| Tinker (recorded tokens × listed prices, not a bill) | $0 | $0.92 | $0.81 |

Only miss: `django__django-11848` (Mini L0 misses it too); `django__django-13925` resolved. Modal: sandboxes $0.31, grading $0.03 (wall time, not from a bill).

k = 1 renders more of each prompt (2.48× vs 2.37× at the peak), but its trajectories are longer (852 calls vs 676), so the end-to-end peak reduction against Mini L0 is smaller: per-instance median 1.63× vs 2.35×. The ratio of the two medians (27,744 / 13,124 = 2.11) overstates it, because the instances that peak highest differ between runs. Every instance peaks below its Mini L0 peak (lowest ratio 1.04).

### Agent runs: Inkling-2-Small at L1 k = 0 with the L1 reuse note, plainindent 10 px and full packed 10 px, easy15, Tinker paid, seed 2

Asked for to see whether a teacher can produce k = 0 trajectories (one SFT row per trajectory). Configs `ladder-l1k0-pi10-reuse-small` and `ladder-l1k0-pk10w60-reuse-small`: as the Mini k = 0 configs with Small (paid, context capped at 65,536) and `reuse_note: true`. At L1 the note is `REUSE_NOTE_L1`, worded for the k = 0 failure (L3's "the same as when you first saw it" doesn't fit a first view):

> Each image shows the complete output of its command, exactly as printed: the display never truncates or cuts off anything. Rely on it instead of looking again. Do not re-run a command or re-read a file to see its output again; read a file again only to copy the exact lines you are about to edit.

For packed layouts it adds: "A row that ends in the middle of a word or line is not cut off: the line continues at the start of the next row."

| | Mini L0 | Mini plainindent k = 0 | **Small plainindent k = 0 + note** | Mini full packed k = 0 | **Small full packed k = 0 + note** |
|---|---|---|---|---|---|
| Resolved | 14 / 15 | 10 / 15 | **13 / 15** | 5 / 15 | **12 / 15** |
| Submitted / ContextOverflow / LimitsExceeded | 15 / 0 / 0 | 10 / 5 / 0 | 13 / 2 / 0 | 5 / 8 / 2 | 13 / 2 / 0 |
| Compaction (matched states) | 1.000 | 1.476 | 1.492 | 1.467 | 1.739 |
| Model calls | 534 | 1,409 | 946 | 2,710 | 1,523 |
| Completion tokens | 157,817 | 449,360 | 255,660 | 639,024 | 328,033 |
| Prompt tokens sent | 9,928,587 | 38,563,391 | 20,444,154 | 88,248,058 | 34,551,149 |
| Image tokens | 0 | 11,636,492 | 6,926,090 | 11,294,740 | 6,709,250 |
| `sed -n` commands | 82 | 301 | 224 | 762 | 272 |
| Turns whose reasoning says truncated / cut off / garbled (instances) | 5 (4) | 126 (14) | 23 (11) | 351 (15) | 83 (15) |
| Wall time per instance, median | 209 s | 661 s | 271 s | 1,008 s | 525 s |
| Tinker (recorded tokens × listed prices, not a bill) | $0 | $0 | $1.00 | $0 | $1.53 |

Misses: plainindent `django__django-11603` and `pytest-dev__pytest-7982` (both context overflows); full packed `django__django-13279` and `pytest-dev__pytest-7982` (overflows) and `django__django-11848` (submitted, unresolved; Mini L0 misses it too). Both runs resolve `django__django-13925`, which every Mini rendered run missed. Modal: sandboxes $0.36 and $0.49, grading $0.03 each (wall time, not from a bill).

Small with the note still re-reads more than text mode (946 and 1,523 calls vs 534; prompt tokens sent 2.06× and 3.48× Mini L0), and full packed still draws 83 "truncated" turns, but it doesn't spiral: no step-limit hits, and the misreads end in a submission. Same confound as the L3 run: model and note changed together.

### Why `django__django-13925` fails in every rendered run

Both text runs (seed 1 and L0 here) resolve it; all 5 rendered runs miss it (k = 3 12 px and k = 0: out of context; 10 px plainindent, half-packed, full packed: a submitted patch). The three submitted patches each fail `test_auto_created_inherited_pk` (`check_framework.test_model_checks.ModelDefaultAutoFieldTests`); full packed also breaks one PASS_TO_PASS test. They implement other ideas (walk the ancestors and skip the warning if one defines its key manually; or check the ancestor's key instead of the parent link), which still warn for a child that inherits an auto-created key.

Both text runs instead wrote the upstream fix verbatim from memory ("The actual Django fix (in 4.1) is: …", L0 turn 25; "The upstream fix (Django 3.2) is: …", seed 1 turn 22): skip keys that are parent links, `# Inherited PKs are checked in parents models.` The rendered runs tried to recall it too (full packed turn 13: "Let me recall Django 3.2's fix…", half-packed turn 32: "Since I can't access the internet, let me reason it out") but reproduced the unfixed check or a different one, then designed their own fix. So this loss is a failure to recall a memorized upstream patch, not a misread page: 2 of 2 text runs recalled it, 0 of 5 rendered runs did. One instance can't say whether rendering weakens verbatim recall of memorized code in general; if it does, part of the gap to text mode on SWE-bench Verified would be lost benchmark contamination rather than lost reading.

## Conclusion

- **Small L3 k = 1 with the note: 14/15 (as Mini L0), 2.63× at matched states, but longer trajectories (852 calls vs 676 at k = 3), so per-instance peak context is 1.63× below Mini L0's (k = 3: 2.35×, 13/15).**
- **Inkling-2-Small with the L1 note keeps k = 0 working where Mini collapsed: plainindent 10 px 13/15 (Mini 10/15) at 1.49×, full packed 10 px 12/15 (Mini 5/15) at 1.74×.** Small can generate one-row-per-trajectory data at k = 0; the cost is still about 1.8–2.9× L0's calls. The note's own effect on Mini is not measured.
- **Inkling-2-Small at L3 with a "rely on the images" note works: 13/15, no overflows, 676 calls (Mini at L3: 1,392; Mini L0: 534), `sed -n` 223 (708; 82), and 0.74× the prompt tokens Mini L0 sent.** A candidate L3 teacher. Not yet separated from the note's own effect (Mini + note pending) or from Small being a stronger agent in text mode (Small L0 not run).
- **Full packed at k = 0 collapses zero-shot: 5/15, 8 context overflows, 2,710 calls (5.1× L0).** The model reads rows that wrap mid-line as truncated output (351 turns across all 15 instances say so) and narrows its reads down to single lines. Full packed works at k = 3 only because the output the model is acting on stays text. Plainindent at k = 0 (no wrapping) held 13/15, at 1.7× L0's calls. Half-packed 10 px w30 at k = 0 (14/15 at k = 3) collapses the same way: 2/15, 13 overflows, 335 turns saying truncated. **Zero-shot, any layout that wraps lines fails at k = 0;** the only k = 0 run that held is plainindent (no wrapping, 13/15 at 12 px). For one row per trajectory before training, the candidates are layouts that never wrap a line, not denser ones. Plainindent 10 px ls 1.0 at k = 0 then got 10/15 (5 overflows, 1,409 calls): **zero-shot, k = 0 holds only at plainindent 12 px (13/15, 1.235×).**

- **L3 (whole old turns as images) compresses 3.29× and every submitted patch still resolves (12/12), but zero-shot the agent doesn't use its rendered past:** it re-reads and re-plans (1,392 calls vs 534, `sed -n` 708 vs 82) and 3 instances run out of context. That is a behaviour gap, not a reading gap (no failed edits), the kind SFT on the model's own text-mode trajectories (re-rendered) is meant to close: the targets never re-read what the context already holds.
- **Full packed 10 px (1.785×) still works zero-shot at k = 3:** 13/15, its two misses the instance L0 also missed and the one every rendered run misses, no failed edits, and fewer prompt tokens sent in total than L0. Phase 1's readback (packed content ≤ 0.38) badly understated agent performance.
- **Denser layouts read as well as the 12 px target in agent runs, zero-shot:** half-packed 10 px w30 (1.606× at matched states) and plainindent 10 px (1.441×) both resolved 14/15 like L0, with no failed edits. Phase 1's readback (half-packed 12 px content 0.680) understated this: the agent re-reads what it needs (`sed -n` 179 vs 82 at L0). Cost: +33% calls and +34% completion tokens for half-packed, so prompt tokens sent were still 1.13× L0.
- **L1 (k = 3) works zero-shot on easy instances:** 13/15 vs 14/15 at L0, the one loss an out-of-context instance with no visible reading failure. With n = 15 and one seed this only rules out a collapse, not a loss of a few points.
- **The compression is small: 1.21× at matched states** (offline estimate on all 100: L1 1.21×, L2 1.22×). It is paid for with about 19% more completion tokens and 11% more calls, so the total prompt tokens sent were higher than at L0 (10.69M vs 9.93M) and the cache-hit share fell (87.0% vs 95.5%). At this config, rendering observations does not reduce cost.
- **Next:** getting beyond about 1.2× needs more of the context rendered (kept thinking is about 30%) or a denser layout. Measure candidates offline first (`compaction.py`, $0), then run the best one on easy15 on free.
