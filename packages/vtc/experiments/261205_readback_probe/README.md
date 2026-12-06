# 261205 Readback probe (PLAN.md Phase 1)

## Question

Can the model read code from our renders well enough to copy it back verbatim, and what is the smallest font (so the highest compression) at which it still can? Then: does reading carry over to answering questions about the code?

The probe started on Muse Glimmer 30B. Inkling-2-Mini was added after stage B2 and turned out much better suited, so the project switched to it on 2026-12-06 (see Conclusion and PLAN.md). The stage sections below are in the order they were run. The setup in this section describes the Glimmer runs; each Inkling section states what differs.

Three stages, in order. The go/no-go (PLAN.md: usable readback above about 1.5×) applies to the best layout, not to stage A alone.

- **A. Plain layout, font sweep.** Line-per-line rendering of `cat -n` views. 2 fonts × 8 sizes, plus a text-only reference. A answers one question: **what is the smallest font Glimmer can still read?** Its compression is not the bar, because plain wastes most of the canvas (characters fill 81,727 of 184,200 character slots over the 30 views, 44%, counting indentation spaces). If no size is readable, not even 12–16 px, stop and rethink.
- **B. Packed layout** (line-break glyph, explicit indentation, multiple columns) at the smallest readable size from A and one size above, then logs. Packing removes the empty space at the same font size, so a size that compresses under 1.5× in plain can clear 1.5× packed. B also measures whether the packed format itself (`⏎`, indentation counts, columns) hurts readability.
- **C. Comprehension questions** on the chosen configuration: whole files, questions graded from the code's AST (run on Inkling only, after the switch). C2 varies line spacing and row shading to fix line-number errors.

## Setup

- **Code:** `src/` on top of git SHA `e2d3ae93`, uncommitted (dirty tree) for every run here. All results are exploratory. `src/` changes made during the experiment, each off by default so earlier configs render byte-identically:
  - `RenderConfig.marker` (stage B3): the packed-layout line marker.
  - `RenderConfig.row_shading` (stage C2): gray background on every other plain-layout row.

  Experiment code: `probe.py`, `score.py`, `inkling.py`, `compare.py` and `comprehension.py` in this directory.
- **After this experiment (2026-12-06)**, `src/vtc/render/tokens.py` switched from Glimmer to Inkling-2-Mini. `probe.py`'s Glimmer path (`--model glimmer`) now fails at its token checks (the new `count_prompt_tokens` takes an `effort` argument, and `image_cost` reports 40 px padding). Rerunning it needs the earlier `src`. The target render is promoted as `render_plainindent` with `configs/render/plainindent-dejavu-12px-ls125-c40-v0.yaml`, which reproduces this experiment's stage C2/C3 target pages byte for byte (checked on all 40 files). `src` counts 3 more tokens per image than this experiment did, so compression figures here are slightly higher than `src` would report. Each record stores the first 16 hex chars of their sha256.
- **Model and provider:** `meta/muse-glimmer-30b` on OpenRouter, pinned to DeepInfra bf16 (`provider: {order: [deepinfra/bf16], allow_fallbacks: false, require_parameters: true}`). Each record stores the provider that actually served it, and a record served by anyone else counts as failed.
- **Sampling:** temperature 1.0, top_p 0.95, top_k 64 (Glimmer's recommended settings, the same ones the agent will use). One sample per (snippet, condition). The seed is the first 8 hex digits of sha256(snippet id). `max_tokens` 4096.
- **Reasoning:** the system prompt is exactly `Reasoning strength: low.`. Glimmer's chat template sees "reasoning strength" in the system message and skips its own default line (`high`), so this works the same on any provider.
- **Token counts:** the local Glimmer processor (transformers 5.26.0, HF revision `1297fd7dfeac4598948a5d15886968435c81c2b7`). "Text tokens" are the `cat -n` view tokenized without special tokens. "Visual tokens" are the sum over pages of the processor's per-image cost, including the 2 marker tokens. Every request also stores the provider's reported `prompt_tokens` next to the local count of the full prompt; their difference is how provider-side resizing would show up.

### Snippets

From `some_repo/` (a private repo of ours, newer than Glimmer's training data): `*.py` under `src/`, `tests/` and `scripts/`, only files of at least 60 lines. `random.Random(261205)` shuffles the files. For each file it draws up to 20 (window, target) pairs and keeps the first one where:
- the 60-line window is all printable ASCII (no tabs),
- at least 40 of the 60 lines are non-blank,
- the 15-line target (a random offset inside the window) has at least 10 non-blank lines.

That gives 30 snippets, one per file, all from different files.

The view is `cat -n` with the tab expanded: `f'{lineno:>6}  {line}'`, numbered from the window's real position in the file. Gold is the 15 target lines without numbers.

### Prompts

Image conditions (the user message has the page image(s) first, then this text; with several pages, "The image shows" becomes "The N images show, in order,"):

```
The image shows lines {a}-{b} of a Python file in `cat -n` format: each line starts with its line number.

Copy lines {x}-{y} exactly as they appear, character for character, including all leading spaces. Leave out the line numbers. Do not fix, reformat or complete anything.

Reply with only those lines in a single ```text code block.
```

Text reference: the same instruction, with the view in a code block instead of an image:

````
Below are lines {a}-{b} of a Python file in `cat -n` format: each line starts with its line number.

```
{view}
```

Copy lines {x}-{y} exactly as they appear, ... (same as above)
````

### Rendering (stage A, `vtc.render.layouts.plain`, configs `plain-{font}-{size}px-v0`)

- Fonts: DejaVu Sans Mono 2.37 (`dejavu`) and JetBrains Mono Regular 2.304 (`jbmono`), pinned in `src/vtc/render/fonts/`. Nominal sizes 6, 7, 8, 9, 10, 12, 14, 16 px.
- Pillow BASIC layout, antialiasing on, black on white, grayscale PNG, 4 px margin, line pitch = ascent + descent.
- Canvas width fits the longest line. Width and height are rounded up to whole 28 px cells, so the processor doesn't resample (checked per page against the processor). Pages are capped at 4096 cells, and every snippet fits on one page.
- Pillow snaps glyphs to whole pixels, so nominal size is not the real axis: 6 and 7 px DejaVu both give a 4 px character width. The table below gives the real metrics.

### Scoring (`score.py`)

The answer is the first fenced block (the whole reply if there is none), compared with gold:
- `exact`: byte-exact (what `str_replace` needs).
- `exact_rstrip`: ignores trailing whitespace per line and trailing blank lines.
- `line_acc`: gold lines matched exactly, at the same position.
- `content_acc`: the same, ignoring leading whitespace.
- `indent_acc`: leading-space count matches.
- `char_acc`: 1 − Levenshtein / len(gold), floored at 0.

`report` rescores from the stored replies, so a scorer fix needs no rerun.

### Commands

```bash
cd packages/vtc/experiments/261205_readback_probe
uv run python probe.py snippets                       # writes out/snippets.json
uv run python probe.py preflight [--dry-run]           # 4 tiny requests: reported vs local prompt tokens
uv run python probe.py run --max-tasks N [--dry-run]   # stage A sweep, resumable (out/records/)
uv run python probe.py report                          # out/report.md
uv run python probe.py run --stage {a,b,b2,b3} --model {glimmer,inkling} --max-tasks N [--budget-x 2] [--dry-run]
uv run python probe.py run --stage b3 --model glimmer --budget-x 2 --reasoning high --max-tasks N --conditions ...
uv run python compare.py [--finished-only]             # Glimmer vs Inkling 1x vs 2x, out/compare*.md
uv run python comprehension.py questions               # stage C: out/qa_questions.json (134 questions)
uv run python comprehension.py run --max-tasks N [--conditions ids] [--dry-run]   # out/qa_records_inkling_x2/
uv run python comprehension.py report                  # out/qa_report.md
```

Environment in the Claude Code sandbox: `HF_HOME="$TMPDIR/hf"` (processor caches). `$TMPDIR` is wiped between sessions. To download the processors again, set `HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1` and, in Python before loading, `huggingface_hub.set_client_factory(lambda: httpx2.Client(event_hooks={'request': [huggingface_hub.utils._http.hf_request_event_hook]}, follow_redirects=True, timeout=None, verify=ssl.create_default_context()))`. The sandbox blocks the keychain-based TLS check. Tinker needs `TINKER_API_KEY` in the environment; without it the SDK reads `~/.tinker/credentials.json`, which the sandbox denies. For Tinker, also `SSL_CERT_FILE=/opt/homebrew/etc/openssl@3/cert.pem`; `inkling.py` then passes that bundle to the SDK's pyqwest transport, because the sandbox blocks the macOS keychain. Outside the sandbox neither is needed.

`--reasoning {low,medium,high}` (Glimmer only) sets the `Reasoning strength:` line and writes to its own records dir (`out/records_x2_rhigh/` for 2× and high).

`--budget-x K` multiplies `max_tokens` (4096, or 8192 for transcription) and writes to its own records dir (`out/records_inkling_x2/`), so the 1× records stay. `compare.py` rescores every stored reply with `score.py`, and its compression column is text tokens / (visual tokens + spec tokens), the spec being paid on every request.

### Stage B setup

Same snippets, model, provider, sampling and scoring as stage A. DejaVu Sans Mono only: stage A showed no font difference beyond noise, and DejaVu compresses more per nominal size. The text reference is stage A's, not rerun. 4 conditions × 30 snippets = 120 requests:

- **`plainindent-dejavu-{10,12}px-v0`**: the plain layout (render config `plain-dejavu-{10,12}px-v0`, unchanged), but each view row is `f'{n:>6}│{K}│{line.lstrip(" ")}'`, where K is the count of leading spaces. This isolates explicit indentation from packing.
- **`packed-dejavu-{10,12}px-v0`** (`vtc.render.layouts.packed`, `column_chars=100`, `gutter_px=14`, otherwise as stage A):
  - Each source line becomes `⏎N│K│text`, where text is the line without its leading spaces. The entries are joined into one stream and wrapped at 100 characters per row.
  - A row never breaks inside a marker and never next to a space, so a row break always means "join with nothing" and every space is drawn between two visible glyphs.
  - Columns are read top to bottom, left to right, with a 1 px gray rule between them. A page uses the fewest columns that keep it ≤ 1792 px on each side and ≤ 4096 cells, and pages split only between source lines.
  - Every 60-line snippet fits one single-column page: 616 px wide at 10 px, 728 px at 12 px. (A first version that chose columns to maximize page capacity gave 1 column at 10 px and 2 at 12 px, which would have confounded size with layout. It was replaced before any request.)
  - Both fonts were checked to have `⏎` (U+23CE) and `│` (U+2502), monospace at the same advance. The renderer now refuses any character the font lacks.
- The packed layout round-trips: a test decodes the rows back to the original lines exactly (`tests/render/test_packed.py`).

The system prompt is `Reasoning strength: low.`, a blank line, then the format spec (49 tokens for plain+indent, 146 for packed). The report gives compression both without the spec (the agent case, where it's paid once per conversation) and with it on every request.

Plain + indent spec:
```
Code may be shown as images with one source line per row, written as `N│K│text`: N is the line number, K is how many spaces the line is indented by, and text is the line without that indentation.
```

Packed spec:
```
Code may be shown as images in a packed format:
- Each source line is written as `⏎N│K│text`: N is the line number, K is how many spaces the line is indented by, and text is the line without that indentation. A blank line is just its marker.
- Source lines follow each other without line breaks; a new source line starts only at a `⏎`. When a row ends and the next row does not start with `⏎`, the text simply continues: join the two rows directly, adding nothing. Rows never start or end with a space.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column.
```

User prompt for both (the model has to reconstruct the indentation):
```
The image shows lines {a}-{b} of a Python file, in the format described in the system prompt.

Write lines {x}-{y} as the original source code: put back each line's indentation as K spaces, and leave out the line numbers and markers. Copy everything else exactly, character for character. Do not fix, reformat or complete anything.

Reply with only those lines in a single ```text code block.
```

Commands: `probe.py run --stage b --max-tasks 150 [--dry-run]` and `probe.py report --stage b`.

## Compression of the stage A conditions (local counts, no API)

The 30 views are 23,045 text tokens in total.

| Condition | Char width × line height (px) | Visual tokens | Text / visual |
|---|---|---|---|
| plain-dejavu-6px-v0 | 4 × 8 | 8,430 | 2.73 |
| plain-dejavu-7px-v0 | 4 × 9 | 9,360 | 2.46 |
| plain-dejavu-8px-v0 | 5 × 10 | 12,710 | 1.81 |
| plain-dejavu-9px-v0 | 5 × 12 | 15,010 | 1.54 |
| plain-dejavu-10px-v0 | 6 × 13 | 19,664 | 1.17 |
| plain-dejavu-12px-v0 | 7 × 15 | 26,229 | 0.88 |
| plain-dejavu-14px-v0 | 8 × 17 | 33,249 | 0.69 |
| plain-dejavu-16px-v0 | 10 × 19 | 46,062 | 0.50 |
| plain-jbmono-6px-v0 | 4 × 9 | 9,360 | 2.46 |
| plain-jbmono-7px-v0 | 4 × 11 | 11,220 | 2.05 |
| plain-jbmono-8px-v0 | 5 × 12 | 15,010 | 1.54 |
| plain-jbmono-9px-v0 | 5 × 13 | 16,735 | 1.38 |
| plain-jbmono-10px-v0 | 6 × 14 | 21,016 | 1.10 |
| plain-jbmono-12px-v0 | 7 × 17 | 29,401 | 0.78 |
| plain-jbmono-14px-v0 | 8 × 20 | 39,528 | 0.58 |
| plain-jbmono-16px-v0 | 10 × 22 | 53,916 | 0.43 |

The plain layout passes 1.5× only at a character width of 5 px or less. The canvas is as wide as the longest line, so short lines waste space; stage B's packed layout targets that waste.

## Results

### Stage A (2026-12-05)

- **Runs:** 510 requests (30 snippets × 17 conditions). All succeeded, all served by DeepInfra. Reported prompt tokens = local count + 5 on every request, the same offset as the preflight (text, 547-, 1706- and 4136-token image prompts), so no image was resized by the provider.
- **Cost (provider-reported):** $0.817428 for the sweep, $0.002241 for the preflight, and $0.025061 for a discarded first smoke run (below), $0.844730 in total.
- **Code:** `src/` at `e2d3ae93`, dirty tree (the renderer and token counting were uncommitted).

**A first smoke run (1 snippet × 17 conditions) was discarded** after it showed two probe-design flaws. Its outputs are in `out/smoke_v0/`.
1. The `cat -n` view with its tab expanded (`    45  def …`) made the line boundary ambiguous. The text reference kept the 2 separator spaces as indentation. Fix: `{n:>6}|{line}`, and the prompt says the line starts right after the `|`.
2. The target started with a blank line, which the model dropped, and scoring by position then shifted every later line. Fix: targets start and end with non-blank lines, and line metrics align by content (difflib).

The snippets were rebuilt after both fixes. The text views are now 24,656 tokens; the compression table above was computed with the old format, and the column here is current.

Results with the fixed probe (fractions of 30 snippets for `exact*`, means over snippets for the rest):

| Condition | Text / visual | exact | exact_noblank | line_acc | content_acc | indent_acc | char_acc | Completion tokens (sum) |
|---|---|---|---|---|---|---|---|---|
| text | n/a | 0.800 | 0.867 | 0.989 | 0.989 | 1.000 | 0.985 | 21,365 |
| plain-dejavu-6px-v0 | 2.96 | 0.000 | 0.000 | 0.140 | 0.233 | 0.483 | 0.521 | 43,068 |
| plain-dejavu-7px-v0 | 2.66 | 0.000 | 0.000 | 0.249 | 0.407 | 0.568 | 0.676 | 46,495 |
| plain-dejavu-8px-v0 | 1.96 | 0.000 | 0.000 | 0.304 | 0.562 | 0.449 | 0.709 | 40,274 |
| plain-dejavu-9px-v0 | 1.66 | 0.000 | 0.033 | 0.418 | 0.733 | 0.544 | 0.815 | 36,874 |
| plain-dejavu-10px-v0 | 1.26 | 0.000 | 0.000 | 0.467 | 0.824 | 0.562 | 0.849 | 31,533 |
| plain-dejavu-12px-v0 | 0.95 | 0.000 | 0.100 | 0.504 | 0.884 | 0.573 | 0.884 | 30,867 |
| plain-dejavu-14px-v0 | 0.75 | 0.167 | 0.233 | 0.629 | 0.933 | 0.678 | 0.923 | 30,206 |
| plain-dejavu-16px-v0 | 0.54 | 0.167 | 0.233 | 0.591 | 0.933 | 0.630 | 0.920 | 27,810 |
| plain-jbmono-6px-v0 | 2.66 | 0.000 | 0.000 | 0.276 | 0.458 | 0.489 | 0.625 | 39,626 |
| plain-jbmono-7px-v0 | 2.22 | 0.000 | 0.000 | 0.327 | 0.596 | 0.515 | 0.753 | 41,298 |
| plain-jbmono-8px-v0 | 1.66 | 0.000 | 0.000 | 0.384 | 0.736 | 0.513 | 0.821 | 35,940 |
| plain-jbmono-9px-v0 | 1.49 | 0.000 | 0.000 | 0.424 | 0.749 | 0.539 | 0.828 | 34,891 |
| plain-jbmono-10px-v0 | 1.18 | 0.033 | 0.033 | 0.449 | 0.847 | 0.526 | 0.886 | 30,059 |
| plain-jbmono-12px-v0 | 0.84 | 0.067 | 0.233 | 0.556 | 0.916 | 0.603 | 0.903 | 29,997 |
| plain-jbmono-14px-v0 | 0.63 | 0.100 | 0.200 | 0.500 | 0.940 | 0.523 | 0.918 | 28,704 |
| plain-jbmono-16px-v0 | 0.46 | 0.133 | 0.267 | 0.647 | 0.947 | 0.684 | 0.944 | 26,547 |

What the failures are (looked at in the records, not just the means):
- **Indentation is the main failure, at every size.** `indent_acc` (the right leading spaces, among lines whose content was read correctly) is 0.45–0.68 at all sizes, against 1.000 for text, and barely improves from 6 to 16 px. The errors are almost all too little indentation, in multiples of 4. At 16 px DejaVu: deltas −12 (29 lines), −8 (32), −6 (4), −4 (73), −2 (14), 0 (235). They are not a uniform shift of the block: dedenting both sides first raises exact-ignoring-blank-lines at 16 px DejaVu only from 7 to 9 of 30 snippets. Example (16 px DejaVu, `scripts/cartopt/run_baselines.py`): every character right, but indentation depths 20/16/12/8 came back as 12/8/4/4.
- **Blank-line collapsing.** Two consecutive blank lines often come back as one (`exact_noblank` > `exact`). The text reference does it too (0.800 vs 0.867).
- **Character misreads grow as the font shrinks.** `content_acc` is 0.93–0.95 at 14–16 px, 0.88–0.92 at 12 px, 0.82–0.85 at 10 px, 0.73–0.75 at 9 px, 0.56–0.74 at 8 px, and 0.23–0.60 at 6–7 px, with invented code at 6 px.
- **Rendering makes the model think longer.** Completion tokens are 1.24–2.18× the text reference (26,547–46,495 vs 21,365), most of them reasoning, and the smallest fonts take the most.
- Font differences at equal size are within noise at n = 30. No font is clearly better.

### Stage B (2026-12-05)

- **Runs:** 120 requests (4 conditions × 30 snippets: a 4-request smoke run, then 116 more). All succeeded, all served by DeepInfra.
- **Cost:** $0.255541 (provider-reported). Experiment total with stage A: $1.100270.
- **Code:** `src/` at `e2d3ae93`, dirty tree (the packed layout and typeface module were uncommitted). Re-rendering every stage A page with the refactored plain layout gave byte-identical PNGs (480/480).

| Condition | Text / visual | With spec per request | exact | exact_noblank | line_acc | content_acc | indent_acc | char_acc | Completion tokens (sum) |
|---|---|---|---|---|---|---|---|---|---|
| text (stage A) | n/a | n/a | 0.800 | 0.867 | 0.989 | 0.989 | 1.000 | 0.985 | 21,365 |
| plain-dejavu-10px-v0 (stage A) | 1.26 | n/a | 0.000 | 0.000 | 0.467 | 0.824 | 0.562 | 0.849 | 31,533 |
| plainindent-dejavu-10px-v0 | 1.30 | 1.20 | 0.067 | 0.067 | 0.651 | 0.780 | 0.813 | 0.908 | 33,248 |
| packed-dejavu-10px-v0 | 3.16 | 2.02 | 0.000 | 0.000 | 0.116 | 0.187 | 0.438 | 0.534 | 63,246 |
| plain-dejavu-12px-v0 (stage A) | 0.95 | n/a | 0.000 | 0.100 | 0.504 | 0.884 | 0.573 | 0.884 | 30,867 |
| plainindent-dejavu-12px-v0 | 0.98 | 0.93 | 0.133 | 0.200 | 0.718 | 0.882 | 0.801 | 0.936 | 30,647 |
| packed-dejavu-12px-v0 | 2.33 | 1.65 | 0.000 | 0.000 | 0.218 | 0.338 | 0.559 | 0.626 | 65,886 |

What the failures are:
- **Explicit indent numbers fix most of the indentation problem, but not all of it.** `indent_acc` goes from 0.56–0.57 to 0.80–0.81, and `line_acc` rises by 0.18–0.21, with `content_acc` unchanged (the same glyphs are read equally well). Indent deltas at 12 px, over content-matched lines: −12 (14), −8 (1), −5 (1), −4 (31), −2 (1), 0 (287), +2 (3), +4 (15), +8 (4). In plain it was −16 (12), −14 (8), −12 (3), −11 (6), −8 (41), −4 (87), −2 (1), 0 (199), +4 (6). The errors are fewer, smaller and no longer one-sided: K is sometimes misread or ignored.
- **The packed layout collapses for base Glimmer.** `content_acc` 0.19–0.34, against 0.82–0.88 in plain at the same font sizes. The replies have the right shape (median 15 lines at 12 px) but the content is paraphrased from the gist, with merged lines, renamed identifiers and invented code. Completion tokens are about 3× the text reference (63,246 and 65,886 vs 21,365; median 1,612 reasoning tokens per request at 12 px). The glyphs are the same as in the plain conditions at the same size, which Glimmer reads at 0.82–0.88. So the failure comes from the format, the continuous flow without visual line structure, not from legibility.

### Stage B2: why packed fails (2026-12-05)

Setup (12 px DejaVu, `probe.py run --stage b2`):
- **Transcription.** Copy the whole page row by row, markers included, with no decoding. The prompt is `Transcribe this image exactly as shown, row by row: write one output line for each row of text in the image, with every character in it, including the line numbers and the symbols ⏎ and │ wherever they appear. Do not interpret, decode, fix or complete anything.` The system prompt has no format spec, and `max_tokens` is 8192. Done on packed pages and on plain + indent pages.
- **Few-shot packed.** A worked example comes first in the conversation: a packed page from `scripts/cartopt/generate.py` L10 (a file none of the 30 snippets use, `random.Random(7)`), the same task, and the gold answer as the assistant turn.
- **Half-packed** (`halfpacked-dejavu-12px-w40-v0`). The packed format with `line_starts_row=True`, so each source line starts a new row, at 40 characters per column. 40 was the narrowest width tried (40/50/60/80/100), at 1.53× on the 30 snippets (local count). Its spec says that a row not starting with `⏎` continues the line above.
- **Prose.** 21 paragraphs of at least 25 words from `README.md` and `docs/*.md` (no headings, lists, code or flattened tables), each with its prose neighbours, giving 3 paragraphs per page; the task is to copy the middle one. Two renders:
  - *wrapped*: `textwrap.wrap` at 100 characters, plain layout, a blank line between paragraphs;
  - *packed*: the packed format with N = paragraph number and K = 0, a prose wording of the spec.

  Gold is the paragraph with its whitespace collapsed.

Glimmer results (162 requests, all succeeded, $0.339060):

| Condition | Text / visual | content_acc | indent_acc | char_acc | Completion tokens | Truncated |
|---|---|---|---|---|---|---|
| transcribe-packed | 2.33 | (row metrics don't apply) | | 0.747 | 56,834 | 1 |
| transcribe-plainindent | 0.98 | (row metrics don't apply) | | 0.838 | 52,867 | 0 |
| fewshot-packed | 2.33 | 0.258 | 0.660 | 0.649 | 47,617 | 0 |
| halfpacked-w40 | 1.53 | 0.536 | 0.799 | 0.738 | 64,538 | 2 |
| prose-wrapped (n = 21) | 1.29 | n/a | n/a | 0.989 | 12,217 | 0 |
| prose-packed (n = 21) | 1.59 | n/a | n/a | 0.964 | 25,998 | 0 |

Transcription in detail, counted over all 30 snippets:
- **`⏎` is effectively invisible.** 64 of 1,800 came back, 63 of them from one snippet.
- **`│` is half-lost.** On plain + indent pages, 765 of 3,600 came back as `│`, about 1,350 as `|`, and the rest disappeared.
- **Packed transcriptions skip rows:** 493 rows came back for 709 shown.
- **With the markers normalized away** (⏎ to space, │ to |, whitespace collapsed), character accuracy is 0.949 on plain + indent pages and 0.776 on packed pages.

Where packed-code errors fall (stage B replies, content-matched lines):
- They are spread almost evenly. Lines starting mid-row do as well as lines at a row start (0.34 vs 0.34 at 12 px). Lines split across rows are slightly worse (0.30 vs 0.37), and so are long lines.
- It isn't range-finding: 2–3% of reply lines match a window line outside the target, and 60–78% match no window line at all.

### Inkling-2-Mini, all stages (2026-12-05)

The same snippets, prose, prompts, specs and scoring, on `thinkingmachines/Inkling-2-Mini:peft:65536:free` through Tinker (`inkling.py`):
- **Revision:** HF `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` for the template and processor.
- **Reasoning:** effort `low` through its template ("Thinking effort level: 0.2"). No "Reasoning strength" line; the system message carries only the spec, when there is one.
- **Sampling and limits:** temperature 1.0 (its `generation_config.json`), `max_tokens` 4096 (8192 for transcription), seeds as for Glimmer.
- **Image grid:** Inkling's processor doesn't resize; it pads to 40×40 patches, one token each. So every page is rendered in 40 px cells (`cell_px=40`, `max_width_px=1800`, condition ids `…-c40-v0`) with the same fonts and sizes.
- **Prompt check:** text tokens and an `ImageChunk` per image, with `expected_tokens` from the processor. Each prompt's length is asserted equal to the processor's own encoding.
- **Compression** uses Inkling's tokenizer for the text side.
- **Runs and cost:** 822 requests (17 + 493 for A, 120 for B, 162 for B2), all succeeded. Tinker reports no cost; this is the free variant.

| Condition (Inkling, 40 px cells) | Text / visual | exact | exact_noblank | line_acc | content_acc | indent_acc | char_acc | Truncated |
|---|---|---|---|---|---|---|---|---|
| text | n/a | 0.967 | 0.967 | 0.998 | 0.998 | 1.000 | 0.998 | 0 |
| plain-dejavu-6px | 7.44 | 0.000 | 0.000 | 0.067 | 0.091 | 0.352 | 0.269 | 2 |
| plain-dejavu-7px | 6.91 | 0.000 | 0.000 | 0.176 | 0.233 | 0.521 | 0.550 | 0 |
| plain-dejavu-8px | 4.82 | 0.000 | 0.000 | 0.256 | 0.453 | 0.571 | 0.746 | 2 |
| plain-dejavu-9px | 4.06 | 0.067 | 0.067 | 0.402 | 0.618 | 0.609 | 0.818 | 2 |
| plain-dejavu-10px | 3.30 | 0.100 | 0.100 | 0.533 | 0.704 | 0.717 | 0.830 | 4 |
| plain-dejavu-12px | 2.45 | 0.100 | 0.100 | 0.556 | 0.840 | 0.662 | 0.878 | 2 |
| plain-dejavu-14px | 1.91 | 0.067 | 0.100 | 0.604 | 0.833 | 0.719 | 0.845 | 3 |
| plain-dejavu-16px | 1.38 | 0.200 | 0.267 | 0.558 | 0.913 | 0.641 | 0.882 | 2 |
| plain-jbmono-6px | 6.91 | 0.000 | 0.000 | 0.156 | 0.220 | 0.544 | 0.467 | 2 |
| plain-jbmono-7px | 5.69 | 0.000 | 0.000 | 0.282 | 0.404 | 0.612 | 0.714 | 1 |
| plain-jbmono-8px | 4.06 | 0.000 | 0.000 | 0.389 | 0.580 | 0.637 | 0.753 | 4 |
| plain-jbmono-9px | 3.86 | 0.000 | 0.000 | 0.476 | 0.671 | 0.682 | 0.771 | 4 |
| plain-jbmono-10px | 3.00 | 0.100 | 0.100 | 0.620 | 0.849 | 0.740 | 0.920 | 0 |
| plain-jbmono-12px | 2.17 | 0.200 | 0.200 | 0.664 | 0.913 | 0.714 | 0.911 | 0 |
| plain-jbmono-14px | 1.60 | 0.200 | 0.200 | 0.704 | 0.944 | 0.740 | 0.950 | 0 |
| plain-jbmono-16px | 1.18 | 0.433 | 0.467 | 0.742 | 0.973 | 0.756 | 0.956 | 0 |
| plainindent-10px | 3.42 (2.93 with spec) | 0.067 | 0.067 | 0.578 | 0.647 | 0.732 | 0.796 | 5 |
| plainindent-12px | 2.54 (2.26 with spec) | 0.167 | 0.300 | 0.778 | 0.809 | 0.953 | 0.892 | 2 |
| packed-10px | 7.84 (3.67) | 0.000 | 0.000 | 0.031 | 0.036 | 0.467 | 0.042 | 19 |
| packed-12px | 6.09 (3.23) | 0.000 | 0.000 | 0.044 | 0.044 | 0.600 | 0.030 | 27 |
| fewshot-packed-12px | 6.09 (3.23) | 0.000 | 0.000 | 0.047 | 0.053 | 0.600 | 0.066 | 23 |
| halfpacked-12px-w40 | 3.81 (2.52) | 0.033 | 0.067 | 0.322 | 0.331 | 0.785 | 0.368 | 19 |
| transcribe-plainindent-12px | 2.54 | | | | | | 0.802 | 1 |
| transcribe-packed-12px | 6.09 | | | | | | 0.547 | 0 |
| prose-wrapped-12px (n = 21) | 2.99 | | | | | | 0.928 | 0 |
| prose-packed-12px (n = 21) | 3.64 (1.44) | | | | | | 0.571 | 8 |

Truncation (all 4,096 tokens spent, mostly on reasoning) is frequent for Inkling on hard pages, and a truncated reply scores as wrong. Among replies that finished:

| Condition | Finished | content_acc | char_acc |
|---|---|---|---|
| packed-10px | 11/30 | 0.018 | 0.115 |
| packed-12px | 3/30 | 0.067 | 0.303 |
| fewshot-packed-12px | 7/30 | 0.095 | 0.282 |
| halfpacked-12px-w40 | 11/30 | 0.824 | 0.985 |
| prose-packed-12px | 13/21 | n/a | 0.923 |
| plainindent-12px | 28/30 | 0.862 | 0.956 |

Inkling transcription:
- `⏎` came back 64 times for 1,800 on packed pages. It also wrote 64 on plain + indent pages, which have none; the prompt names the symbol.
- `│`: 1,161 of 3,600 (+618 as `|`) on packed pages, 1,508 of 3,600 (+432 as `|`) on plain + indent pages.
- Rows: 539 of 709 (packed), 1,743 of 1,800 (plain + indent).
- Character accuracy with markers normalized: 0.557 (packed), 0.894 (plain + indent).

The three totals of 64 `⏎` (Glimmer packed, Inkling packed, Inkling plain + indent) were checked against the records: they come from different snippets and are a coincidence.

### Inkling at 2× token budget (2026-12-05)

The Inkling runs were cut off often at 4,096 tokens, so all 792 Inkling tasks (stages A, B, B2) were rerun at **8,192** tokens (16,384 for transcription), on the same free variant (`--budget-x 2`). Everything else stayed the same, including the seeds. Every request succeeded.

**The rerun only extends the cut-off replies.** All 660 replies that finished at 1× are byte-identical at 2× (checked on the raw token output), so each change below comes from replies that now finish.

| Condition (compression with spec) | Inkling 1×: trunc / content / indent / char | Inkling 2×: trunc / content / indent / char | Glimmer (1×) |
|---|---|---|---|
| plainindent-10px (2.93×; Glimmer 1.20×) | 5 / 0.647 / 0.732 / 0.796 | **0 / 0.767 / 0.832 / 0.948** | 0 / 0.780 / 0.813 / 0.908 |
| plainindent-12px (2.26×; Glimmer 0.93×) | 2 / 0.809 / 0.953 / 0.892 | **0 / 0.856 / 0.951 / 0.953** | 0 / 0.882 / 0.801 / 0.936 |
| plain-jbmono-9px (3.86×; Glimmer 1.49×) | 4 / 0.671 / 0.682 / 0.771 | 0 / 0.760 / 0.682 / 0.891 | 0 / 0.749 / 0.539 / 0.828 |
| plain-dejavu-10px (3.30×; Glimmer 1.26×) | 4 / 0.704 / 0.717 / 0.830 | 0 / 0.756 / 0.719 / 0.916 | 0 / 0.824 / 0.562 / 0.849 |
| plain-dejavu-12px (2.45×; Glimmer 0.95×) | 2 / 0.840 / 0.662 / 0.878 | 0 / 0.878 / 0.662 / 0.917 | 0 / 0.884 / 0.573 / 0.884 |
| packed-12px (3.23×; Glimmer 1.65×) | 27 / 0.044 / 0.600 / 0.030 | 12 / 0.102 / 0.527 / 0.226 | 1 / 0.338 / 0.559 / 0.626 |
| packed-10px (3.67×; Glimmer 2.02×) | 19 / 0.036 / 0.467 / 0.042 | 4 / 0.056 / 0.263 / 0.131 | 0 / 0.187 / 0.438 / 0.534 |
| fewshot-packed-12px (3.23×; Glimmer 1.65×) | 23 / 0.053 / 0.600 / 0.066 | 9 / 0.082 / 0.567 / 0.210 | 0 / 0.258 / 0.660 / 0.649 |
| halfpacked-12px-w40 (2.52×; Glimmer 1.23×) | 19 / 0.331 / 0.785 / 0.368 | 5 / 0.604 / 0.924 / 0.815 | 2 / 0.536 / 0.799 / 0.738 |
| prose-packed-12px, char only (1.44×; Glimmer 0.92×) | 8 / 0.571 | 2 / 0.794 | 0 / 0.964 |

Truncation is gone everywhere except the packed layouts. Some plain conditions at ≤ 9 px still had 0 truncations at 1× and are unchanged; their numbers are in `out/compare.md`. Exact match didn't change anywhere (plainindent-12px: 0.167), because the replies that now finish aren't exact.

**What changed:**
- **Plain + indent on Inkling is now as good as Glimmer's best at about 2.4× its compression.** Inkling plainindent-12px: content 0.856, indentation 0.951, char 0.953 at 2.26×. Glimmer plainindent-12px: 0.882 / 0.801 / 0.936 at 0.93×. Inkling plainindent-10px reaches 2.93× at content 0.767, char 0.948.
- **Packed code still fails on Inkling** with more tokens: 12 of 30 still hit 8,192, and the finished ones score content 0.119 (18 replies).
- **Half-packed is not as good as the 1× subset suggested.** The 11 replies that finished at 1× were the easy ones (content 0.824). With 25 finishing, content is 0.701 on those and 0.604 over all 30.

### Stage B3: other line markers (2026-12-05)

B2 showed that `⏎` is invisible at 12 px and `│` is often lost. B3 repeats packed-12px, halfpacked-12px-w40 and the packed-page transcription with three other markers. It runs on both models: Glimmer at 1× budget, as in B and B2, and Inkling at 2×. 270 requests each, all succeeded. Glimmer cost **$0.731588**; Inkling ran on the free variant.

- **Code change in `src/`:** `RenderConfig.marker` (`arrow` default = `⏎N│K│`, `angle` = `<N,K>`, `bracket` = `[N:K]`, `guillemet` = `«N|K»`), from `MARKERS` in `vtc.render.layouts.packed`. Config ids gain `-{marker}` (e.g. `packed-dejavu-12px-bracket-v0`).
- **Ambiguity rule:** a line is rejected if its content contains a full marker (regex `open\d+sep\d+close`). `arrow` and `guillemet` also reserve their non-ASCII characters outright. None of the 30 snippets contain a full marker, but 6 have slice-like `[…:…]` text that `[N:K]` resembles.
- **Prompts:** the packed spec, half-packed spec and transcription prompt are templates. Each style gets the same wording with its own marker:
  - "written as `[N:K]text`";
  - "a new source line starts only at a `[N:K]` marker";
  - "the symbols `[`, `:` and `]`".
  The `arrow` versions are byte-identical to the stored B/B2 prompts. Markers have the same character count in every style, so the pages have the same size and token count.
- **Marker recall** (`compare.py`): over transcriptions, the share of gold markers `{open}N{sep}K{close}` that come back verbatim, with multiplicity.

| Marker | Transcription marker recall (Glimmer / Inkling) | Transcription char_acc (G / I) | Packed-12px content / indent / char, Glimmer | Packed-12px, Inkling (trunc) | Half-packed content / indent / char, Glimmer | Half-packed, Inkling (trunc) |
|---|---|---|---|---|---|---|
| `⏎N│K│` (B/B2) | 0.025 / 0.024 | 0.747 / 0.547 | 0.338 / 0.559 / 0.626 | 0.102 / 0.527 / 0.226 (12) | 0.536 / 0.799 / 0.738 | 0.604 / 0.924 / 0.815 (5) |
| `<N,K>` | 0.356 / 0.337 | 0.867 / 0.549 | 0.336 / 0.701 / 0.701 | 0.153 / 0.700 / 0.275 (14) | 0.573 / 0.883 / 0.849 | 0.576 / 0.842 / 0.800 (4) |
| `[N:K]` | **0.782 / 0.566** | **0.884 / 0.606** | 0.378 / **0.781** / **0.758** | 0.124 / 0.496 / 0.243 (14) | 0.569 / 0.870 / 0.824 | **0.680 / 0.916 / 0.892** (2) |
| `«N|K»` | 0.181 / 0.104 | 0.830 / 0.549 | 0.378 / 0.668 / 0.738 | 0.142 / 0.550 / 0.293 (9) | 0.542 / 0.866 / 0.792 | 0.611 / 0.859 / 0.836 (3) |

Compression with spec: packed 1.64× (Glimmer) and 3.13× (Inkling); half-packed 1.23× and 2.49×. Without the spec: 2.33× / 6.09× packed, 1.53× / 3.81× half-packed. Inkling packed-12px on finished replies only: content 0.221 (angle, 16), 0.212 (bracket, 16), 0.184 (guillemet, 21).

**What the markers change:**
- **The glyph problem was real and is fixable.** `[N:K]` comes back verbatim 31× as often as `⏎N│K│` on Glimmer (0.782 vs 0.025), and 24× as often on Inkling. Guillemets are the worst of the new three; at 12 px `«`/`»` are small.
- **Visible markers fix indentation, not content.** On Glimmer packed, indent_acc rises from 0.559 to 0.781 (bracket), but content stays at 0.34–0.38. Half-packed is the same: indentation 0.80 → 0.87–0.88, content 0.54 → 0.54–0.57.
- **The flow is what breaks content.** Packed code stays at content ≤ 0.38 on both models with any marker, and Inkling still runs out of tokens on half the packed pages. This matches B2: removing markers from packed transcriptions left char 0.776 against plain + indent's 0.949.
- **Half-packed with `[N:K]` is the best packed variant**, but plain + indent beats it on both models:
  - Inkling half-packed bracket: 2.49×, content 0.680, indent 0.916, char 0.892.
  - Inkling plainindent-10px: 2.93×, content 0.767, indent 0.832, char 0.948.
  - Glimmer half-packed (1.23×): content ≤ 0.573.
  - Glimmer plainindent-10px (1.20×): content 0.780.

### Glimmer at high reasoning, 8k tokens, `[N:K]` (2026-12-06)

The two `[N:K]` conditions from B3 (packed-12px and halfpacked-12px-w40) were rerun on Glimmer with **"Reasoning strength: high."** (the template's default) instead of low, and `max_tokens` **8,192**:

```bash
python probe.py run --stage b3 --model glimmer --budget-x 2 --reasoning high --max-tasks 60 \
  --conditions packed-dejavu-12px-bracket-v0,halfpacked-dejavu-12px-w40-bracket-v0
```

The records are in `out/records_x2_rhigh/`, and the run is listed as `glimmer-2x-high` in `compare.py`. 60 requests; 7 first got DeepInfra 429s (not served, no usage) and succeeded on a resumable retry with 2 workers. Cost **$0.514200**.

| Condition | Run | Truncated | exact | content | indent | char | Median completion tokens |
|---|---|---|---|---|---|---|---|
| packed-12px `[N:K]` | Glimmer low, 4k | 1 | 0.000 | 0.378 | 0.781 | 0.758 | 2,535 |
| | **Glimmer high, 8k** | **27** | 0.033 | 0.116 | 0.667 | 0.099 | 8,192 |
| | Inkling 2× | 14 | 0.000 | 0.124 | 0.496 | 0.243 | 8,033 |
| halfpacked-12px-w40 `[N:K]` | Glimmer low, 4k | 2 | 0.000 | 0.569 | 0.870 | 0.824 | 1,956 |
| | **Glimmer high, 8k** | **13** | 0.133 | 0.460 | 0.829 | 0.546 | 7,036 |
| | Inkling 2× | 2 | 0.100 | 0.680 | 0.916 | 0.892 | 4,829 |

None of the truncated high-reasoning replies contains an answer block; all were cut off while still reasoning.

**Paired comparison on the snippets where high reasoning finished**, to remove the selection bias toward easy pages (exact / content / indent / char):

| Snippets | Glimmer high | Glimmer low | Inkling 2× |
|---|---|---|---|
| packed, 3 that finished | 0.333 / 0.778 / 1.000 / 0.993 | 0.000 / 0.533 / 1.000 / 0.614 | 0.000 / 0.467 / 1.000 / 0.730 |
| half-packed, 17 that finished | 0.235 / 0.780 / 0.992 / 0.963 | 0.000 / 0.714 / 0.949 / 0.891 | 0.059 / 0.737 / 0.959 / 0.970 |

**Reading the results:**
- **High reasoning reads better when it finishes.** On the same 17 half-packed snippets, exact rises from 0.000 to 0.235 (4 of 17), and char from 0.891 to 0.963.
- **It doesn't finish on most pages:** 27 of 30 packed and 13 of 30 half-packed spend all 8,192 tokens reasoning.
- **The traces show decoding, not checking.** The model re-reads the page row by row, hits garbled rows, and reconstructs ("Let's search mentally…"). One truncated trace has 26,257 characters of reasoning.
- **Cost against compression:** 7,000–8,000 reasoning tokens to read back 15 lines from a page whose text is 822 tokens (24,656 text tokens / 30 snippets). That reverses the compression it is meant to buy.

### Stage C: comprehension on Inkling (2026-12-06)

**Question:** do questions over a whole rendered file get answered as well as over its text? The target config is plain + indent, DejaVu 12 px, 40 px cells.

**Setup** (`comprehension.py`, tests in `test_comprehension.py`):
- **Data:** 40 whole Python files from `some_repo` (`src`, `tests`, `scripts`; 80–450 lines, median 162), sampled with seed 261206, tabs expanded to 4.
- **Questions:** up to 4 per file, 134 in total. Every gold answer comes from `ast`, so no LLM judge is used.
  - **Units:** top-level functions and the methods of top-level classes, only those whose qualified name is unique in the file. A property and its setter share a name and are excluded.

| Kind | n | Question | Gold |
|---|---|---|---|
| `enclosing` | 40 | "Line L is inside which function or method?" L is a code line at least 3 below its `def` and not inside a nested def, class or lambda. | `f` or `C.f` |
| `callers` | 39 | "Which functions and methods call `t`, as `t(...)` or `x.t(...)`?" Nested calls count for the enclosing unit. `t` is not dunder, has ≥ 4 chars, is defined once, is called at least once, only from inside units, and is not recursive. | set of `f` / `C.f` |
| `default` | 15 | "Default value of parameter `p` of `u`, exactly as written?" One line, ≤ 40 chars; values other than None/True/False are preferred. | source segment |
| `methods` | 7 | "Every method defined directly in class `C`'s body." Asked for files with a class of ≥ 2 methods. | set of names |
| `defline` | 33 | "On which line is `u` defined (its `def` line, not a decorator)?" Asked otherwise. | line number |

- **Scoring:** the first fenced block, or the whole reply if there is none. Bullets, backticks and a trailing `()` are stripped. Set answers are scored by exact set match plus F1; `defline` by the first integer.
- **Conditions:**
  - `qa-text`: the file in the `N|line` view inside the user message.
  - `qa-plainindent-dejavu-12px-c40-v0`: the `N│K│text` view rendered, with PLAININDENT_SPEC in the system prompt. Pages are capped at 1,800 px tall (119 lines), the size range the readback probe tested, so files take 1–4 pages: 8 files on 1, 24 on 2, 6 on 3, 2 on 4.
  - Prompts: "The image shows / The N images show, in order, the Python file `path` (lines 1-n), in the format described in the system prompt.\n\n{question}". The text version replaces the images with the file in a fenced block.
- **Model:** Inkling-2-Mini (free variant), effort low, `max_tokens` 8,192, seed = sha256 of the question id.
- **Command:** `python comprehension.py questions && python comprehension.py run --max-tasks 268`. Records are in `out/qa_records_inkling_x2/`.
- **Runs:** 268 requests, all succeeded, none truncated.

| Kind | n | Text: exact | Rendered: exact | Rendered: F1 |
|---|---|---|---|---|
| enclosing | 40 | 1.000 | 0.975 | 0.975 |
| callers | 39 | 1.000 | 0.923 | 0.947 |
| default | 15 | 1.000 | 1.000 | 1.000 |
| methods | 7 | 1.000 | 1.000 | 1.000 |
| defline | 33 | 1.000 | **0.758** | 0.758 |
| **all** | 134 | **1.000** | **0.910** | 0.917 |

Compression (file text tokens / (visual + spec)): 2.29×.

**Tokens over all 134 questions** (Tinker usage):

| | Text | Rendered |
|---|---|---|
| Prompt | 429,704 | 197,279 (2.18× fewer) |
| Completion | 25,945 | 145,741 (5.6× more; 143,985 of them reasoning) |
| Median completion per question | 153 | 807 |

**The 12 rendered misses:**
- **8 × `defline`, all off by exactly one.** Five answered the row below the `def` and three the blank row above. The model reads the right line but takes its number from the neighbouring row: the numbers sit 15 px apart at 12 px.
- **`callers`:**
  - `amain` answered as `main`. The file has both `def main` (line 23) and `async def amain` (line 29).
  - In `cartopt/solver.py`, `_coupon_mask` and `_feasibility_mask` (top level, K = 0, lines 88 and 115, after `class Solution` at line 20) were answered as `Solution._coupon_mask` / `Solution._feasibility_mask`. The same file's `enclosing` question failed the same way. That is a structure (indentation) error.
  - One of 7 callers was missed (F1 0.923).
- Without `defline`, rendered exact is 0.960 (97 of 101).

**Reading:**
- **Comprehension mostly carries over.** Lookup and structure questions over 1–4 rendered pages are answered at 0.92–1.00.
- **Line-number lookups are the weak point.** All 8 `defline` misses are off by one. That matters if an agent addresses code by line number, e.g. view ranges; `str_replace` doesn't.
- **The questions are easy in text (1.000 everywhere)**, so this set can't separate fine comprehension differences. Harder questions would be needed for that.
- **Rendered context saves prompt tokens but costs reasoning:** 2.18× fewer prompt tokens and 5.6× more completion tokens, at effort low. In an agent loop the context saving persists across turns, while the extra reasoning is paid on each turn that reads a page. Phase 3 has to measure both.

### Stage C2: line-number variants (2026-12-06)

The same 134 questions and setup as stage C, with three render variants of plain + indent DejaVu 12 px. The format spec is unchanged. 402 requests, all succeeded, none truncated, free variant.
- **`-ls125`:** `line_spacing` 1.25, giving an 18 px pitch instead of 15. A page holds about 94 lines instead of 119.
- **`-zebra`:** `RenderConfig.row_shading` (new in `src`, default off): every other row of the plain layout gets a gray-235 background across the page.
- **`-zebra-ls125`:** both.

| Variant | Compression | all | enclosing (40) | callers (39) | default (15) | methods (7) | defline (33) | Prompt tokens | Completion tokens | Median completion |
|---|---|---|---|---|---|---|---|---|---|---|
| text | n/a | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 429,704 | 25,945 | 153 |
| base (stage C) | 2.29× | 0.910 | 0.975 | 0.923 | 1.000 | 1.000 | 0.758 | 197,279 | 145,741 | 807 |
| **ls125** | **1.84×** | **0.963** | 0.975 | 0.974 | 1.000 | 0.857 | **0.939** | 241,332 | **94,594** | 418 |
| zebra | 2.29× | 0.888 | 0.950 | 0.949 | 1.000 | 0.571 | 0.758 | 197,279 | 129,363 | 659 |
| zebra-ls125 | 1.84× | 0.948 | 1.000 | 0.897 | 1.000 | 1.000 | 0.909 | 241,332 | 100,544 | 465 |

Line-number misses (answer − gold): base 8 (−1 ×3, +1 ×5); ls125 2 (+1 ×2); zebra 8 (−1, +1 ×7); zebra-ls125 3 (−1, +1 ×2).

**Reading:**
- **Line spacing fixes most off-by-one errors; shading doesn't.** At 1.25×, line-number misses drop from 8 to 2 and overall exact rises from 0.910 to 0.963. Zebra rows leave line numbers at 0.758, and add nothing on top of 1.25× spacing.
- **Spacing costs 20% of compression** (2.29× → 1.84×) **and saves a third of the reasoning** (145,741 → 94,594 completion tokens). Prompt plus completion is about the same: 343,020 for base, 335,926 for ls125, 455,649 for text.
- **Noise:** one sample per question. Differences of one or two questions, such as `methods` with n = 7, are not meaningful.

### Stage C3: harder questions (2026-12-06)

Stage C was at 1.000 in text, so it can't show smaller losses. C3 asks four harder kinds of question on the same files. All are AST-graded (`hard_questions_for` in `comprehension.py`, tests in `test_comprehension.py`), with seed 261207. A file gets each kind only if a candidate passes the filters, which gives 86 questions on 35 of the 40 files.

| Kind | n | Question | Gold and filters |
|---|---|---|---|
| `block` | 30 | "Line L is inside which block? Give the line number of the header of the innermost `if`/`elif`/`for`/`while`/`with`/`try`/`except`/`case` block whose body contains line L." | Header line. L is a statement start ≥ 3 lines below the header; the header is indented ≥ 4; L is not in an else/finally branch or directly in a def/class body. The innermost block is found by a breadth-first `ast.walk` in which deeper bodies overwrite. |
| `reach` | 18 | "Starting from `f`, which functions and methods of this file can be reached by following calls, directly or through others?" A call `n(...)`/`x.n(...)` reaches every unit named n; nested calls count for the outer unit. | 2–8 units, at least one only indirectly; `f` excluded. |
| `unused` | 19 | "Which top-level functions are never mentioned by name anywhere else in the file (called, passed, or named in a string such as `__all__`)?" | Functions with no Name, Attribute or str Constant equal to their name outside their own span. Files with ≥ 3 top-level functions and 1–6 unused. |
| `returns` | 19 | "On which lines does `f` have a `return` statement? Leave out nested functions." | 2–6 line numbers; scored as a set of integers. |

Conditions: `qa-text` and the target `qa-plainindent-dejavu-12px-ls125-c40-v0`. Command: `python comprehension.py --set hard questions && python comprehension.py --set hard run --max-tasks 172 --conditions qa-text,qa-plainindent-dejavu-12px-ls125-c40-v0`. Records go to `out/qa_hard_records_inkling_x2/` and the report to `out/qa_hard_report.md`.

172 requests, all succeeded, none truncated, free variant.

| Kind | n | Text exact (F1) | Rendered 1.84× exact (F1) | Median completion, text / rendered |
|---|---|---|---|---|
| block | 30 | 1.000 (1.000) | 1.000 (1.000) | 478 / 993 |
| reach | 18 | 0.889 (0.991) | 0.833 (0.956) | 1,247 / 4,126 |
| returns | 19 | 1.000 (1.000) | 1.000 (1.000) | 207 / 461 |
| unused | 19 | 1.000 (1.000) | 0.842 (0.912) | 541 / 2,748 |
| **all** | 86 | **0.977** (0.998) | **0.930** (0.971) | 485 / 1,261 |

Tokens over the 86 questions: prompt 293,802 for text and 169,221 rendered (1.74× fewer). Completion 57,914 for text and 184,968 rendered (3.2× more). Prompt plus completion is about equal: 351,716 text, 354,189 rendered.

**Misses:**
- **Two text misses, both caused by ambiguous wording, not reading:**
  - `reach` in `scripts/refund/generate.py`: the answer adds `CostedTextModel.__init__`, reached through the constructor call `CostedTextModel(...)`. The gold's call-by-name rule doesn't count constructors.
  - `reach` in `scripts/offer/judge.py`: the answer adds `run_one`, a nested function passed by reference to `group.start_soon`. The gold only counts top-level functions and methods.
- **Six rendered misses:**
  - The same `generate.py` question (plus a wrong `CostedTextModel.over_budget`).
  - **Two dropped leading underscores:** `_make_grader` became `make_grader`, and `_score_claim` became `score_claim`. The reasoning never contains the underscored name: `make_grader` appears 35 times and `_make_grader` 0 times. So a leading `_` is read as absent.
  - **Three `unused` misses:** functions called unused even though they are mentioned elsewhere in the file (`_coupon_discounts`, `c_ref_cents`, `_size_comparison`), and `grade_cart` given instead of `grade`. The mention is missed when scanning the pages.

**Reading:**
- **Structural questions with line numbers are solved at the target config.** `block` (innermost enclosing block, by line number) and `returns` score 1.000 rendered, the same as text.
- **Whole-file scans lose a little.** On `unused`, rendered drops to 0.842 against text's 1.000.
- **Leading underscores are a legibility issue at 12 px**, worth checking in the readback data and a target for SFT.
- **Rendered still costs more completion tokens** (3.2×), but the total stays about the same as text.

## Conclusion

**Model: Inkling-2-Mini, not Glimmer.**
- At the same font size, Inkling's 40 px patches cost about 2.6× fewer tokens than Glimmer's 28 px cells, and Inkling reads at least as well.
- Inkling's best readback is plain + indent DejaVu 12 px at 2.26× (with the spec paid per request): content 0.856, indentation 0.951, char 0.953, at an 8k token cap.
- No Glimmer configuration reaches 1.5× with content above 0.75. Its readable plain + indent 12 px is at 0.93×.
- Higher reasoning on Glimmer reads packed pages better when it finishes, but 27 of 30 packed pages ran out of 8,192 tokens.

**Layout: one source line per row with explicit indentation (`N│K│text`). Packed code is dropped.**
- **Indentation** is the main failure of plain rendering on both models: indent_acc 0.45–0.76. Writing K, the number of leading spaces, into the row fixes it on Inkling (0.951).
- **Packed code** (lines flowing across rows) stays at content ≤ 0.38 on both models, with every marker tried and with a few-shot example. Packed prose reads fine (Glimmer char 0.964), so the flow breaks code specifically.
- **Markers:** `⏎` is invisible at 12 px and `│` is often lost. `[N:K]` is copied verbatim far more often (0.782 Glimmer, 0.566 Inkling, vs 0.025 / 0.024). It fixes indentation in packed layouts but not content.
- **Half-packed `[N:K]`** (Inkling: 2.49×, content 0.680) is the best packed variant. It is kept as a stretch target only, because plain + indent 10 px beats it (2.93×, content 0.767).

**Token budget:** Inkling often reasons past 4,096 tokens on hard pages. At 8,192, plain + indent truncation is 0 of 30, and the 1×-finished replies are byte-identical, so the gain is all from replies that now finish.

**Comprehension (stage C/C2, 134 AST-graded questions on 40 whole files, Inkling, plain + indent 12 px):**

| Config | Compression | Exact | Line-number questions | Completion tokens (text: 25,945) |
|---|---|---|---|---|
| Text | n/a | 1.000 | 1.000 | 25,945 |
| Line spacing 1.0 | 2.29× | 0.910 | 0.758 (all 8 misses off by one) | 145,741 |
| Line spacing 1.25 | 1.84× | 0.963 | 0.939 | 94,594 |

- Lookup and structure questions carry over well: containing function, callers, defaults and methods score 0.92–1.00 at either spacing.
- Line numbers need the wider spacing. Zebra row shading doesn't help.
- Reading pages costs 3.6–5.6× the completion tokens of reading text. Prompt plus completion is still below text: 343,020 at 1.0 and 335,926 at 1.25, against 455,649.
- Harder questions (C3, 86 questions on 35 files) at the target 1.84×: rendered 0.930 exact against text 0.977. Text's 2 misses come from ambiguous wording.
  - Block nesting and return lines by line number: 1.000 in both.
  - Whole-file scans (`unused`): 0.842 rendered against 1.000 text.
  - Leading underscores are sometimes read as absent (`_make_grader` → `make_grader`).
  - Prompt plus completion tokens are about equal to text (354,189 vs 351,716).

**Decisions (PLAN.md decision log, 2026-12-06):** continue with Inkling-2-Mini (track `ft-inkling`). Target: plain + indent DejaVu 12 px, 40 px cells; stretch: half-packed `[N:K]` 12 px. **Target, decided after C2:** line spacing 1.25 (`plain-dejavu-12px-ls125-c40-v0`, 1.84×). Denser configs come later, after SFT works on this one. **Phase 1 is closed with this experiment (2026-12-06).** Not covered: test logs and prose rendering of tool output; to be tested in Phase 3 with real trajectories.

**Spend:** Glimmer on OpenRouter $2.685118 in total. That is $2.682877 summed over all 1,139 stored records (stage A $0.817428, smoke_v0 $0.025061, B $0.255541, B2 $0.339060, B3 $0.731588, high reasoning $0.514200; per-stage figures are rounded sums), plus $0.002241 for the preflight, taken from its run log because `preflight.json` stores no cost. All Inkling runs used Tinker's free variant, which reports no cost.
