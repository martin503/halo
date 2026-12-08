# 261207 Graphic markers and escapes: render everything, mark lines with colour instead of characters

## Question

The L3 run with Inkling-2-Small (`experiments/261207_render_ladder/`, `ladder-l3k3-pk10w60-reuse-small-s2`) kept 6.4% of its prompt tokens as text because the packed renderer refused them:
- 6.1%: pieces containing a literal `[N:K]`. Mostly Small's own reasoning, which copies markers off the pages (`[106:0]:class Count(Aggregate):[107:4]…`), plus Python slices like `SECRET_KEY[10:93]`.
- 0.2%: tabs. 0.1%: glyphs DejaVu lacks or control characters.

Can line markers be set apart from content by **colour or shape instead of characters**, so no content can collide with them, and can everything the font can't draw be **stitched in** as a visible escape? And does Inkling read such pages as well as `[N:K]` (Phase 1 stage B3's best marker)?

This goes back to Phase 1 (`experiments/261205_readback_probe/`) for the marker question only. Colouring content (syntax highlighting, per-line colours; arXiv 2602.01785) is a later step; the per-cell drawing here is built so it can colour any cell.

## How often awkward content appears (100 baseline trajectories, text mode)

`runs/baseline-l0-paid-s1` (Mini, text mode, 100 SWE-bench Verified instances): 5,438 reasoning pieces, 7,795 commands, 7,695 tool outputs.

| Content | Outputs | Reasoning | Commands |
|---|---|---|---|
| Tab | 2.20% | 0.51% | |
| Control character (mostly ANSI `\x1b[…m`) | 0.73% | | |
| Literal `[N:K]` (slices, copied markers) | 0.23% | 0.35% | 0.06% |
| A character DejaVu Sans Mono lacks | 0.14% | 0.09% | 0.03% |
| Non-ASCII that DejaVu draws (dashes, arrows, quotes) | 1.65% | 60.87% | 0.18% |

The missing glyphs are katakana (`ー ジ ニ ピ ェ ッ ク`), emoji (`✅ 🎯 🎉`), Hebrew and Arabic. No drawable character had a different advance width. DejaVu has none of the Unicode control pictures (`␛ ␉ ␀`, U+2400–2421), so escapes can't rely on them.

In text mode `[N:K]` collisions are rare; at L3 they come from rendering itself (Small copies the markers it reads).

## Design (`stitch.py`, prototype)

A piece of text becomes a stream of **cells** on the monospace grid, drawn one by one in RGB:
- **Marker** per line (N = line number within the piece, K = leading spaces), in one of four styles:
  - `bracket-black`: `[N:K]` in black (the current renderer, for reference);
  - `bracket-red`: `[N:K]` in red, so content brackets (black) never read as a marker;
  - `dots`: red dot, N, green dot, K, blue dot (dots are drawn shapes, not characters);
  - `badge`: N in white on blue, K in white on orange, no delimiters (3 cells shorter per line);
  - `badge-k0`: as `badge`, with K left out when it is 0.
- **Content**: each character DejaVu draws at the grid advance is one black cell.
- **Escapes**: anything else (tab, control character, missing glyph) becomes a Python-style escape (`\t`, `\x1b`, `\u30fc`, `\U0001f3af`) drawn in purple on a lavender background. The colour says the whole unit stands for one character, so a literal backslash in code (black) is never confused with an escape.
- **Units** (a marker, an escape, a character) are never split across rows. Rows avoid starting or ending with a space (see "Line breaks" below).
- Page geometry is the packed layout's (`vtc.render.layouts.packed`): column width in characters, fewest columns within 1,800 px per side and 4,096 cells, 40 px cells, pages split between lines.

Nothing is refused any more: every piece renders. `decode` maps the cells back to the exact lines.

Tests (`uv run pytest experiments/261207_graphic_markers/test_stitch.py`, 14 passing): round trip for every style on lines with slices, a literal `[1:0]`, tabs, ANSI escapes, `\r`, katakana, emoji, Hebrew, backslashes, deep indentation and a 150-character line; units never split; no edge spaces at 60 columns; a run of spaced escapes wraps at 16 columns; a 70-space run leaves no row under half full; deterministic PNGs; whole 40 px cells.

Samples (10 px, 60 columns): `out/sample-{style}.png`, 3× upscaled for viewing in `out/view3x-{style}.png`.

### Marker cost

Over the old-turn pieces of `ladder-l3k3-pk10w60-reuse-small-s2`, each weighted by the calls it appears in (981,064 lines, 42.5 content characters per line on average):

| Marker | Share of cells | Cells vs `[N:K]` |
|---|---|---|
| `[N:K]` (black, red or dots) | 12.5% | 1.000 |
| badge (N and K) | 6.7% | 0.938 |
| badge, K omitted when 0 | 5.6% | 0.928 |
| one mark + K when > 0 (no N) | 3.7% | 0.909 |

Image tokens follow cells roughly (page rounding aside), so a shorter marker saves up to about 9% of image tokens on top of making the refused pieces renderable.

## Line breaks: why no marker or escape is split, and edge spaces

Every cell carries a unit id; all cells of a marker share one id, as do all cells of an escape (`\u30fc` is six cells, one unit). A row may only end where the unit id changes: if the 60-cell limit falls inside a unit, the row ends where that unit starts and the whole unit moves to the next row. The longest unit (a marker with a five-digit N, or a `\U0001f3af` escape) is about 11 cells, shorter than a row, so a legal break always exists. Tested: no row's first cell shares a unit with the previous row's last cell.

Rows also avoid starting or ending with a space, which would be invisible. Where no such break keeps the row at least half full, a row may end or start with a space. On the 100 baseline trajectories (13,005 output and reasoning pieces) at 60 columns that is 218 of 283,091 rows (0.077%). A first version drew those edge spaces as a gray `·`; at 10 px it is one or two faint pixels (`out/edge-space-1x.png`), and a rule for 0.08% of rows isn't worth a sentence in every system prompt, so it was dropped. That example also showed the wrap backing up to an early break and leaving a 5-cell row; breaks away from spaces are now taken only if the row stays at least half full (tested).

## Short-row fill and round-2 colours (user decisions, not yet probed)

A row can end early (about 30% of non-final rows at 60 columns, mostly by 1–5 cells): mostly because rows never break next to a space, also when a marker or escape doesn't fit and moves to the next row (7,048 rows with `[N:K]`, 2,943 with the badge, of 81,013 and 76,309 non-final rows over 30 baseline trajectories). The blank room is never content (rows never end with a space, apart from long space runs), but the reader can't tell that from the page. `StitchConfig.fill_short_rows` fills the unused cells of every short row, except a page's last row, with a red block (no token cost: the cells are paid anyway), and `spec(..., fill=True)` adds: "When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row."

Red is then reserved for the fill, so round 2 uses new marker styles (round 1's styles keep their colours, so its records stay reproducible):
- `bracket-blue`: `[N:K]` in blue;
- `dots-blue`: all three dots blue;
- `badge-bg` and `badge-bg-k0`: N in white on blue, K in white on green.

Samples: `out/round2-sheet-1x.png` and `out/round2-sheet-3x.png` (each with the fill). 22 renderer tests pass (round trip for all 9 styles).

### Round-2 system prompt (`spec`, round 1 keeps `spec_round1`)

Changes from round 1: each marker after the first stands for one line break (only `\n` splits lines; every other break character, `\r`, `\v`, `\f`, `\x85`, `\u2028`, `\u2029`, is a purple escape inside its line); `\r` named among the escapes; text continues across images; and, with the fill, the red-block sentence. For `badge-bg` with the fill:

```
Text may be shown as images in a packed format:
- Each line starts with a marker of two numbers on coloured backgrounds: N in white on blue, then K in white on green. N is the line number within this text, counted from 1, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks: each marker after the first stands for one line break. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\r` for a carriage return, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column. A text too long for one image continues in the next image.
```

Marker phrases of the round-2 styles:
- `bracket-blue`: "a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text)"
- `dots-blue`: "a marker of three blue dots around two numbers: a dot, N, a dot, K, a dot"
- `badge-bg`: "a marker of two numbers on coloured backgrounds: N in white on blue, then K in white on green"
- `badge-bg-k0`: "a marker of two numbers on coloured backgrounds: N in white on blue, then K in white on green; K is left out when it is 0"

### Round 3: versions of the note (`prompts.py`, user decision)

One style (`bracket-blue`) with the red fill, copy task only (transcription has no system prompt), on Phase 1's 30 Python snippets plus the hard set extended to up to 15 per kind with the same seed (`out/snippets_hard15.json`, 49 windows: 15 bracket-colon, 15 tab, 12 control, 7 missing-glyph, capped by the instances that have them; its first 5 per kind are rounds 1–2's). Same seeds for every version, so replies pair up. 6 versions × 79 = 474 requests, plus 79 for `detailed`; `base` is round 2's note, so its 50 shared requests reuse round 2's records (checked identical).

- `base`: round 2's note.
- `glossary`: base plus what common escapes mean and where they show up in code and tool output.
- `short`: the same rules in one paragraph, about half the words.
- `example`: base plus a worked example (two rows in text form and the four lines they stand for, with a blank line and a line joined inside a number).
- `steps`: the same rules as a numbered reading procedure.
- `why`: base plus why the text is an image and that nothing is cut off (aimed at the "output is truncated" misreads).
- `detailed` (added afterwards, run separately with `--variants detailed`, 2 workers): every rule spelled out in its own paragraph with its own example: reading order; markers, with black brackets as text (`data[10:93]`, `[testenv:flake8]`) and an empty last line; rows cut mid-word and mid-number; red blocks and why a row ends early; escapes, each kind named, with a black `\n` that stays a backslash and an `n`. The row examples were generated by the renderer at 16 columns, so they match real pages (a hand-written first draft had a short row with no red block). 902 tokens, against 296 for `base`.

The scorer now trims blank lines at the ends of the gold too, as it does for the reply (two new hard targets end on a blank line, which no reply could match); every gold answer in rounds 1–3 scores perfectly.

Full texts (number phrase as on the hard set):

`base`:

```
Text may be shown as images in a packed format:
- Each line starts with a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text). N is the line number within this text, counted from 1, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks: each marker after the first stands for one line break. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\r` for a carriage return, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column. A text too long for one image continues in the next image.
```

`glossary`:

```
Text may be shown as images in a packed format:
- Each line starts with a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text). N is the line number within this text, counted from 1, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks: each marker after the first stands for one line break. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\r` for a carriage return, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column. A text too long for one image continues in the next image.
- Common escapes: `\t` is a tab (indentation in Makefiles and Go, the separator in `cat -n` and `git status` output); `\r` is a carriage return (Windows line endings, progress bars); `\x1b` is the escape character that starts terminal colour codes such as `\x1b[31m` (red) and `\x1b[0m` (reset); `\x00` is a null byte and `\xNN` any other control character; `\uNNNN` and `\UNNNNNNNN` are characters outside the font, by Unicode code point (emoji, Japanese, Hebrew). A purple escape is one character of the text, not a backslash followed by letters: purple `\t` between `a` and `b` means a, a tab, b.
```

`short`:

```
Images show text in a packed format. Each line starts with a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text): N is the line number within this text, counted from 1, K the number of leading spaces, which are not drawn. Lines run on without line breaks; a row that does not start with a marker continues the row before it, joined with nothing added. A red block fills the unused end of a row. Purple escapes (`\t`, `\r`, `\x1b`, `\u30fc`) are one character each. Columns are separated by thin lines: read each column top to bottom, then the next; text continues into the next image.
```

`example`:

```
Text may be shown as images in a packed format:
- Each line starts with a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text). N is the line number within this text, counted from 1, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks: each marker after the first stands for one line break. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\r` for a carriage return, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column. A text too long for one image continues in the next image.
- Example, with markers written as text: the rows
  `[1:0]def area(r):[2:4]return 3.14`
  `159 * r * r[3:0][4:0]print(area(2))`
  stand for these four lines:
  ```
  def area(r):
      return 3.14159 * r * r

  print(area(2))
  ```
```

`steps`:

```
Text may be shown as images in a packed format. To read it:
1. Go through the image column by column (columns are separated by thin vertical lines), each from top to bottom. A text too long for one image continues in the next image.
2. Each line starts at a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text). N is the line number within this text, counted from 1. K is how many spaces the line is indented by: write K spaces, then the text after the marker. A marker followed directly by another marker is a blank line.
3. Keep reading until the next marker. When a row ends without one, join the next row directly, adding nothing (a red block at the end of a row is unused space: skip it). Each marker after the first stands for one line break.
4. A purple unit on a light purple background is a Python escape sequence such as `\t`, `\r`, `\x1b` or `\u30fc` and stands for exactly one character. A black backslash is an ordinary backslash.
```

`why`:

```
Text may be shown as images in a packed format:
- Each line starts with a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text). N is the line number within this text, counted from 1, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks: each marker after the first stands for one line break. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\r` for a carriage return, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column. A text too long for one image continues in the next image.
- Text is shown this way to save space. The images hold the complete text: nothing is cut off or left out, and a row that looks unfinished continues on the next row.
```

`detailed`:

```
Some text in this conversation is shown as images in a packed format instead of as text. The images hold the complete text, character for character: nothing is cut off or left out. This is how to read them exactly.

Reading order. An image may have several columns separated by thin vertical lines. Read the first column from top to bottom, then the second column from top to bottom, and so on. A text too long for one image continues in the next image, in order.

Line markers. Every line of the text starts with a marker `[N:K]` drawn in blue. N is the line number within this text, counted from 1. K is the number of spaces the line is indented by; those spaces are not drawn. The line is K spaces followed by everything after the marker, up to the next marker. Only blue brackets are markers: black brackets, such as `data[10:93]` or `[testenv:flake8]`, are ordinary text. Example (in these examples every `[N:K]` is a blue marker and all other text is black): the row
    [1:0]def f(x):[2:4]return x[1:3][3:0]
stands for three lines: `def f(x):`, then `    return x[1:3]` (4 spaces, then the black text `return x[1:3]`), then an empty line. A marker followed directly by another marker is an empty line, and so is a marker at the very end.

Rows. Lines are not broken into rows the way they are in the original: they follow each other on the same row, and a row is cut when it is full, even in the middle of a word or a number. When a row does not start with a marker, it continues the line from the end of the row before it: join the two rows directly, adding nothing (no space, no line break). Example, with columns 16 characters wide: the rows
    [7:4]total = pri
    ce * 1.05[8:4]re
    turn total
stand for the two lines `    total = price * 1.05` and `    return total`. A row never starts or ends with a space unless the text has a long run of spaces there, so a space is always drawn between two visible characters.

Red blocks. When a row ends before the column is full, the rest of the row is a red block. It is not text and nothing is missing there: the line continues at the start of the next row. A row ends early when the next marker or escape does not fit whole, or to avoid ending on a space. Example, with columns 16 characters wide (the red block written as `█`): the rows
    [1:0]def f():███
    [2:4]pass[3:0]██
    x = 1
stand for the three lines `def f():`, `    pass` and `x = 1`.

Escapes. A character that cannot be drawn is shown as a Python escape sequence in purple on a light purple background, and the whole purple unit is one single character of the text: `\t` is a tab, `\r` a carriage return, `\x1b` the escape character that starts terminal colour codes, `\x00` a null byte, `\xNN` another control character, and `\uNNNN` or `\UNNNNNNNN` a character outside the font (an emoji, Japanese, Hebrew), by its Unicode code point. A backslash drawn in black is an ordinary backslash. Example (purple units written as `{\t}` here): the row `[1:0]all:{\t}build` stands for `all:`, a tab, then `build`; the row `[1:0]print("a\nb")` with a black `\n` stands for the text `print("a\nb")` exactly as written, with a backslash and an `n`.
```

## Probe setup (`probe.py`)

- **Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` through `vtc.providers.tinker.template_model_input` (prompt length asserted against the processor) and `vtc.agent.model._sampler`; effort `low`; temperature 1.0; seed = first 8 hex digits of sha256(snippet id); `max_tokens` 8,192 for copy, 16,384 for transcription (Phase 1's 2× budget). 4 requests at a time.
- **Pages:** `stitch.render`, DejaVu Sans Mono 10 px, 60 columns, 40 px cells, RGB. On Phase 1's 30 snippets the `bracket-black` pages are pixel-identical to `src`'s `render_packed` with `packed-dejavu-10px-w60-bracket-c40-v0` (the L3 runs' pages): 30 of 30 pages, maximum pixel difference 0.
- **Set 1 (`python`):** Phase 1's 30 snippets (`../261205_readback_probe/out/snippets.json`: 60-line windows of a private repo, N = the file's line numbers, 15-line targets). Tasks `copy` and `transcribe`.
- **Set 2 (`hard`):** 20 windows (up to 60 lines, N from 1) of tool outputs in `runs/baseline-l0-paid-s1`, 5 per category, one per instance per category, `random.Random(261207)`: `bracket-colon` (literal `[N:K]` or slice-like `[…:…]`: `[testenv:flake8]`, IPv6 URLs, `coords[:dim]`), `tab` (`cat -n` views, git status), `control` (ANSI colour codes, `\r`), `missing-glyph` (emoji, katakana, Hebrew, binary junk). The target (15 lines) contains the awkward line. Task `copy` only.
- **5 styles × (30 × 2 + 20) = 400 requests**, 149,880 prompt tokens in total.
- **Round 2:** `bracket-blue`, `dots-blue`, `badge-bg`, `badge-bg-k0`, each without and with the red short-row fill (condition suffix `-fill`): 4 × 2 × 80 = 640 requests, same snippets and seeds, system prompt `spec(style, number, fill)` (round 1: `spec_round1`). With the fill the transcription prompt adds "Red blocks at the ends of rows are empty space: leave them out." Round 1's rebuilt prompts were checked identical to its stored records after the change, and every round-2 gold answer scores perfectly.

System prompt for `copy` (no system prompt for `transcribe`), `spec(style, number)` with number "the line number" (set 1) or "the line number within this text, counted from 1" (set 2):

```
Text may be shown as images in a packed format:
- Each line starts with a marker of three coloured dots around two numbers: a red dot, N, a green dot, K, a blue dot. N is the line number, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks; a new line starts only at a marker. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column.
```

with the marker phrase per style:
- `bracket-black`: "a marker `[N:K]`"
- `bracket-red`: "a marker `[N:K]` drawn in red (only red brackets form markers; black brackets are part of the text)"
- `dots`: "a marker of three coloured dots around two numbers: a red dot, N, a green dot, K, a blue dot"
- `badge`: "a marker of two numbers on coloured backgrounds: N in white on blue, then K in white on orange"
- `badge-k0`: "a marker of two numbers on coloured backgrounds: N in white on blue, then K in white on orange; K is left out when it is 0"

`copy` user prompt (after the page images; "{what}" is "a Python file" or "a tool output from a coding session"):

```
The {images} show lines {a}-{b} of {what}, in the format described in the system prompt.

Write lines {x}-{y} as the original text: put back each line's indentation as K spaces, and leave out the markers. Write each purple escape sequence as it is shown. Copy everything else exactly, character for character. Do not fix, reformat or complete anything.

Reply with only those lines in a single ```text code block.
```

`transcribe` user prompt:

```
Transcribe this image exactly as shown, row by row: write one output line for each row of text in the image, with every character in it. {markers} Do not interpret, decode, fix or complete anything.

Reply with only the transcription in a single ```text code block.
```

with `{markers}` per style:
- `bracket-black`: "Include the line markers `[N:K]` wherever they appear."
- `bracket-red`: "Include the line markers `[N:K]` wherever they appear."
- `dots`: "Write each line marker as `[N:K]` with its two numbers."
- `badge`: "Write each line marker as `[N:K]` with its two numbers."
- `badge-k0`: "Write each line marker as `[N:K]` with its two numbers, writing K as 0 where it is not shown."

**Scoring:** `copy` with Phase 1's `score.py` (exact, line, content, indentation and character accuracy). On set 2, prediction and gold are both mapped to escape form first (each character the renderer escapes becomes its escape), so a real tab and `\t` count the same. `transcribe`: marker recall (multiset of `[N:K]` in the reply against the rows' markers), content ratio (`difflib` ratio of the text with markers and newlines removed) and rows ratio (reply rows / page rows). Checked: the gold answer scores perfectly in all 400 requests, and on set 2 also when written in escape form.

Commands:

```bash
cd packages/vtc/experiments/261207_graphic_markers
uv run python probe.py snippets
uv run python probe.py run --max-tasks 400 --workers 4 [--dry-run]
uv run python probe.py run --round 2 --max-tasks 640 --workers 4 [--dry-run]   # run alongside round 1
uv run python probe.py run --round 3 --fill on --max-tasks 474 --workers 4 [--dry-run]
uv run python probe.py run --round 3 --fill on --variants detailed --max-tasks 79 --workers 2
uv run python probe.py report      # out/report.md
uv run pytest experiments/261207_graphic_markers/test_stitch.py   # from packages/vtc
```

## Next round (user decision, 2026-12-08): question probe on Mini (effort high) and a Small L3 agent run with stitch pages

### Agent run: Inkling-2-Small, L3 k = 3, stitch pages (`stitch_model.py`, `agent.py`, `configs/l3k3-stitch-bb-fill-reuse-small.yaml`)

As `ladder-l3k3-pk10w60-reuse-small` (`../261207_render_ladder/`: Small, easy15, seed 2, free-Mini context cap of 65,536, reuse note, 5 workers, step limit 250) with only the drawing changed: every piece drawn by `stitch.render` (blue `[N:K]` markers, red short-row fill, every character drawable, DejaVu 10 px, 60 columns, 40 px cells). `StitchLadderModel` subclasses `InklingTinkerModel` and reuses `ladder_model.py`'s turn splitting, labels, break-even rule and caching (imported read-only); a piece stays text only below break-even or if a single line can't fit a page. Render config id in the records: `stitch-bracket-blue-fill-dejavu-10px-w60-c40` (not a `src` render config).

L3 system note (then the reuse note, as before):

```
Earlier turns of this conversation (your reasoning, your commands and their outputs) are shown as images in user messages, each starting with a label such as "Earlier turn 4:"; the last 3 turns stay as normal messages. Text may be shown as images in a packed format:
- Each line starts with a marker `[N:K]` drawn in blue (only blue brackets form markers; black brackets are part of the text). N is the line number within that piece (a reasoning, a message, a command or an output), counted from 1, K is how many spaces the line is indented by, and the text after the marker is the line without that indentation. A blank line is just its marker.
- Lines follow each other without line breaks: each marker after the first stands for one line break. When a row ends and the next row does not start with a marker, the text simply continues: join the two rows directly, adding nothing. When a row ends early, the rest of it is filled with a red block: nothing is missing there, the text continues at the start of the next row.
- Characters that cannot be drawn are shown as Python escape sequences in purple on a light purple background, for example `\t` for a tab, `\r` for a carriage return, `\x1b` for the escape character and `\u30fc` for `ー`: each purple unit stands for exactly one character. A black backslash is an ordinary backslash.
- The image has columns separated by thin vertical lines. Read a column top to bottom, then the next column. A text too long for one image continues in the next image.
```

**Offline check (same histories, $0):** all 676 prompts of `ladder-l3k3-pk10w60-reuse-small-s2` rebuilt with stitch pages and passed `template_model_input`'s processor-count assertion. Prompt tokens 7,085,112 against 7,350,832 with the old pages (0.964×); compaction at matched states 2.484× → **2.577×** (text mode recounted at 18,257,350; the run records 18,272,650). Slowest prompt build 0.38 s.

Commands (from `packages/vtc`):

```bash
uv run python experiments/261207_graphic_markers/agent.py run configs/l3k3-stitch-bb-fill-reuse-small.yaml --seed 2 --max-tasks 15 [--dry-run]
uv run python experiments/261207_graphic_markers/agent.py grade configs/l3k3-stitch-bb-fill-reuse-small.yaml --seed 2 --max-tasks 15
```

**Result (easy15, Tinker paid, seed 2; exploratory):**

| | Mini L0 (text) | Small L3, old pages | **Small L3, stitch pages** |
|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | **15 / 15** |
| Submitted / ContextOverflow | 15 / 0 | 15 / 0 | 15 / 0 |
| Compaction (matched states) | 1.000 | 2.486 | **2.786** |
| Peak as text / as rendered, per-instance median | 1 | 2.367 | 2.621 |
| Model calls | 534 | 676 | 880 |
| Completion tokens | 157,817 | 223,353 | 338,303 |
| Prompt tokens sent | 9,928,587 | 7,350,832 | 11,579,140 |
| Image tokens | 0 | 2,907,722 | 5,513,616 |
| Peak context, median | 27,744 | 11,809 | 13,069 |
| Mini L0 peak / this run's peak, per-instance median (range) | 1 | 2.348 (0.77–6.01) | 1.830 (0.29–4.39) |
| Instances peaking above 19,155 | 12 | 5 | 6 |
| `sed -n` commands | 82 | 223 | 304 |
| Turns whose reasoning says truncated / cut off / garbled (instances) | 5 (4) | 16 (6) | 35 (10) |
| Tinker (recorded tokens × listed prices, not a bill) | $0 | $0.92 | $1.33 |

First rendered run to resolve all 15, including `django__django-11848` (missed by Mini L0) and `django__django-13925`. Modal: sandboxes $0.42, grading $0.03 (wall time, not from a bill).

The pages compress more (2.79× at matched states, rendering-only peak 2.62×), as the offline rebuild predicted, but the trajectories got longer (880 calls vs 676), so the end-to-end peak reduction against Mini L0 fell to 1.83× and prompt tokens sent rose to 1.17× Mini L0. Per-instance calls swing both ways between the two runs (`scikit-learn__scikit-learn-14141` 32 → 113, `pytest-dev__pytest-7982` 61 → 154, but `django__django-13786` 63 → 37, `django__django-15851` 18 → 7), so with one seed the longer trajectories can't be put on the pages. Small never mentions the red blocks ("red block": 0 times in its reasoning); some "truncat…" hits are domain words (`TruncDate`), some are real misreads ("the earlier output line was `[1:4]def _hash(…` — truncated", "the image truncation" in `scikit-learn__scikit-learn-14141`).

**Why the stitch-pages trajectories got longer** (commands classified per run, same 15 instances, same seed):

| | Old pages | Stitch pages | Change |
|---|---|---|---|
| Commands | 709 | 902 | +193 |
| Upstream research (`pip download` of releases, GitHub API, changelogs, `git log`/`git show`) | 34 | 116 | +82 |
| `sed -n` re-reads inside a range already read more than 3 turns earlier (now an image) | 70 | 100 | +30 |
| Commands after the first edit | 445 | 545 | +100 |
| Outputs containing a tab / an ANSI code | 5 / 0 of 698 | 11 / 0 of 889 | |

- Not tabs or ANSI codes (the content that used to stay text): they are almost absent from these outputs. The 6.1% that used to stay text was Small's own reasoning with copied `[N:K]` markers.
- The upstream research sits in a few instances: `pytest-dev__pytest-7982` 10 → 50 (downloads the pytest 6.2.0 wheel and reads `_pytest/pathlib.py` from it), `django__django-13279` 7 → 20, `scikit-learn__scikit-learn-14141` 0 → 17 (after its fix at command 11: changelog and contributing-doc edits, pip downloads of scikit-learn 0.19.2 and 0.20.4, a GitHub API search), `django__django-13925` 0 → 13 (downloads Django 4.2.16, extracts it and reads `_check_default_pk`, the fixed code).
- Re-reads grew by 30, about a third more. The rest is post-fix polishing and verification. With one seed, none of it can be put on the pages with confidence.

**Sandboxes have internet access, and agents fetch the upstream project.** A run is counted when the agent fetched its own project from outside the sandbox and it succeeded: a `pip download`/`pip install` of the package by name (not `-e`), or `git clone`/`curl`/`wget` of its GitHub repository or PyPI files (`$TMPDIR/leak.py`-style scan of the trajectories):

| Run | Instances that fetched their own project |
|---|---|
| `baseline-l0-paid-s1` (Mini, text, the Phase 2 baseline) | **38 / 100** (34 of them resolved, against 50 of the other 62) |
| easy15 runs in `261207_render_ladder` and here | 0–5 / 15 each; this run 4 / 15 |

Fetched versions are often later than the instance's (Django 3.0.1, 3.2.0, 4.0, 4.2.16; pytest 6.2.0), which contain the reference fix. `django__django-13925`, missed by every earlier rendered run, resolved here after reading Django 4.2.16's code. This is a benchmark leak, not reading.

**Does the network explain the stitch run?** Largely. Per instance (R = resolved; network = commands using pip/curl/wget/git clone/GitHub; fetched = fetched its own project and succeeded): the stitch run's two extra resolves over the old-pages run, `django__django-11848` and `django__django-13925`, are both "fetched" (5 network commands each; 13925 read Django 4.2.16's fixed `_check_default_pk`), and so are its two biggest growers, `pytest-dev__pytest-7982` (12 network commands; 61 → 154 calls) and `scikit-learn__scikit-learn-14141` (11; 32 → 113). The old-pages run fetched its own project in no instance. So 15/15 against 13/15 says nothing about the pages.

**Reruns with the network blocked** (user decision; `agent.py` now also finds `ladder_model.LadderModel` in `../261207_render_ladder/`): `configs/offline-l0-free.yaml` and `configs/offline-l3k3-pk10w60-reuse-small.yaml`, the configs of `ladder-l0-free` and `ladder-l3k3-pk10w60-reuse-small` with `sandbox.block_network: true`, easy15, seed 2. A first attempt failed every instance before any model call (the task image wasn't passed to the offline class; fixed in `src`, tested) and is retried by the resumable runner.

**Mini L0 without network (`offline-l0-free-s2`): 14/15, the same instances as with network** (`ladder-l0-free-s2`; only `django__django-11848` missed in both). Calls 513 vs 534, completion 180,825 vs 157,817, prompt tokens 9,475,036 vs 9,928,587. The agent tried the network 10 times; every attempt failed (pip "Retrying … after connection" warnings) and it fetched its own project in no instance (with network: 2 instances, both resolved either way). On easy15, Mini L0's score doesn't depend on the network. Modal: sandboxes $0.19, grading $0.03 (wall time, not from a bill).

**Small L3 k = 3, old pages, reuse note, without network (`offline-l3k3-pk10w60-reuse-small-s2`): 14/15.**

| | Mini L0 offline | Small L3 with network | **Small L3 offline** |
|---|---|---|---|
| Resolved | 14 / 15 | 13 / 15 | **14 / 15** |
| Model calls | 513 | 676 | 878 |
| Completion tokens | 180,825 | 223,353 | 297,975 |
| Prompt tokens sent | 9,475,036 | 7,350,832 | 12,680,277 |
| Compaction (matched states) | 1.000 | 2.486 | 2.911 |
| Peak context, median | 26,896 | 11,809 | 11,809 |
| Mini L0 offline peak / this run's peak, per-instance median (range) | 1 | 2.320 (1.00–5.33) | 2.147 (0.92–5.33) |
| Network attempts / instances that fetched their own project | 10 / 0 | 17 / 0 | 11 / 0 |
| Tinker (recorded tokens × listed prices, not a bill) | $0 | $0.92 | $1.29 |

Only miss: `django__django-11848` (Mini L0 misses it too). `django__django-13925` resolved without the network this time (missed with it). Modal: sandboxes $0.32, grading $0.03 (wall time, not from a bill).

**Run-to-run variation in length is large.** The two Small L3 runs share config and seed and differ only where the network was used, yet calls went 676 → 878: `django__django-13363` 90 → 176 and `django__django-13925` 53 → 116, while instances that never touched the network repeated exactly (`django__django-11848` 19 and 19 calls, `scikit-learn__scikit-learn-14141` 32 and 32). Failed downloads don't explain it (11 attempts offline vs 17). So the stitch run's 880 calls are within this variation: "the new pages made trajectories longer" is not supported. Comparisons of calls and peaks between single runs need more seeds or more instances.

**Mini L0 offline with a no-internet note (`offline-l0-note-free-s2`, `notes_model.OfflineNoteModel`):** appended to the system prompt for the model only (trajectories keep the original):

> This environment has no internet access. Commands that download or fetch anything (pip install or download, curl, wget, git clone or fetch, GitHub, PyPI) will fail. Work only with the repository and the packages already installed.

| Mini L0, network blocked | Without the note | With the note |
|---|---|---|
| Resolved | 14 / 15 | 13 / 15 (also misses `django__django-13925`) |
| Network attempts | 10 | 1 |
| Model calls | 513 | 546 |
| Completion tokens | 180,825 | 195,314 |
| Prompt tokens sent | 9,475,036 | 11,724,383 |

The note stops the download attempts. The one-resolve difference is `django__django-13925`, which flipped both ways between the Small runs too, so within one seed's noise. Modal: sandboxes $0.19, grading $0.03 (wall time, not from a bill).

### Question probe (`qprobe.py`, Mini free, effort high, 16,384 tokens)

Four short exact-answer questions per snippet, the same in every condition (chosen with `random.Random(snippet id)`), on the 30 Python + 49 hard snippets:
1. line lookup: which line contains a 12-character piece of text, unique in the snippet, from inside a line (reads N);
2. indentation of a line (an indented one where there is one: 76% of snippets) (reads K);
3. copy the longest line (crosses a row break in every style);
4. copy the special line: the line with brackets, a tab, a control character or a missing glyph (hard set), a line with `[` (Python set); 77 of 79 snippets have one that isn't question 3's line.

Prompt (after the page images):

```
The {images} show lines {a}-{b} of {what}, in the format described in the system prompt. Answer four questions about it.

1. Which line number contains the text `{sub}`?
2. How many spaces is line {n2} indented by?
3. Copy line {n3} exactly, with its indentation.
4. Copy line {n4} exactly, with its indentation. Write each purple escape sequence as it is shown.

Reply in exactly this format, with nothing else:
1: <number>
2: <number>
3:
```text
<line {n3}>
```
4:
```text
<line {n4}>
```
```

Scoring: 1 and 2 exact integers (`1: <n>` / `2: <n>` lines); 3 and 4 the first two fenced blocks, exact after mapping both sides to escape form, plus content-only (ignoring indentation) and character accuracy. Perfect replies score 1.0 on every question in both character and escape form (158 of 158 checked).

Conditions (79 requests each, 632 in total, 388,706 prompt tokens): `bracket-black` (bracket-black, fill off, note round1), `bracket-blue` (bracket-blue, fill off, note base), `bracket-blue-fill` (bracket-blue, fill on, note base), `dots-blue-fill` (dots-blue, fill on, note base), `badge-bg-fill` (badge-bg, fill on, note base), `badge-bg-k0-fill` (badge-bg-k0, fill on, note base), `bracket-blue-fill-short` (bracket-blue, fill on, note short), `bracket-blue-fill-detailed` (bracket-blue, fill on, note detailed).

```bash
uv run python qprobe.py run --max-tasks 632 --workers 4 [--dry-run]
uv run python qprobe.py report    # out/qreport.md
```

## Results (2026-12-07/08, Inkling-2-Mini free, effort low; 1,593 requests, 0 errors, $0)

Full table: `out/report.md` (`probe.py report`). Copy scores below are means over the snippets; "hard" in rounds 1–2 is the 20-window set, in round 3 the 49-window set.

**Round 1** (400 requests):

| Style | Copy, Python: content / char | Copy, hard: content / char | Transcribe: marker recall / content ratio |
|---|---|---|---|
| `bracket-black` (= the L3 runs' pages) | 0.051 / 0.124 | 0.066 / 0.260 | 0.379 / 0.500 |
| `bracket-red` | 0.080 / 0.207 | 0.032 / 0.279 | 0.344 / 0.467 |
| `dots` | 0.040 / 0.128 | 0.040 / 0.246 | 0.000 / 0.503 |
| `badge` | 0.044 / 0.161 | 0.022 / 0.328 | 0.000 / 0.426 |
| `badge-k0` | 0.027 / 0.094 | 0.008 / 0.276 | 0.041 / 0.491 |

**Round 2** (640 requests; copy over all 50 snippets; without → with the red fill):

| Style | Copy content / char | Transcribe content ratio |
|---|---|---|
| `bracket-blue` | 0.067 / 0.246 → 0.076 / 0.252 | 0.477 → 0.515 |
| `dots-blue` | 0.019 / 0.148 → 0.027 / 0.191 | 0.458 → 0.446 |
| `badge-bg` | 0.019 / 0.175 → 0.021 / 0.189 | 0.496 → 0.413 |
| `badge-bg-k0` | 0.016 / 0.216 → 0.023 / 0.184 | 0.454 → 0.443 |

**Round 3** (`bracket-blue` with the fill, copy; 474 + 79 requests):

| Note | Python: content / char | Hard (49): content / char | Cut off at 8,192 tokens |
|---|---|---|---|
| `base` | 0.062 / 0.222 | 0.087 / 0.327 | 20/79 |
| `glossary` | 0.076 / 0.180 | 0.049 / 0.285 | 23/79 |
| `short` | 0.076 / 0.164 | 0.109 / 0.382 | 20/79 |
| `example` | 0.073 / 0.177 | 0.085 / 0.289 | 24/79 |
| `steps` | 0.076 / 0.188 | 0.086 / 0.334 | 20/79 |
| `why` | 0.062 / 0.165 | 0.070 / 0.311 | 25/79 |
| `detailed` | 0.053 / 0.168 | 0.105 / 0.356 | 20/79 |

Exact copies: 0 in every condition.

### Question probe result (stopped at 412 of 632 requests)

Stopped by me after 412 requests (5 of 8 conditions complete, `badge-bg-k0-fill` partial; `out/qreport.md`): at effort high Mini almost never finishes. 380 of 412 replies hit the 16,384-token limit (bracket-black: 26 of 30 Python, 48 of 49 hard). It transcribes the whole page in its reasoning (56,056 characters in one `bracket-blue-fill` reply) and then gives up ("Q4 as `(not legible)`? … Complete fabrication would be worse"). Scores are 0–0.1 on every question in every condition: no answer rather than wrong answers. It was also competing with the network-blocked Mini L0 rerun for the free variant's rate limit. Resumable (`qprobe.py run`) if ever wanted.

### Question probe at 12 px, line spacing 1.25 (`bracket-blue-fill-12px-ls125`, user decision, 79 requests, effort high)

`StitchConfig.line_spacing` added (row pitch = ceil((ascent + descent) × spacing); 1.0 reproduces earlier pages). Pages at 12 px / 1.25 cost 1.56× the image tokens of 10 px on these snippets (13,514 vs 8,677). Sample: `out/sample-12px-ls125.png`.

| Condition | Finished (not cut off at 16,384) | On finished replies: lookup / indentation / copy long line exact (char) / copy special line exact (char) |
|---|---|---|
| `bracket-black`, 10 px | 5 / 79 | 0.40 / 0.60 / 0.00 (0.21) / 0.20 (0.28) |
| `bracket-blue-fill`, 10 px | 7 / 79 | 0.29 / 0.57 / 0.14 (0.30) / 0.00 (0.27) |
| `bracket-blue-fill-12px-ls125` | **15 / 79** | **1.00 / 1.00 / 0.60 (0.99) / 0.53 (0.89)** |

Over all 79 (cut-off replies count as wrong): lookup 0.167 / 0.204 (Python / hard), indentation 0.167 / 0.204, against 0.000–0.067 at 10 px. Finished replies may be the easier snippets (selection), but at 12 px Mini reads markers, indentation and joined rows almost perfectly when it gets to answer; the budget, spent transcribing the page in its reasoning, is still the limit (64 of 79 cut off).

Compaction cost, offline on the Small L3 histories (`ladder-l3k3-pk10w60-reuse-small-s2`, every 3rd call, stitch pages, blue markers, fill): 10 px / 1.0 **2.565×**, 12 px / 1.25 **2.068×**.

### 12 px sweep: line spacing 1.0 and line shading (user decision)

Three more conditions on the same 79 snippets, questions and seeds, effort high, `bracket-blue` with the red fill at 12 px: `-ls100` (spacing 1.0), `-ls125-shade` and `-ls100-shade`. `StitchConfig.line_shading` puts every other **source line** on a pale yellow background `(255, 244, 190)`, all of its rows, so a change of background marks where a new line starts even mid-row (`out/sample-12px-ls100-shade.png`); off by default (earlier pages unchanged, 22 tests pass). With shading the note's line-flow bullet adds: "Lines alternate between a white and a pale yellow background; every row of a line has its line's background, so a change of background marks where a new line starts." Image tokens over the 79 snippets: 10 px 8,677; 12 px / 1.25 13,514; 12 px / 1.0 10,819 (shading costs nothing). The existing 12 px / 1.25 records' system prompts were checked identical to the rebuilt ones. 237 requests, free variant, 6 workers:

```bash
uv run python qprobe.py run --conditions bracket-blue-fill-12px-ls100,bracket-blue-fill-12px-ls125-shade,bracket-blue-fill-12px-ls100-shade --max-tasks 237 --workers 6
```

**Result** (Mini, 79 snippets each, effort high, 0 errors; resumed at 16 workers: 117 requests in 22 min 45 s, 11.7 s per request, against 24 s at 6 workers, no rate limiting):

| Mini, 12 px, `bracket-blue` + fill | Finished | All replies: lookup / indentation / copy long / copy special | Finished only |
|---|---|---|---|
| spacing 1.25 | **15** / 79 | **0.19 / 0.19 / 0.11 / 0.10** | 1.00 / 1.00 / 0.60 / 0.53 |
| spacing 1.25 + shading | 10 / 79 | 0.13 / 0.13 / 0.06 / 0.04 | 1.00 / 1.00 / 0.50 / 0.30 |
| spacing 1.0 | 6 / 79 | 0.08 / 0.08 / 0.00 / 0.01 | 1.00 / 1.00 / 0.00 / 0.17 |
| spacing 1.0 + shading | 2 / 79 | 0.03 / 0.01 / 0.00 / 0.01 | 1.00 / 0.50 / 0.00 / 0.50 |

Line shading doesn't help Mini and may hurt (fewer replies finish at both spacings). Which snippets finish is largely random: with and without shading at 1.25 only 3 snippets finish in both (12 only without, 7 only with), so differences of a few finished replies are noise; the 1.25 vs 1.0 gap (15 vs 6, and 10 vs 2 with shading) is the consistent one.

### Small at 12 px, spacing 1.0 (user decision; `qprobe.py --model small`, records in `out/qrecords-small/`)

Same 79 snippets, questions and seeds, effort high, 16 workers, Inkling-2-Small on Tinker (paid):

| Reader, 12 px, `bracket-blue` + fill | Finished | All replies: lookup / indentation / copy long exact (char) / copy special exact (char) | Finished replies only |
|---|---|---|---|
| Mini, spacing 1.25 | 15 / 79 | 0.19 / 0.19 / 0.11 (0.19) / 0.10 (0.17) | 1.00 / 1.00 / 0.60 / 0.53 |
| Mini, spacing 1.0 | 6 / 79 | 0.08 / 0.08 / 0.00 (0.07) / 0.01 (0.06) | 1.00 / 1.00 / 0.00 / 0.17 |
| **Small, spacing 1.0** | **35 / 79** | **0.43 / 0.42 / 0.19 (0.39) / 0.30 (0.41)** | 0.97 / 0.94 / 0.43 / 0.69 |

Small reads 12 px / 1.0 well enough to answer about half the time, and nearly always correctly when it does; it too spends most of its budget transcribing (median completion 16,384). Mini needs the 1.25 spacing. Tinker: $1.03 (47,292 prompt tokens × $0.30/M + 1,020,212 completion × $1.00/M, list prices, not a bill).

### Do Mini and Small share a vision encoder? (2026-12-08, from the Hub, no model download)

Same architecture, near-identical backbone, separately trained projector. Read from the safetensors headers (`HfApi.get_safetensors_metadata`) and a few tensors fetched with HTTP range requests, Mini at our pinned revision, Small at `main`:
- `model.visual.backbone` (420 tensors, a ViT): identical shapes and dtypes in both; weights close but not equal: cosine similarity 0.9993–0.9999, relative difference 1.7–4.0% (patch embedding, `layers.0.ln_1`, `layers.12.ln_1`).
- `model.visual.proj_in`: same shape, unrelated weights (cosine −0.0002).
- `model.visual.proj_out`: Mini 2304 × 4096, Small 4608 × 4096 (each model's hidden size).
- `config.json` `vision_config`: equal except fields Small's file leaves out (`model_type`, `text_hidden_size` = 2304 in Mini).

So both see pages through practically the same visual features; the gap between them is on the projector and language-model side, which is what fine-tuning Mini (LoRA) can reach.

### Each old turn as one image (`turn_model.py`, user decision) and what it compresses to (offline, $0)

`turn_model.prepare_l3_whole`: every turn older than the last k becomes one user message holding only page images. Its reasoning, message, tool calls, outputs and environment messages are **sections** of one stitched page, each under a header drawn white on dark gray `(60, 60, 60)` that always starts a new row (`stitch.encode_sections`, `wrap` breaks before a header): `TURN n · REASONING` (the first header also names the turn: a header of its own wasted a whole row), `MESSAGE`, `BASH CALL`, `OUTPUT (exit N)`, `OUTPUT START (exit N)` / `OUTPUT END` for head/tail outputs, `NOTE` for anything else in the observation (warnings, elision notes), `ENVIRONMENT`. Within a section lines are numbered from 1 with the usual markers, fill and escapes. The exit code moves from the `<returncode>` tag into the header; the output tags disappear. A turn stays text (`HEADER:` + lines) only if its pages would cost at least as much as that text. Page search is now exponential + binary (more entries never take fewer rows); multi-page output is still pixel-identical to `src`'s `render_packed` (30/30 snippets × 6 = 360 lines each). Sample: `out/sample-whole-turn.png`. Tests: `test_turn_model.py` (3) and two more in `test_stitch.py` (sections round-trip; every header starts a row); 27 pass.

L3 note for whole turns (`note_whole`, then the format description with N "the line number within its section, counted from 1"):

> Earlier turns of this conversation (your reasoning, messages, commands and their outputs) are shown as images in user messages, one turn per message; the last 3 turns stay as normal messages. Each turn is divided into sections, each starting with a header in white on dark gray that always starts a new row; the first one also names the turn, such as TURN 4 · REASONING. The sections are REASONING (your reasoning), MESSAGE (your message), BASH CALL (a command you ran), OUTPUT (exit N) (its output and exit code), OUTPUT START and OUTPUT END (the beginning and the end of an output too long to show whole), NOTE (a note about that output), ENVIRONMENT (a message from the environment). A section may be empty.

`compare_compaction.py out/runs/offline-l3k3-pk10w60-reuse-small-s2 --every 2` (the network-blocked Small L3 run's histories, k = 3, reuse note in all; text mode 18,410,834 tokens):

| Old turns drawn as | Compaction | Peak ratio, per-instance median | System + note / issue / old turns / last 3 turns |
|---|---|---|---|
| A: old pages (src packed, 10 px, per piece; what the run used) | 2.904 | 2.331 | 2.6% / 11.2% / 69.9% / 16.2% |
| B: stitch per piece, 12 px / 1.25, blue markers, fill | 2.301 | 1.993 | 3.0% / 8.9% / 75.3% / 12.9% |
| **C: whole turn, 12 px / 1.25 (Mini's layout)** | **2.686** | **2.357** | 4.2% / 10.4% / 70.4% / 15.0% |
| **D: whole turn, 10 px / 1.0** | **3.638** | **2.978** | 5.7% / 14.0% / 59.9% / 20.3% |

Whole turns recover most of what 12 px / 1.25 costs (2.30× per piece → 2.69×, A was 2.90×), and at 10 px / 1.0 they reach 3.64×. Old turns are still 60–75% of the prompt (as images), the issue 10–14%, the last 3 turns 13–20%.

### Page shapes for whole turns (`page_shapes.py`, offline, $0)

Samples (12 px / 1.25, `django__django-11119` of the network-blocked Small run): `out/showcase-short-0.png` (turn 24, a `BASH CALL` and its one-line output: one 440 × 80 page, 25 image tokens vs 56 as text) and `out/showcase-long-0.png` (turn 7, a 200-line `sed` output: one 880 × 960 page with two columns, 531 image tokens vs 1,636 as text).

Is one image per turn worth it, or would splitting or reshaping be cheaper? All 818 distinct old turns of `offline-l3k3-pk10w60-reuse-small-s2` (k = 3), weighted by the calls they appear in (35,621 appearances), paginated without drawing; the geometry reproduces the renderer's token cost on all 52 turns of `django__django-11119`. 12 px / 1.25, blue markers, fill:

| Strategy | Image tokens vs current | Pages per turn |
|---|---|---|
| current: 60 characters per row, a page as large as fits, fewest columns | 1.000 (9,680,042) | 1.00 |
| one column per page (long turns split over pages) | 1.000 | 1.12 |
| pages at most 900 px high | 1.018 | 1.01 |
| column count chosen for fewest tokens | 1.000 | 1.00 |
| column width chosen per turn from 40, 50, 60, 70, 80, 100, 120 characters | 0.970 | 1.00 |
| width per turn + cheapest column count | 0.969 | 1.00 |

One image per turn is right: splitting into smaller pages never helps (the 900 px cap costs 1.8% more: more pages, more rounding and per-image tokens), and a multi-column page wastes little because rows are split evenly across its columns (`per_column = ceil(rows / columns)`), so no column is left mostly empty. Choosing the column width per turn saves 3% of image tokens (about 2% of the prompt, old turns being about 70% of it): not built into the renderer yet.

### Spread gutters, a showcase with reasoning, and the whole-turn Small runs

**Spread gutters** (user suggestion): a page's width is rounded up to whole 40 px cells, which left a blank strip on the right: at 12 px / 60 characters 12 px for one column, 18 for two, 24 for three, 30 for four (1.1–1.7 characters per column, too little for more text). `StitchConfig.spread_gutter` gives that slack to the gaps between columns on multi-column pages (two columns: 32 px gap instead of 14, the separator line in its middle); single-column pages keep it as a right margin. Off by default (earlier pages unchanged), on in `WholeTurnModel`. Samples: `out/showcase-long-gutter.png` (turn 7 of `django__django-11119`, two columns) and `out/showcase-full-0.png` (turn 32: `TURN 32 · REASONING`, `BASH CALL`, `OUTPUT (exit 0)`; one 440 × 1,400 page, 388 image tokens vs 1,290 as text).

**Agent runs (user decision):** `configs/offline-l3k3-whole12-reuse-small.yaml`: Inkling-2-Small, L3 k = 3, network blocked, old turns as whole-turn images (`turn_model.WholeTurnModel`: 12 px / 1.25, blue markers, red fill, spread gutters) with the reuse note and the no-internet note; seeds 2 and 3, 15 workers (every easy15 instance at once). Against `offline-l3k3-pk10w60-reuse-small-s2` the drawing and the no-internet note both change. Offline check before launch: 8 prompts of `pytest-dev__pytest-7982` built through the model and passed `template_model_input` (67 old turns rendered, 0 kept as text). Estimated Tinker cost $1.3–1.6 per seed (the old-pages offline run: $1.29).

**Result (easy15, network blocked, exploratory):**

| | Mini L0 (text), s2 | Small L3 old pages, s2 | **Small L3 whole turn 12 px, s2** | **s3** |
|---|---|---|---|---|
| Resolved | 14 / 15 | 14 / 15 | 13 / 15 | 14 / 15 |
| Misses | `11848` | `11848` | `11848`, `13925` | `11848` |
| Model calls | 513 | 878 | 571 | 478 |
| Completion tokens | 180,825 | 297,975 | 178,197 | 161,977 |
| Prompt tokens sent | 9,475,036 | 12,680,277 | 5,226,100 | 4,089,504 |
| Compaction (matched states) | 1.000 | 2.911 | 2.170 | 2.095 |
| Peak context, median | 26,896 | 11,809 | 11,608 | 9,815 |
| Mini L0 peak / this run's peak, per-instance median (range) | 1 | 2.15 (0.92–5.33) | 2.20 (1.23–3.72) | 2.65 (1.48–3.86) |
| Instances peaking above 19,155 (H200 row limit) | 13 | 4 | 2 | 1 |
| `sed -n` commands | 81 | 305 | 159 | 113 |
| Network attempts | 10 | 11 | 1 | 1 |
| Tinker (recorded tokens × listed prices, not a bill) | $0 | $1.29 | $0.71 | $0.60 |

Both seeds resolve as many as the old pages or one fewer (`django__django-13925`, the instance that flips between runs), with far shorter trajectories: 571 and 478 calls (Mini's text run 513, old pages 878), half the `sed -n` re-reads, and prompt tokens sent 0.55× and 0.43× Mini's text run. Every instance peaks below Mini's text-run peak (lowest ratio 1.23); 1–2 instances peak above what H200 trains, against 13 for Mini L0. Compaction at matched states (2.1–2.2×) is below the 2.69× offline estimate on the old-pages histories because these trajectories are shorter (less old history per call). The no-internet note held network attempts to 1 per run. Confounded: drawing and the no-internet note changed together. Modal: sandboxes $0.30 and $0.26, grading $0.04 and $0.03 (wall time, not from a bill).

### Markers and the red fill at 12 px / 1.25 (Mini, 395 requests, 24 workers, $0)

Same 79 snippets, questions and seeds, effort high, base note; 0 errors; 395 requests in 61 min 32 s (9.35 s per request at 24 workers, vs 11.7 at 16; no rate limiting).

| Mini, 12 px / 1.25 | Finished | All replies: lookup / indentation / copy long / copy special | Finished only |
|---|---|---|---|
| `bracket-blue` + fill | 15 / 79 | 0.19 / 0.19 / 0.11 / 0.10 | 1.00 / 1.00 / 0.60 / 0.53 |
| `bracket-blue`, no fill | 19 / 79 | 0.25 / 0.25 / 0.16 / 0.15 | 1.00 / 1.00 / 0.68 / 0.63 |
| `bracket-black` + fill | 17 / 79 | 0.22 / 0.22 / 0.11 / 0.11 | 1.00 / 1.00 / 0.53 / 0.53 |
| `dots-blue` + fill | 3 / 79 | 0.04 / 0.04 / 0.03 / 0.01 | 1.00 / 1.00 / 0.67 / 0.33 |
| `badge-bg` + fill | 2 / 79 | 0.03 / 0.03 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |
| `badge-bg-k0` + fill | 2 / 79 | 0.03 / 0.03 / 0.00 / 0.00 | 1.00 / 1.00 / 0.00 / 0.00 |

**Markers: brackets win clearly.** Mini finishes 15–19 of 79 with `[N:K]` brackets (blue or black) and 2–3 with dots or badges; the graphic markers save cells but Mini can't use them zero-shot. **Red fill: no measurable effect** (15 with, 19 without, inside the run-to-run randomness of which snippets finish: at 1.25 only 3 of 22 finished in both of two runs); it neither clearly helps nor hurts. Blue vs black brackets: no difference here; blue keeps markers apart from content brackets by design.

### How many spaces we draw, and compressing runs of them (`spaces.py`, offline, $0)

Old turns of both whole-turn Small runs (`offline-l3k3-whole12-reuse-small-s2`, `-s3`; 929 distinct turns, 18,794 appearances), 12 px / 1.25, pages recomputed with the renderer's geometry. The recomputed image tokens (4,651,786) are within 1.2% of what the runs recorded (4,595,404; the difference is turns kept as text below break-even, not modelled here).

| | Cells |
|---|---|
| Characters drawn inside lines (markers excluded) | 41,891,155 |
| Spaces inside lines | 4,595,108 (11.0%) |
| of which in runs of 2 or more | 788,739 (1.9%), in 98,799 runs |
| Leading spaces, already folded into K (not drawn) | 4,451,629 |

Replacing every run of 2+ spaces inside a line with one unit: as a styled number (`12`) image tokens 0.986× (−1.4%); as a bracketed number (`{12}`) 0.990× (−1.0%). Image tokens are about half of these runs' prompts (4,595,404 of 9,315,604), so about 0.5–0.7% of the prompt: not worth another rule in the note. Most spaces are single spaces between words; the large runs (indentation) are already free through K.

### Whole-turn Small on 20 harder instances (user decision)

`swebench-verified-100-rest20.yaml`: 20 of the 85 instances of `swebench-verified-100` outside easy15, `random.Random(20261208).sample(rest, 20)` (8 django, 5 sphinx, 2 requests, 1 each of matplotlib, xarray, pytest, scikit-learn, sympy); median text-mode peak 60,427 tokens in Mini's paid baseline, 9 of 20 above 65,536. Config `configs/offline-l3k3-whole12-reuse-small-rest20.yaml` = the easy15 whole-turn config on this subset, 20 workers; seeds 2 and 3. Estimated $2.98–3.61 of Tinker per seed (each instance's baseline tokens at Small's prices, scaled by the easy15 whole-turn-vs-Mini-L0 ratios: uncached prompt ×2.5–3.0, cached ×0.32–0.43, completion ×0.90–0.99).

**Result (seeds 2 and 3, network blocked, exploratory):**

| 20 harder instances | Mini paid baseline (`baseline-l0-paid-s1`, text, network on, 262k context) | Small whole turn, s2 | s3 |
|---|---|---|---|
| Resolved | 18 / 20 | 12 / 20 | 8 / 20 |
| Submitted / timed out (`TimeExceeded`) | 20 / 0 | 13 / 7 | 9 / 11 |
| Resolved among submitted | | 12 of 13 | 8 of 9 |
| Compaction, matched states (all / submitted only) | 1 | 2.543 / 2.353 | 2.460 / 2.345 |
| Own peak as text / as rendered, per-instance median | 1 | 2.72 | 2.67 |
| Mini baseline peak / this run's peak, submitted, per-instance median (range) | 1 | 2.38 (1.44–5.69) | 2.39 (1.64–5.20) |
| Instances peaking above 19,155 / 50,048 (H200 / B300 row limits) | | 14 / 0 | 14 / 0 |
| Tinker (recorded tokens × listed prices, not a bill) | | $2.52 | $2.27 |

**The misses are mostly time-outs, not failures:** 7 and 11 instances hit the 3,300 s wall-time limit (set to fit the sandbox's 3,600 s lifetime) with no patch; where Small submitted, it resolved 20 of 22. Sampling is about 95% of each instance's wall time, and latency per call grows with the trajectory: `django__django-15098`'s first calls took about 3 s, its last about 45 s (prompt 31,678 tokens with many page images, replies up to 2,155 tokens); median per call 33.5 s, against 7.6–8.0 s on easy15. Harder instances take 80–100 calls, so they run out of time. Timed-out instances: `django__django-10554`, `-11555`, `-15098`, `sphinx-doc__sphinx-10614`, `-8265`, `sympy__sympy-13878` in both seeds, plus `django__django-15380` (s2) and `django__django-13449`, `-14315`, `-16136`, `sphinx-doc__sphinx-8120`, `-8593` (s3). Modal: sandboxes $2.53 and $2.88, grading $0.05 and $0.04 (wall time, not from a bill).

Compression holds on harder instances: about 2.35× at matched states and about 2.4× lower peak context than Mini's text baseline on the same instances. 14 of 20 still peak above what H200 trains; none above B300's limit.

## Conclusion

- **Copying 15 lines back from full packed 10 px pages is at the floor for Inkling-2-Mini, whatever the marker, colour, fill or note:** content accuracy 0.02–0.11, no exact copy anywhere. The replies say so themselves (`bracket-black`: "This is hopeless exact … Final with best effort"; `badge`: "I cannot invent exact … output visible fragments"). Phase 1 found the same for full packed on Mini (content 0.056 at 10 px). At this floor the differences between conditions (a few hundredths) are noise: **this probe cannot rank marker styles, the fill or the notes.** The agent still worked on these pages at L1 k = 3 (13/15), because it reads pages for the gist and re-reads in text what it must copy.
- Transcription marker recall (0.34–0.39 for brackets, about 0 for dots and badges) measures whether the model re-writes a graphic marker as `[N:K]` text, not whether it understood it; not a fair comparison across shapes.
- What stands: the renderer (every character drawable, no refused piece, exact round trip, 22 tests), the marker-cost measurements (a badge saves 6–9% of cells), and the edge-space and row-fill analysis.
- **The short-question probe at effort high fails the same way:** Mini transcribes the whole page in its reasoning and runs out of tokens (380 of 412 replies cut off at 16,384). Mini cannot read 10 px full packed pages precisely in isolation, whatever the marker, fill or note; readback on Mini can't choose between them. The choice has to come from agent runs (with the network blocked) or from a reader that can read these pages (Small).
