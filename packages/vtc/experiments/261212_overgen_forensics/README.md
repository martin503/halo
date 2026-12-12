# 261212_overgen_forensics: where do the fine-tuned checkpoints' extra calls go?

**Question:** grouped 62 uses about 1.6× the teacher's calls on final50, and every later checkpoint uses more still. Is the excess longer reasoning, or extra calls? If calls, are they caused by reading the pages (misreads, re-reading, edits that fail on exact strings)?

**Answer (exploratory, offline, $0):**
- **Turns aren't longer; there are more of them.** On the 40 easy final50 tasks, completion tokens per call are 407–449 for grouped 62, 421 for the teacher and 457–470 for base L0.
- **The extra calls go to reading.**
  - grouped 62 re-reads, about 4–5× as often as the teacher, ranges it already viewed whose output is now packed into pages.
  - It writes exact-string edits that fail because the old string isn't in the file (whitespace, line wrapping, indentation); the teacher has none.
  - It greps for names that appear nowhere it has looked.
  - Its reasoning says "re-read" and "exact text" more often.
- **Re-reading packed content is the axis that moves across checkpoints:** base on images 155, full13 30, grouped 62 13, full65 39 (easy15, 13 instances); cont62 69 against grouped 62's 14 (30mEval, 16 instances).

Git `0395c53b`, dirty tree (`src/` diffs are serving/eval code, not read here). Reads only `runs/*/trajectories` and `runs/*/records`.

## What was run

`uv run python experiments/261212_overgen_forensics/forensics.py` (tables below); `samples.py` and `edits.py` print random samples of re-reads and failed edits.

Heuristics, per agent turn t (1-based) and each command in it:
- **Packed:** turn j's output is packed into pages at turn t if `j <= packed_turn_count(t, 8)` (`vtc.context.whole_turn`; for t ≤ 8 nothing is packed, then 7 more turns every 7 turns). The same schedule is applied to L0 as a counterfactual and to the teacher (page text instead of images).
- **Category:** regex on the command after a leading `cd X &&`:
  - edit: `sed -i`, `cat >`, `> *.py`, `python - <<`, `patch`, `git apply`;
  - view: `sed -n`, `cat`, `head`, `tail`, `nl`, `less`, `awk`;
  - search: `grep`, `rg`, `find`, `ls`, `git grep|log|show`;
  - test: `pytest`, `runtests`, `tests/`;
  - otherwise python or other.
- **Re-read:** a view range (`sed -n a,bp f`, `nl f | sed -n a,bp`, `head -n N f`, whole-file `cat f`) that overlaps an earlier view of the same file (last two path parts) by ≥ 50% of the new range. Earlier views whose output was truncated (`<output_head>`, `elided`) don't count. Split by whether the most recent such earlier view is packed at t.
- **Failed exact-string edit:** the command has `.replace(` or `sed -i`, its first line doesn't touch `/tmp/`, and its output has `AssertionError`, `not found`, `no match`, `did not match`, `count 0`, `0 occurrences` or `not in src|content|text|s`. Noisy: in 8 random samples, about 5 were real string misses ("the old string didn't match (probably different indentation)", "different line wrapping", "whitespace mismatch"). The rest were test assertions in the same command.
- **Empty grep:** a `grep`, `rg` or `git grep` with an empty `<output>`. Its pattern alternatives are split into identifiers (≥ 4 characters, keywords removed) and checked against the identifiers in the issue and in all earlier tool outputs:
  - seen exactly (wrong place or flags);
  - near miss (Levenshtein ≤ 2 or equal ignoring case and underscores; length ≥ 5) of a name visible as text, or of a name seen only in packed turns;
  - never seen (a guessed name).
- **Reasoning markers:** regex counts of turns whose reasoning mentions "re-read / look again", "exact line|text|content|code|name|…", "image|page|rendered|packed", or "hard to read / unclear / not sure what".

## Results

final50, 40 easy instances. Teacher = page text W = 8 on Tinker (free run, the paid 150k rerun for overflows). g62 = grouped 62, images W = 8, B300 vLLM. L0 = base Mini, text, B300 vLLM.

| | teacher | g62 s1 | g62 s2 | g62 s3 | L0 s1 | L0 s2 | L0 s3 |
|---|---|---|---|---|---|---|---|
| calls | 1,187 | 1,938 | 1,916 | 2,082 | 1,398 | 1,447 | 1,429 |
| view commands | 332 | 571 | 566 | 592 | 340 | 344 | 340 |
| re-reads of packed content | 46 | 187 | 220 | 199 | 39 | 31 | 25 |
| re-reads of text content | 8 | 30 | 28 | 26 | 9 | 9 | 8 |
| failed exact-string edits | 0 | 27 | 22 | 22 | 1 | 3 | 3 |
| greps, empty | 244, 10 | 465, 58 | 438, 62 | 442, 46 | 279, 15 | 310, 24 | 306, 20 |
| empty grep: guessed name | 0 | 10 | 24 | 12 | 1 | 1 | 1 |
| empty grep: near miss of a packed-only name | 0 | 1 | 4 | 7 | 0 | 1 | 0 |
| reasoning says re-read | 12 | 80 | 83 | 107 | 26 | 28 | 19 |
| reasoning says exact text | 35 | 76 | 62 | 68 | 18 | 17 | 17 |

The excess is concentrated: 5 instances carry 55% of grouped 62's excess calls over the teacher, 10 carry 74% (`django-11400`: 184 calls on average against 34). Median per-instance ratio: g62 / L0 1.23, g62 / teacher 1.41, L0 / teacher 1.14. The teacher sample is biased short, because final50 was selected on it finishing.

Across checkpoints (one draw each; same backend within a table):

| easy15, 13 instances | base on images (Modal) | full13 (Modal) | g62 (Daytona) | full65 (Daytona) |
|---|---|---|---|---|
| calls | 713 | 455 | 367 | 626 |
| re-reads of packed content | 155 | 30 | 13 | 39 |
| reasoning says re-read | 12 | 17 | 4 | 22 |

| 30mEval, Daytona | g62 orig | later checkpoint | g62 redraw (s2) |
|---|---|---|---|
| cont62 (16 inst.): calls | 431 | 683 | |
| cont62: re-reads of packed | 14 | 69 | |
| cont122 (13 inst.): calls | 343 | 422 | |
| cont122: re-reads of packed | 12 | 32 | |
| warmA (12 inst.): calls | 321 | 345 | 314 |
| warmA: re-reads of packed | 11 | 14 | 11 |

warmA's excess (+38% completion tokens against the redraw) is mostly in tokens per call (380 against 300), not calls, unlike cont62, cont122 and full65.

Typical chains (grouped 62 s2):
- `django-16082` T33: "No `_get_internal_type` in the codebase? But the code at line 480 uses `self.lhs._output_field_or_none.get_internal_type()`. Wait, maybe I misread. Let me check exactly lines 477-487 again."
- After a failed edit: "The string replacement failed due to whitespace mismatch. Let me view exact lines 180-195 of unitsystem.py."
- Before editing: "Let me look at the current code once more". 57 of the 241 packed re-reads in s2 are followed by an edit within 2 turns.

## Conclusion

The overgeneration is a reading problem: the student can't take exact strings (indentation, wrapping, names) from pages, so it re-reads before and after edits. The behaviour that varies between checkpoints is how much the model re-reads packed content. Runs about grouped 62's length (full65 on the same data, cont62 from grouped 31) re-read 3–5× more. So training length alone doesn't explain the regressions. Candidate levers: reading rows that train exact copies from pages (indentation from `[N:K]`, row-wrapped lines), and a seed replicate of grouped 62 to see how much of its advantage is the draw.
