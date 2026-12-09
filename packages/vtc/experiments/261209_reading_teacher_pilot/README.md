# Reading-task teacher pilot: can Mini write CAPS targets from a text version of the context?

**Question.** Reading-task SFT targets follow CAPS (user decision, 2026-12-09): Mini answers a question on a text version of an agent context, the reply is kept if the answer is exactly right, and the row trains Mini on the rendered version. How often does Mini get it right on the text (yield), how long is its reasoning, and how does it compare with Mini answering on the images?

**Setup.** Exploratory, free variant (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), effort high, temperature 1.0, `max_tokens` 16,384 (capped so prompt + reply ≤ 65,536), seed from sha256 of the question id. `src/` at `710c6d09`, clean tree. $0. 2026-12-09.

- **Contexts:** Mini's own text trajectories of easy15 (`261209_task_env/out/runs/modal-l0-free-taskenv-s2`), cut at the latest call whose prompt fits under 49,152 tokens in all three conditions, with ≥ 7 rendered turns. Built like the agent's W = 8 prompt (`block_model.BlockTurnModel.prepare` with `261209_task_env/configs/daytona-l3w8-small.yaml`: whole-turn pages, 12 px / 1.25, blue `[N:K]`, red fill, reuse and no-internet notes, bash tool declared). 15 contexts, 7–49 rendered turns; prompts 4.8k–16.6k tokens as images, 12.2k–48.2k as marker text, 9.6k–38.0k as plain text.
- **Conditions** (same context and question):
  - `image`: the agent's prompt as is.
  - `marker_text`: each image message replaced by its pages' rows as text, one row per line, `=== next image ===` between pages, headers as `<<HEADER>>`, escapes as plain text (pages split and rows wrapped exactly as `stitch.render_entries` does; 35 turns checked: rows decode to the original lines, page counts equal the drawn pages). System prompt gets: "In this conversation those images are given as their text instead: each line of such a message is one row of an image, a line `=== next image ===` separates images, section headers are written as <<HEADER>>, and escape sequences are written as plain text."
  - `plain_text`: each image message replaced by `turn_model.as_text(sections)` (`HEADER:` then the lines), the form a turn takes when it isn't rendered. System prompt gets: "In this conversation those earlier turns are given as text instead of images: each section is its header followed by a colon, then its lines as they are, without markers."
- **Questions** (`pilot.py: candidate_questions`), about rendered turns only, 4 kinds per context drawn with `random.Random(20261209)`, 60 in all: `exit_code` (12; turns with one output), `command` (10; one-line bash call, 10–150 chars, copy exactly), `find_turn` (13; an output line ≥ 20 chars that occurs once among the rendered turns' lines), `indent` (12; leading spaces of such a line, > 0), `line_after` (13; copy the line after such a line exactly, leading spaces included). The question is a final user message followed by: "Answer from the conversation above, without running any command. Reply with only the answer inside one ```text code block."
- **Scoring:** first fenced block; numbers by the first integer; `command` exact after strip; `line_after` exact.
- Commands: `pilot.py build`, then `pilot.py run --condition {plain_text,marker_text,image} --model mini --workers 16`, then `pilot.py score`; with `SSL_CERT_FILE=<venv>/certifi/cacert.pem MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1`.

## Results

| Condition | Correct | exit_code | command | find_turn | indent | line_after | Median completion (correct) | Cut at 16,384 | Tool call instead |
|---|---|---|---|---|---|---|---|---|---|
| image | 33/60 (0.55) | 12/12 | 3/10 | 8/13 | 8/12 | 2/13 | 3,191 | 3 | 3 |
| marker_text | **54/60 (0.90)** | 12/12 | 9/10 | 12/13 | 12/12 | 9/13 | **526.5** | 1 | 0 |
| plain_text | 54/60 (0.90) | 12/12 | 9/10 | 11/13 | 12/12 | 10/13 | 437.5 | 2 | 0 |

Median completion over all replies: image 4,602, marker text 568.5, plain text 457. `indent` costs more on marker text (median 1,622.5) than on plain text (512).

**The misses in the text conditions:**
- 3 `line_after` questions are flawed: the gold line carries a `grep -n`/`-A` prefix (`447:`, `300-`, `…/reverse_related.py-37-`) and Mini, in both text conditions, copied the code without it. Excluding them: marker text 54/57, plain text 54/57.
- Marker text, real errors: a wrong turn (4 for 6, 206 tokens); a wrong line (`# stratify for classification` instead of `207:            self.train_score_ = []`); a command with `|ERROR` dropped from `grep -E "^(OK|FAILED|Ran|ERROR)"`; one reply cut at 16,384.
- Plain text: a wrong turn (1 for 2); two replies cut at 16,384.

**What the text-teacher reasoning looks like** (counts of replies whose thinking matches): marker text quotes `[N:K]` rows in 54/60 and says "the text" in 14; plain text never quotes markers. Marker-text reasoning quotes the `<<HEADER>>` notation, which exists only in the text version (on the page a header is white on dark gray). Some correct replies reach the answer through wrong quotes: an `indent` reply (1,317 tokens) quotes rows with made-up markers (`[8:0]`, `[32:...]`) from the wrong output before answering correctly. Image-condition reasoning mentions transcribing in 22/60.

## Conclusion

- **CAPS yield is high:** 54/57 valid questions correct from marker text, with a median of 526.5 completion tokens per correct reply, against 3,191 when Mini reads the images (0.55 correct). Those targets teach answering from the page with about a sixth of the reasoning Mini uses now.
- Marker text and plain text are equally accurate. Marker text's reasoning refers to the rows and markers the student will see; plain text's refers to a layout the student never sees. Proposed: marker text as the teacher input.
- Problems to fix before generating at scale:
  1. Headers in the teacher text should be written so that quotes of them don't name a notation absent from the page (e.g. the bare header text on its own row), or such quotes stripped.
  2. Right answers with wrong quotes: check that every row fragment the reasoning quotes occurs in the context's page text, and drop the reply otherwise (automatic, no model call).
  3. A length cap on kept reasoning (agent turns' p90 is about 700 completion tokens; `261209_transcription_check`).
  4. Questions about grep output must say whether the `N:`/`N-` prefix is part of the line.
- Mini on images fails mostly at exact copying (`command` 3/10, `line_after` 2/13), which is what targets from text would supervise. Whether LoRA on the text tower's attention can teach that is the open risk (frozen vision encoder and projector).
