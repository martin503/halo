# Caveman's tool-output compressors on our training rows

**Question (user idea).** [caveman](https://github.com/JuliusBrussee/caveman) has, besides its terse-writing skill (tested in `experiments/261209_caveman/`: shorter trajectories on Small, no per-step gain, not adopted), an Engine that compresses tool outputs. How many tokens would it save on our Mini training samples?

**What the Engine is.** Go library and CLI (Apache-2.0, `engine/`), 16 type-specific compressors (JSON, logs, test reports, code, diffs, search results, text, HTML, tables, config, terminal output, …). Lossy but meant to be recoverable: it stores the original locally (CCR) and an agent can `retrieve` it; if a result isn't smaller (its `o200k_base` estimate) it passes the input through. The model sees no marker where content was cut (the handle is only in the stderr report). Our harness has no retrieve tool, so here it's plain lossy compression.

**Binary.** Release `bin-v5.1.0` (published 2026-11-30), `caveman-engine_darwin_arm64`, sha256 `47e4a176fdefbd373c385d89954155f013e384f06c5a1f0ab7f31ea75d2803a0`, checked against the release's `checksums.txt`, whose sigstore message signature verified (`openssl dgst -sha256 -verify`) against the public key in `packages/shared/binary-installer/release.generated.mjs` (repo at `c5fea1e0`). Run offline in the Claude Code sandbox with `HOME=$TMPDIR/cave-home` (its CCR store goes to `$HOME/.caveman`); default options, `compress` with automatic type detection.

**What was run** (offline, $0; `src/` at `deeb5899`, dirty tree, nothing measured depends on the uncommitted code). From `packages/vtc/` with `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1`:

```
uv run python experiments/261211_caveman_tools/measure.py --engine $TMPDIR/dl/cavebin/caveman-engine_darwin_arm64 --n 20
uv run python experiments/261211_caveman_tools/analyze.py
```

- Sample: `random.Random("20261211:caveman-tools")`, 20 resolved easy trajectories (from `pilot50-mini-pagetext-w8-free-s1` + `batch200-mini-pagetext-w8-free-s1`, in that order, graded resolved, sorted by instance id) and 20 resolved medium (`pilot50-mini-pagetext-w8-paid200k-s1` + `batch200-mini-pagetext-w8-paid150k-s1`): 40 trajectories, 1,619 tool outputs, 230 W = 8 blocks.
- Each tool message: the `<returncode>…</returncode><output>` wrapper is kept, only the output body goes through `caveman-engine compress`. Tool-output tokens counted with the Inkling tokenizer (`count_text_tokens`).
- At the last call of each W = 8 block (the call an SFT row trains on), the prompt is rebuilt from the original and from the compressed history in plain text (L0), page text (`whole_turn.prepare(..., 'text', ...)`, how Mini generates) and images (`'images'`, the SFT row), counted by `template_model_input` (Inkling processor). The original page-text rebuild equals the recorded `prompt_tokens` on all 230 (asserted).

## Results

| | Before | After | After / before |
|---|---|---|---|
| Tool-output tokens (1,619 outputs, 432 changed) | 1,115,286 | 826,461 | 0.741 |
| Plain-text prompts at row calls | 8,675,659 | 7,233,477 | 0.834 (median per row 0.841) |
| Page-text prompts (Mini's generation) | 10,561,921 | 8,808,143 | 0.834 (median 0.838) |
| **Image rows (SFT)** | **4,380,807** | **3,779,940** | **0.863 (median 0.882)**; easy 0.854, medium 0.867 |
| Plain text → image rows | 1.980× | 2.295× | |

**By compressor** (changed outputs): `code` 360 outputs, 457,461 → 182,184 tokens, **95% of the saving**; `search-result` 2%, `diff` 1%, `text` 1%, `terminal` 1%. Logs, JSON, config: nothing changed. Unchanged outputs were mostly `code` (334, 323,576 tokens), `text` (733, 202,401) and `diff` (75).

**What `code` does:** it keeps signatures and replaces function bodies with `...`, also when the agent asked for exactly those lines. Examples:
- a whole-file `cat` of `sepal_ui/sepalwidgets/widget.py`: 1,405 → 422 tokens (caveman's count), every method body gone;
- `sed -n 915,1000p tests/test_flake8_comprehensions.py`: `def test_C416_pass_1(flake8dir): ...` (the test body Mini printed to read is gone);
- `sed -n 270,330p src/flake8_comprehensions.py` (a fragment from inside a function) passed through unchanged.

## Conclusion

- **About 14% fewer tokens in our image rows (median 12%), 17% in page-text prompts, but almost all of it from deleting function bodies in file reads.** The compressors that are safe for an agent (logs, test reports, terminal, diffs, search results) give about 5% of the tool-output saving (13,548 of 288,825 tokens), so by proportion well under 1% of the rows (not measured separately): SWE-rebench outputs are mostly code the agent reads on purpose.
- Without caveman's retrieve step the `code` compressor removes what the agent printed the file to see, with no marker; in a live run Mini would have to re-read (more calls, as the earlier note test hints) or act blind. In training rows it would teach Mini to act on code it can't see. If used only in rows, the eval harness must apply it too, or train and test differ.
- **Not adopted (user decision, 2026-12-11).** An untested lower-risk variant: compress only outputs older than the window (the agent already acted on them).
