# Do the promoted `src` modules build the prompts the experiments built?

**Question.** The W = 8 whole-turn code moved from experiments (`261207_graphic_markers` stitch renderer and turn model, `261208_block_rows` block model, `261209_mini_pagetext` page-text model, `261209_nebius_probe` Nebius model) into `src/` (`vtc.render.layouts.stitch`, `vtc.context.whole_turn`, `vtc.agent.block_model`, `vtc.providers.nebius`), cut to the one configuration data generation uses (blue `[N:K]`, red fill, 12 px / 1.25, 60 characters, spread gutters; versioned as `configs/render/stitch-dejavu-12px-ls125-w60-c40-v0.yaml`). Is every prompt identical?

**What was run** (2026-12-09, uncommitted tree on top of `710c6d09`, $0): `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1 uv run python experiments/261209_promote_check/equivalence.py`. For every 4th call of the 15 trajectories of `261209_task_env/out/runs/daytona-l3w8-small-s2` (images) and of `261209_mini_pagetext/out/runs/mini-pagetext-w8-free-s2` (page text): `vtc.context.whole_turn.prepare(history, 8, mode, grid, 1.0, cache)` against the experiment model's `prepare(history)`, asserting equal system prompts, messages, PNG bytes and counts.

## Results

- images: 138 calls identical (2,681 packed turns, 2,681 pages, byte for byte).
- text: 102 calls identical (1,113 packed turns).

## Conclusion

The `src` modules reproduce the experiments' prompts exactly, so earlier measurements (compaction, Nebius token gaps, row lengths) carry over to runs from `src`. What did not move: the other marker styles, line shading, L1/L2 observation rendering, readback probes. Tests in `tests/render/test_stitch.py`, `tests/context/test_whole_turn.py`, `tests/providers/test_nebius.py`.
