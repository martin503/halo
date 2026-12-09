# Cavewoman: strip old reasoning grammatically before rendering?

**Question (user idea).** [cavewoman](https://github.com/danielle34/cavewoman) (EMNLP 2026, "How Large Language Models Behave Under Linguistic Input and Output Compression") compresses text by part-of-speech filtering at five levels. Applied at the rendering stage, how much would it shrink the agent's prompt?

**Cavewoman's levels** (`benchmark/configs/compression_levels.yaml`; spaCy `en_core_web_sm`, Penn Treebank tags): L0 unchanged; L1 drop `DT IN CC RP TO MD`; L2 keep `NN NNS NNP NNPS VB VBZ VBD VBN VBG CD` (note: no `VBP`); L3 keep `NN NNS NNP NNPS CD`; L4 first 15 whitespace tokens; an empty result keeps the original. Their TL;DR: "To cut inference cost, compress the output, not the input": input compression "raises cost up to 96% and gives worse answers at every level" (single-turn tasks with short answers). The repo has no license file, so the rules are reimplemented, not copied.

**What we strip, and why only that.** Only the reasoning of old turns, the ones drawn as pages under W = 8, at render time; stored trajectories stay unstripped. Old-turn text is 61.3% tool outputs, 10.1% commands and 26.5% reasoning (`261209_caveman/README.md`). POS filtering on code and logs would destroy content the agent relies on.

**Implementation** (`cavewoman_model.py`): fenced code blocks and `inline code` spans are never filtered; L1–L3 run line by line; each whitespace-delimited word is kept whole if it looks like code (regex `[A-Za-z0-9][_.()/\[\]=<>]|[_.()/\[\]=<>][A-Za-z0-9]|[a-z][A-Z]`) or if any of its spaCy tokens passes the rule (first version filtered tokens, which cut `post_init` and `super().__init__` apart); L4 cuts each thinking turn to 15 words. `CavewomanBlockModel` (W = 8 whole-turn pages, 12 px / 1.25) strips before `prepare` and, at L1–L4, adds a note to the system prompt saying how the earlier REASONING sections are shortened (about 50 tokens; not included in the measurement below). spaCy 3.8.18 and `en_core_web_sm` 3.8.0 overlaid with `uvcw.sh` (`uv run --with …`), nothing added to `pyproject.toml` (user decision).

Sample (`django__django-16801`, second thinking turn, start):
- L0: "The issue: ImageField always connects post_init signal even when width_field/height_field are not set. Fix: only connect the signal when width_field or height_field is set."
- L1: "issue: ImageField always connects post_init signal even when width_field/height_field are not set. Fix: only connect signal when width_field height_field is set."
- L2: "issue: ImageField connects post_init signal width_field/height_field set. Fix: connect signal width_field height_field is set." (the "not" is gone)
- L3: "issue: ImageField post_init signal width_field/height_field set. Fix: signal width_field height_field set."

**Measurement** (offline, $0, `src/` at `710c6d09`, clean): every 3rd call of the 15 trajectories of `261209_task_env/out/runs/daytona-l3w8-small-s2` (183 calls), prompt rebuilt at each level and counted with the Inkling processor (`template_model_input`). L0 reproduces the recorded prompt length on all 183 calls. Command: `MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1 experiments/261209_cavewoman/uvcw.sh python experiments/261209_cavewoman/measure.py --every 3`.

| Level | Old-turn reasoning characters kept | Prompt tokens (sum) | vs L0 | Per-call median ratio | Compaction (text mode / prompt) |
|---|---|---|---|---|---|
| L0 | 1.000 | 1,961,902 | 1.000 | 1.000 | 2.15× |
| L1 | 0.881 | 1,936,756 | 0.987 | 0.991 | 2.18× |
| L2 | 0.726 | 1,907,859 | 0.972 | 0.982 | 2.21× |
| L3 | 0.582 | 1,879,204 | 0.958 | 0.972 | 2.25× |
| L4 | 0.105 | 1,778,532 | 0.907 | 0.943 | 2.37× |

## Conclusion

- **Not worth it.** Even L4, which removes almost 90% of old reasoning, saves 9.3% of the prompt: old reasoning, already drawn as pages, is under a tenth of what the agent is sent. L1 and L2 save 1.3% and 2.8% before the explanatory note (about 50 tokens per call, roughly 0.5% of a 10k prompt) takes part of it back, while L2 and L3 delete negations.
- No agent run was made (user had allowed up to two levels on Tinker if any looked worth it): a 1–3% saving is below run-to-run variation, so a run could only show harm. Past evidence points to harm: dropping past thinking made Mini re-derive and loop (decision log, 2026-12-06).
- Configs for agent runs exist (`configs/daytona-l3w8-small-cwl{1,2,3,4}.yaml`, run through `uvcw.sh python experiments/261209_cavewoman/agent.py run …`), unrun.
- The bigger levers remain the tool outputs (61% of old-turn text; caveman's lossy shrinker is untested) and trajectory length (caveman's note: 384–428 calls vs 481–535).
