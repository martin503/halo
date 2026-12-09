# Caveman: does a terse-writing note compress Small's trajectories further?

**Question (user idea).** [caveman](https://github.com/JuliusBrussee/caveman) (MIT) makes agents write tersely ("all technical substance stay, only fluff die") and claims large token savings. Does its style, applied to Inkling-2-Small at our layout, compress the context further without costing resolved instances?

**What caveman is.** Two parts: (1) output-style skills (`caveman`, `ultracave`, `megacave`): rules for terse prose; code, commands, paths and errors verbatim; (2) a proxy whose compressors shrink tool output (logs, diffs, JSON, test output; Go, `engine/compressors/`). Its README notes that "Answer concisely." captures most of the gain of (1). This experiment tests (1) only. (2) is lossy, targets tool outputs (61.3% of old-turn text below) and would need porting; not tried.

**Where the text is** (Small W = 8, `261209_task_env/out/runs/daytona-l3w8-small-s2`, all turns after the issue): tool outputs 801,832 characters (61.3%), reasoning 346,277 (26.5%), commands 132,633 (10.1%), other 21,995 (1.7%), visible messages 6,233 (0.5%). Caveman as designed (messages only) can save nothing here, so the note applies its rules to reasoning too.

**Setup.** Exploratory, seed 2, easy15, `src/` at `710c6d09` (clean). `caveman_model.CavemanBlockModel` = `BlockTurnModel` (W = 8 whole-turn pages, 12 px / 1.25, reuse and no-internet notes) with a style note appended to the system prompt; configs `configs/daytona-l3w8-small-{caveman,ultracave}.yaml` differ from `261209_task_env/configs/daytona-l3w8-small.yaml` only in `model_class` and `style`. Tinker paid (`thinkingmachines/Inkling-2-Small`, context capped at 65,536), effort high, Daytona, network blocked. The note costs about 360 prompt tokens per call. Commands (from `packages/vtc/`, with `SSL_CERT_FILE=$PWD/.venv/lib/python3.12/site-packages/certifi/cacert.pem MSWEA_GLOBAL_CONFIG_DIR=$TMPDIR/mswea HF_HUB_OFFLINE=1`): `uv run python experiments/261209_caveman/agent.py run configs/daytona-l3w8-small-<style>.yaml --seed 2 --max-tasks 15`, then `grade`; comparison `uv run python -I experiments/261209_caveman/compare3.py`.

The `caveman` note (adapted from `skills/caveman/SKILL.md`, rules 1–6 and 9 and the pre-send check):

```
Write tersely, like a smart caveman, in your reasoning as well as in your messages: all technical substance stays, only fluff goes.
- Conclusion first: [thing] [action] [reason]. [next step].
- No ceremony: no "Let me", "I'll now", "Okay, so", no recap of what you already know, no restating the task. No just, really, basically, actually, simply.
- Short words: "fix", not "implement a solution for". Standard acronyms are fine; no invented abbreviations, no arrows.
- Articles are optional, meaning never: drop a/an/the when the sentence still reads in one pass. Fragments are fine. Never drop not, never, no, only, except. Numbers and units exact.
- One idea per sentence, at most 20 words, active voice. When compression and clarity conflict, clarity wins.
- Payload verbatim: code, commands, paths, API names and error messages exactly, character for character; quote only the shortest decisive line of an error.
- Never perform: no "me think", no caveman prefix, no word added to sound like a caveman. If the terse phrasing is not shorter, use plain phrasing.
- Check each step: every not/never/no/only kept? Every code span, path, number and error verbatim? A sentence with two readings? Make it a full sentence.
This changes only how you write. Think as carefully as before, and the commands you run and the code you write stay complete and correct.
```

`ultracave` inserts before "Short words": "- Fragments: drop articles, copulas and connectives when the order stays clear. One word when one word is enough. Each fact once: no restating, no summary after a list."

## Results

| Run | Resolved | Calls | Prompt sent (text mode; ratio) | Cached | Completion | Reasoning: empty turns / median / mean chars | Peak prompt per instance, median / max | Tinker $ (est.) |
|---|---|---|---|---|---|---|---|---|
| no note (`daytona-l3w8-small-s2`) | 14/15 (missed 13925) | 533 | 5,871,450 (12,573,206; 2.14×) | 89.7% | 157,770 | 25% / 444 / 863 | 12,142 / 28,199 | 0.50 |
| caveman | 14/15 (missed 11848) | 384 | 3,359,666 (5,972,187; 1.78×) | 88.3% | 110,075 | 24% / 344.5 / 821 | 10,681 / 24,182 | 0.32 |
| ultracave | 14/15 (missed 11848) | 428 | 4,162,297 (7,910,986; 1.90×) | 88.9% | 125,498 | 23% / 361 / 851 | 10,956 / 23,416 | 0.37 |

Other W = 8 Small runs without a note (decision log): 535 calls (Modal, old env) and 481 (Modal, fixed env), both 14/15. Sandboxes: caveman $0.17, ultracave $0.15; grading $0.03 / $0.04 (Modal); wall time, not from a bill.

Per instance (calls without → with caveman): most shrink (`pytest-dev__pytest-7982` 71 → 23, `django__django-11119` 35 → 16, `django__django-16801` 37 → 18), two grow (`django__django-13925` 27 → 55, `scikit-learn__scikit-learn-14141` 15 → 29).

## Conclusion

- **The note doesn't compress reasoning much.** Small's reasoning is already fairly terse ("The issue: … Fix: …"). Caveman cuts the median thinking turn by about 22% (444 → 344.5 characters) but the mean by only 5% (863 → 821): short routine thoughts shrink, long deliberations, where most tokens are, don't. Ultracave is no terser than caveman. Per prompt, the context is about the same; this is not another level of compression of what the agent sees.
- **Trajectories get shorter:** 384 and 428 calls against 481–535 in the three runs without a note, at the same 14/15, so peak context (median 10.7–11.0k vs 12.1k) and total tokens fall (prompt sent −29% to −43%, completion −20% to −30% vs the Daytona run). One seed per style; the calls effect is consistent across both styles but not established.
- Taking it into data generation means the note is in every SFT row's system prompt, so the eval harness must carry it too (or training must make it unnecessary).
