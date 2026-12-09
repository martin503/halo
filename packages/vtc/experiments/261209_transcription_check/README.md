# Do agents transcribe rendered pages in their reasoning?

**Question.** Reading probes on Mini ran out of 16,384 tokens transcribing whole pages in their reasoning (`261207_graphic_markers`, decision log 2026-12-08). Before designing reading-task SFT targets around that habit: does the agent do it in real runs, on rendered context?

**Method.** Offline over the stored trajectories of 15 earlier easy15 runs (seed 2), $0. `src/` at `710c6d09`, clean tree. `uv run python experiments/261209_transcription_check/transcribe.py` (2026-12-09).

For each assistant turn: the distinct lines of earlier tool outputs (whitespace-stripped, at least 20 characters, not a lone `<tag>` line) that occur verbatim (substring) in the turn's `reasoning_content`, bucketed by the output's age (latest; 2–3 turns back; older, i.e. images at k = 3). A line found in several outputs counts once, in its most recent bucket. "Copied share" = characters of copied lines / reasoning characters. Completion tokens per turn come from each call's recorded `completion_tokens`.

Caveat: verbatim matching misses copies with misread characters. The completion-token tail (second table) covers that: a transcribed page would show as a long reply either way.

## Results

| Run | Turns | Lines copied per turn (latest / 2–3 back / older) | Turns copying ≥ 10 lines | Max lines in one turn | Copied share of reasoning | Median completion tokens |
|---|---|---|---|---|---|---|
| Mini L0 (ladder) | 534 | 0.14 / 0.11 / 0.50 | 14 | 21 | 0.0568 | 149 |
| Mini L0 offline | 513 | 0.16 / 0.12 / 0.78 | 16 | 42 | 0.0604 | 152 |
| Mini L0 fixed env | 434 | 0.17 / 0.12 / 0.71 | 19 | 20 | 0.0574 | 147.5 |
| Mini L1 k3 pi12 | 594 | 0.16 / 0.15 / 0.67 | 21 | 31 | 0.0684 | 149.5 |
| Mini L1 k3 pi10 | 636 | 0.20 / 0.15 / 0.84 | 30 | 26 | 0.0792 | 136 |
| Mini L1 k3 hp10w30 | 710 | 0.24 / 0.18 / 0.45 | 18 | 25 | 0.0597 | 159 |
| Mini L1 k3 pk10w60 | 689 | 0.19 / 0.14 / 0.38 | 10 | 19 | 0.0599 | 131 |
| Mini L1 k0 pi12 | 919 | 0.29 / 0.18 / 0.84 | 34 | 29 | 0.0849 | 162 |
| Mini L1 k0 pi10 | 1,406 | 0.43 / 0.22 / 0.67 | 54 | 29 | 0.0844 | 157 |
| Mini L1 k0 pk10w60 | 2,704 | 0.24 / 0.13 / 0.71 | 70 | 39 | 0.0901 | 144 |
| Mini L3 k3 pk10w60 | 1,390 | 0.44 / 0.45 / 0.50 | 68 | 34 | 0.0897 | 112.5 |
| Small L1 k0 pi10 | 946 | 0.25 / 0.12 / 0.44 | 14 | 27 | 0.0637 | 141 |
| Small L3 k3 pk10w60 | 676 | 0.23 / 0.15 / 0.43 | 12 | 24 | 0.0445 | 157 |
| Small L3 k3 whole12 | 571 | 0.15 / 0.11 / 0.37 | 5 | 21 | 0.0370 | 145 |
| Small L3 W8 whole12 (Daytona) | 533 | 0.10 / 0.08 / 0.31 | 2 | 16 | 0.0293 | 168 |

Completion tokens per turn (tail):

| Run | p90 | p99 | Max | Turns > 4,096 | Turns at 16,384 | Total |
|---|---|---|---|---|---|---|
| Mini L0 (ladder) | 696 | 1,754 | 3,559 | 0 | 0 | 157,817 |
| Mini L0 offline | 887 | 2,135 | 7,626 | 1 | 0 | 180,825 |
| Mini L0 fixed env | 872 | 2,635 | 3,209 | 0 | 0 | 153,635 |
| Mini L1 k3 pi12 | 800 | 2,064 | 2,774 | 0 | 0 | 186,362 |
| Mini L1 k3 pi10 | 811 | 1,876 | 4,594 | 1 | 0 | 198,584 |
| Mini L1 k3 hp10w30 | 676 | 1,642 | 2,597 | 0 | 0 | 212,037 |
| Mini L1 k3 pk10w60 | 655 | 1,374 | 2,656 | 0 | 0 | 179,393 |
| Mini L1 k0 pi12 | 778 | 2,055 | 3,770 | 0 | 0 | 296,952 |
| Mini L1 k0 pi10 | 793 | 1,864 | 4,868 | 1 | 0 | 448,718 |
| Mini L1 k0 pk10w60 | 527 | 1,312 | 3,997 | 0 | 0 | 637,760 |
| Mini L3 k3 pk10w60 | 669 | 2,483 | 5,434 | 2 | 0 | 388,895 |
| Small L1 k0 pi10 | 653 | 1,755 | 2,980 | 0 | 0 | 255,660 |
| Small L3 k3 pk10w60 | 888 | 2,180 | 3,415 | 0 | 0 | 223,353 |
| Small L3 k3 whole12 | 679 | 2,095 | 5,479 | 2 | 0 | 178,197 |
| Small L3 W8 whole12 (Daytona) | 685 | 1,902 | 3,203 | 0 | 0 | 157,770 |

## Conclusion

- **Agents don't transcribe pages.** No turn in any run copies more than 42 lines (a text-mode run); rendered runs stay at or under 39. No reply reaches the 16,384 cap, at most 2 per run exceed 4,096 tokens, p99 ≤ 2,635. The 16k transcription runaway is specific to standalone reading probes.
- Rendering raises Mini's quoting only mildly (copied share 5.7–6.0% in text mode, 6.0–9.0% rendered; highest at k = 0 and L3). Small at W = 8 quotes less than Mini in text mode (2.9%).
- Mini's rendered cost is more calls (re-reading through tools), not longer thinking per call: total completion tokens grow with call count.
- For reading-task SFT: the "short reasoning" choice matters less than feared for agent behaviour. But a reading row whose target transcribes would teach a habit the agent doesn't have. Target reasoning should look like agent turns (p90 about 700 tokens), and the larger lever against Mini's re-reading is behavioural data (Small traces).
