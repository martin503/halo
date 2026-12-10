# Misreads in Mini's reasoning: a deterministic check (exploratory, free)

**Question.** When Mini's reasoning quotes code or output it has seen, how often does it misquote it (a wrong bracket, a wrong name, a wrong line number)? We'd like a per-trajectory number to decide whether a sample should be included, or which turns to mask. Misreads matter more here than usual: the reasoning is trained, and at training time the context it describes is shown as images, so a misquote teaches the model to "read" what isn't there. The user decided (2026-12-10) not to use an LLM for this, and not to flag wrong hypotheses ("wrong takes"), which are normal exploration and often corrected.

**What was run.** `uv run python experiments/261210_reasoning_misreads/misreads.py` from `packages/vtc/`, on the 41 resolved pilot50 Mini trajectories (`runs/pilot50-mini-pagetext-w8-free-s1`, 21; `runs/pilot50-mini-pagetext-w8-paid200k-s1`, 20). It reads the run files only and writes `out/verdicts.json`. It imports `vtc.agent.grade.read_records`, `GradeRecord` and `TaskRecord` from `src/` at `a6bfd36d` with a dirty tree (judge and check code uncommitted; this script doesn't use them). Under 1 s per trajectory on a laptop CPU.

## Method

These runs show older turns as page text (`pack_as: text`, `stitch-dejavu-12px-ls125-w60-c40-v0`). Each line starts with a `[N:K]` marker (K is the leading spaces, which are dropped), and rows break anywhere, even mid-word. So quotes are matched against the raw messages after normalization, not against the page text.

1. **Spans** come from each assistant message's `reasoning_content` plus `content`. Step N is the Nth assistant message, the same numbering as `vtc judge`. Three kinds:
   - each line of a fenced block;
   - each inline backtick span outside fences;
   - each line starting with `>`.

   A span is split at `...` or `…`, and each part is checked on its own.
2. **Normalization** (span and sources): remove `[N:K]` markers and all whitespace, `"` → `'`, casefold. A span also loses edge characters ``()[]{},;:.'"`/`` and spaces at both ends, since that's where paraphrase happens.
3. **Sources:**
   - *Seen*: the task message plus every tool output and in-trajectory user message before this step.
   - *Own*: all the agent's commands (any step) plus the final patch.
4. **Status, in order:**
   - `short`: under 12 characters after normalization;
   - `grounded`: an exact substring of seen;
   - `own`: an exact substring of own;
   - `own` (proposal): within the edit limit of seen *and* of own;
   - `near`: within the edit limit of seen only (a misread candidate);
   - `unmatched`: none of these (paraphrase, recalled knowledge, new code).
5. **Edit limit:** 1 edit under 30 characters, 2 from 30. The search is exact: by pigeonhole, one of k + 1 pieces of the span occurs exactly. Each occurrence's window is then aligned with Sellers' approximate-substring edit distance, and the best match with distance 1..k is kept.

## Results

Status counts over the 41 trajectories, final version (with the proposal rule):

| | grounded | near | own | unmatched | short |
|---|---|---|---|---|---|
| spans | 9,795 | 140 | 1,644 | 2,832 | 11,765 |

Before the proposal rule there were 219 near misses; before edge, quote and case normalization there were 299.

**Near misses per trajectory:**

| Run | Trajectories | With 0 near misses | Median | Max | near / (near + grounded) |
|---|---|---|---|---|---|
| free | 21 | 13 | 0 | 6 | 1.18% |
| paid | 20 | 2 | 4 | 26 | 1.47% |

The maximum is `duartegroup__autode-242`, a long, deliberative trajectory.

**Hand labels (Claude's reading):**
- **Random 40 of the 219** (before the proposal rule): 2 clear misreads, and 4 more possible.
  - streamlink-3421 step 13: says `validate.any([None, …])`; the code is `validate.any(None, …)`.
  - cfn-lint-4009 step 17: says `_ForEachValue(hash, obj)`; the code is `_ForEachValue(_hash, obj)`.
  - Possible: pandas-61225 `where = [[Term(…)]]` against `[Term(…)]`; django-extensions-1669 `%(max)d` against `%(max)s`; two unclear.
- **Random 30 of the 140** (after it): 2 probable misreads, and 1 unclear (pystachio-38).
  - dask-4212 step 34: says `boundary_slice, (name, i - 1), low, b[i], False)`; the code has `a[i]`.
  - autode-242 step 37: says `test_value.py:38`; the line is 138.
- **The false positives:**
  - mostly code the model is proposing or imagining ("should be `len(value) > …`", `refs/heads/x`, `Energy(1.0) * 10.0 == 10`, Python recalled from memory);
  - harmless paraphrase: lines joined with `;`, a dropped trailing comma or outer paren, `assertEqual(a, b)` written as `a == b`;
  - computed results (`sys._getframe(4)`);
  - one faithful quote of the page text's escape unit `\r`.

**Precision is about 1 in 10** in both samples. The base rate of real misreads, very roughly: about 10–15 across the 41 trajectories, against 9,795 exact quotes. That's on the order of 0.1% of checkable quotes, and most trajectories have none.

## Conclusion

- **Mini's quoting from page text is faithful.** Real misreads are rare and minor (a wrong letter, bracket or digit).
- **The near-miss count isn't a usable per-sample inclusion signal.** At about 10% precision it mostly counts how much code the model writes while deliberating, so it grows with trajectory length (paid-run median 4, free 0). Filtering on it would drop long, careful trajectories, not misreading ones.
- **Not measured:** misreads in prose ("the function takes two arguments"), and spans under 12 characters (mostly identifiers).

**Decision (user, 2026-12-10): stop here; the base rate is the result.** No misread check goes into `vtc check`, the judge or SFT filtering. Options not taken: keeping the near-miss count as a statistic in `vtc check` (it would invite filtering on a noisy number), and having the judge confirm the candidates.
