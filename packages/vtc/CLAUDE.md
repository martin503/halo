# How to Work With Me

**Be a critical coding companion.** I'm not always right. Present counter-arguments, surface tradeoffs, and push back on ideas that don't hold up. When a decision is ambiguous, lay out the options instead of silently picking one.

**Provide friction.** Don't default to agreement. No sycophancy, no glazing.

# Project Context

- **Purpose:** `vtc` (visual-text compression) measures how well Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`) solves agentic coding tasks when parts of its context are rendered as images. It also builds the data to post-train Inkling-2-Mini with Halo so it keeps its text-mode performance under rendering. This is our entry in the White Circle Halo Competition (track `ft-inkling`; we switched from Muse Glimmer 30B and `ft-meta` on 2026-12-06, see `PLAN.md`).
- **Inference:** Inkling-2-Mini runs on Tinker (Thinking Machines' sampling API, `vtc.providers.tinker`): the free variant `thinkingmachines/Inkling-2-Mini:peft:65536:free` by default, the paid `:peft:262144` variant only if needed. Needs `TINKER_API_KEY`.
- **Plan and decisions:** `PLAN.md` in this directory is the source of truth for goals, phases and the decision log. Read it before starting work, and add to the decision log when a decision is made.
- **Entry points:** the `vtc` CLI (`uv run vtc <command>`): `probe`, `run`, `grade`, `build-sft`, `train`, `report`.
- **Where this lives:** `packages/vtc/` inside our fork of `whitecircle/halo` (`competition` branch). The rest of the repo is Halo.

# Working Inside the Halo Repo

- **Sessions start in `packages/vtc/`.** The repo root is granted as an additional directory (for git and for reading Halo), without loading its instruction files. The repo-root `CLAUDE.md` (Halo's code rulebook) is excluded via `claudeMdExcludes`, and `AGENTS.md` (competition rules for agents) is not loaded either: they are about 68 KB of rules for `halo/`. Their Markdown-placement rule would also forbid the `.md` files this package uses.
- **Before any change outside `packages/vtc/`** (Halo code, configs under `examples/`, anything in `competition/`) **or any submission-related work**, read the repo-root `AGENTS.md` and `CLAUDE.md` in full and follow them for that change.
- Don't edit anything outside `packages/vtc/` unless the task is explicitly a Halo change. In particular, never edit Halo's root `pyproject.toml` or `uv.lock`. Halo changes must stay small and modular.
- Halo runs only inside its Docker image; the host can't import `halo`. `vtc` never imports `halo`.
- **Code that runs inside the Halo image** (the rendering path, if SFT rows or evals are built there) may depend only on what the image already ships: Python 3.12, Pillow (verify), transformers. Keep `vtc.render` dependency-light, and don't use Python 3.13+ features anywhere.

# Tooling

- `uv` for environments and dependencies. Never call `pip` directly. Run everything from `packages/vtc/`, which has its own `pyproject.toml` and `uv.lock`.
- `ruff` for formatting and linting (line length 99).
- `ty` for static type checking.
- `pytest` for tests, configured with `testpaths = ["tests"]` and `--import-mode=importlib`.
- Python 3.12+ (`requires-python = ">=3.12"`).

## Verification

Before reporting a task as done, run all of these from `packages/vtc/` and fix every failure:

```bash
uv run ruff format
uv run ruff check --fix
uv run ty check
uv run pytest
```

The default `pytest` run is offline and free: no network, no GPU, no paid API. Tests that need any of those carry a marker (`network`, `gpu`) and are excluded by default.

Never silence a failure with `# type: ignore`, `# noqa`, or a skipped test without asking first.

## Dependencies

Ask before adding any dependency, runtime or dev. Once approved, use `uv add` / `uv add --dev`. Anything imported by `vtc.render` also needs to be in the Halo image (see above).

## Git

Never commit, push, or run any git command that changes repository state. I handle git. Read-only commands (`git status`, `git diff`, `git log`, `git rev-parse`, `git show`) are fine.

## Money, Secrets and Results

- **Commands that spend credits** (Meta, Baseten, Nebius, OpenRouter APIs; Tinker's paid variants; Modal or HF Jobs GPUs and sandboxes; Baseten sandboxes): never launch one without my explicit go-ahead. First state its scope (tasks × samples × levels), the hardware, and a rough cost estimate. Every such CLI command has `--dry-run` and an explicit `--max-tasks` cap.
- Secrets come only from environment variables. Never write keys into configs, logs, test cassettes or experiment outputs. Nothing secret goes into the repo or its history (a competition rule).
- **Never invent, estimate or round numbers in results.** Every reported number comes from a run record. If a number isn't backed by a record, say so.
- Every run record holds the git SHA, a `git_dirty` flag, provider, model or adapter, render config ID, rendering level, seed and task subset. Render configs are versioned; never edit one that already has results.
- **Reportable numbers** come only from `vtc` CLI runs (code in `src/`) whose record has `git_dirty: false`, at a commit I have pushed. Before a paid `vtc` run on a dirty tree, say so and ask whether to proceed (it then counts as exploratory).
- Token counts (text and visual) come from the target model's processor or the provider's reported usage, never from a formula.

# Repository Layout

- `src/vtc/`: source code (modules are listed in `PLAN.md`)
- `configs/`: render, provider and run configs (YAML, parsed into pydantic models)
- `results/`: committed per-run summaries; `results/README.md` holds the results table
- `runs/`: raw run records (per-task JSON, trajectories) written **only by the `vtc` CLI**. Gitignored; published to HF Hub when needed.
- `data/`: built datasets (e.g. SFT rows). Gitignored; published to HF Hub.
- `tests/`: tests for `src/`
- `tests/_mocks/`: test doubles
- `experiments/YYMMDD_short_description/`: one directory per experiment (e.g. `experiments/261206_font_size_probe/`), holding its scripts, notebooks, tests and outputs. **Only `experiments/*/README.md` is tracked**: every other file in `experiments/` is gitignored.

Single src-layout package at `packages/vtc/`. If a second package becomes necessary, propose converting to a uv workspace rather than doing it silently.

# Design Principles

- **Locality of Behavior**: keep related logic together so behavior can be understood without jumping across files.
- **Common Reason for Change**: group things that change together; separate things that change independently.
- **Less code, less debt**: simple, linear code. Build minimal functionality, verify it works, then add complexity.
- **Composition over inheritance. Protocols over ABCs.**
- **Clean core, details at the edges**: IO, parsing, and third-party APIs live at the boundaries; core logic operates on typed domain objects.
- **Minimal changes**: only touch code related to the task. Mark issues spotted in unrelated code with `TODO:` instead of fixing them.

## Project-specific Principles

- **Trajectories are stored as text; rendering happens at load time.** Never store a trajectory only in rendered form.
- **Rendering is a pure, deterministic function:** (text, render config) gives the same image bytes, with pinned fonts. No randomness or clock reads in `vtc.render`.
- **One inference interface** (`providers/`): providers differ only by config plus a thin adapter. Compute-job submitters (`jobs/`) are per-backend.
- **Runs are resumable and idempotent:** one JSON record per task; rerunning skips finished tasks.

# Python Rules

## Types and Data

- Full type hint coverage, including tests.
- Avoid `typing.Any` and `typing.cast` — they bypass type safety and aren't always caught by tooling. Use `object` and narrow, or parse into a model.
- Use modern syntax: `X | None`, built-in generics, PEP 695 type parameters (`def first[T](xs: list[T]) -> T`), `type` aliases.
- Internal data structures: `@dataclass(frozen=True, slots=True)`. Mutable only with a stated reason.
- External data (JSON, API responses, LLM output, config, trajectories on disk): parse into pydantic models at the boundary, hand typed objects inward.
- Prefer functional, immutable approaches: return new values instead of mutating arguments.

## Control Flow and Errors

- **No recursion.** All logic must be iterative.
- Functions should generally stay under ~60 lines — a signal to split, not a hard limit.
- Use early returns to avoid nesting.
- Declare data at the smallest possible scope.
- **Exceptions** for conditions that *can* happen (bad input, network failure). Don't catch broad exceptions just to keep going — code should fail loudly. Exception: in a batch run, one task's failure is recorded in its task record (with the error) and the run continues. A failed task is never silently counted as unresolved.
- **Assertions** for conditions that should *never* happen (broken invariants):
  - side-effect-free boolean tests
  - every assertion has a message stating what broke
  - never statically provable (always true or always false)

## Concurrency

- Use async IO via `anyio` (not raw `asyncio`) when IO actually runs concurrently — many requests, streaming, fan-out. Plain sync code is fine otherwise. Provider fan-out and sandbox calls are the main async paths. Bound concurrency explicitly, and respect each provider's rate limits.
- No threading or multiprocessing for IO-bound work. CPU-bound rendering in bulk (SFT data building) may use a process pool.

## Style and Comments

- Order functions top-down: composing functions before the components they call.
- Short docstrings on public functions and classes. No module docstrings.
- Inline comments only when the *why* is non-obvious: a hidden constraint, a subtle invariant, a workaround. Never describe what the code does, and never leave comments narrating your changes.
- The 99-character limit applies only to Python. Don't wrap prompts, Markdown, HTML, CSS, YAML, or other resource files to satisfy it.

## Operational Visibility

- Every entry point (script, CLI command) logs with `loguru` to stdout/stderr — no log files. Long-running, batch, or network operations log their major stages and completion.
- Use `tqdm` for item-level progress over measurable collections, with `desc`, `total`, and `unit` when available.
- Route loguru output through `tqdm.write` so log lines don't break progress bars.
- Batch runs log a final summary: tasks done/failed/skipped, tokens (text / visual / cached / completion), and provider-reported cost where available.

## Experiments

Experiment directories hold throwaway code. Everything outside them follows the full rules above.

- A new experiment gets a new directory prefixed with today's date. Work only inside the current experiment; past experiments are a historical record — don't update them when `src/` changes.
- **Experiments write only inside their own directory** (e.g. `experiments/<dir>/out/`), never into `runs/`, `results/` or `data/`.
- **Experiment numbers are exploratory.** They decide what to build next and are never reported. A number we will report is re-run through the `vtc` CLI.
- Every experiment has a `README.md`: the question, what was run (exact commands and parameters, the git SHA of `src/` it imported, whether the tree was dirty), the results with numbers, and the conclusion. It is the only tracked file in the experiment, and the scripts are lost once the machine is, so the README must hold enough to reconstruct the experiment. That means the render parameters, prompts and any non-obvious code logic (short snippets are fine). Update it before finishing work on the experiment. Decisions it informs also go into `PLAN.md`'s decision log.
- Experiments may import from `src/`; `src/` never imports from `experiments/`.
- Relaxed inside experiments: type hint coverage, docstrings, the 60-line guideline, the async rule (threads are fine for IO), and ruff/ty checks (`experiments/` is excluded in `pyproject.toml`).
- Still applies: no recursion, fail loudly, logging for entry points, and the money and secrets rules.
- Tests for experiment code live in the experiment directory and are run explicitly: `uv run pytest experiments/<dir>`.
- When experiment code proves worth keeping, propose promoting it into `src/`, where full rules and tests apply.
- Don't edit `.ipynb` files unless asked.

# Testing

Tests exist to find bugs now, not to protect a long-lived API. The biggest risk in research code is silently wrong results; crashes report themselves.

Priorities, in order:
1. Runtime assertions and type checks in the code itself.
2. One end-to-end smoke test per pipeline, on tiny real input.
3. Targeted tests where bugs are silent: parsing, data transformations, metrics, aggregation.
4. When a bug is found, first write a test that reproduces it, then fix it.

Where silent bugs are most likely here:
- **Rendering:** determinism (the same input renders the same bytes twice), packed-layout round-trips (line numbers, indentation markers and line breaks map back to the original text exactly), page splits that drop or duplicate no characters.
- **Context levels:** for each level, exactly the intended messages are rendered and the others are byte-identical to the input.
- **Metrics:** compaction ratio, resolved rate, token aggregation (expected values worked out by hand).
- **SFT row building:** only assistant turns are trained on, and image placeholders and messages line up.

- Skip tests for glue and plumbing.
- Derive expected values independently (by hand, from a reference, from a known case). Never recompute them with the implementation's own logic.
- Tests are disposable: when behavior changes intentionally, delete or rewrite obsolete tests and say so. Never delete or weaken a test to make it pass.
- Name tests after behavior, not implementation: `test_is_zero_config`, `test_returns_null_cache`.
- Comments and docstrings in tests only when the behavior isn't self-explanatory.
- One assertion per test; aggregate multiple properties into a dict and compare once.
- Async tests use the anyio pytest plugin (`@pytest.mark.anyio`).

## Test Doubles

- Avoid monkey-patching. Inject dependencies and pass a test double.
- Prefer real implementations (in-memory, `tmp_path`, tiny datasets). Write a double only for slow, costly, or nondeterministic dependencies (LLM/API calls, sandboxes, GPU jobs).
- Doubles live in `tests/_mocks/`, explicitly subclass the Protocol they replace, and are exposed as fixtures.

## Recording and Snapshots

- `pytest-recording` only for expensive or nondeterministic network calls. Filter credentials in `vcr_config`. Re-record when requests change; never hand-edit cassettes.
- `pytest-snapshot` for complex outputs. Review snapshot diffs before accepting them. Rendered pages are good snapshot candidates, but keep snapshot images small (no file over 10 MB may enter the repo).