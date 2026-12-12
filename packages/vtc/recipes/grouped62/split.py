"""Held-out split and the small pre-flight subsets of out/mini200.jsonl (rows copied byte for byte).

  uv run python recipes/grouped62/split.py

Held out: 8 whole trajectories (4 easy, 4 medium), drawn with SEED; every other row is training data.
Subsets (from the 4 GB file, by index line):
- probe_train: 4 training rows of decreasing length (the longest, then the rows nearest 40k, 30k and the median),
  for the H200 memory and speed probe.
- parity: 2 text-only first-block rows (no pages) of held-out trajectories, for logprob parity between Halo,
  vLLM and Tinker (token ids can be sent as they are, with no image placement to reproduce).
- check: 10 rows for the CPU collator check: the longest, carried-turn rows of several lengths, rows training a
  single turn, a first-block row, both tiers.
Writes out/{train,heldout,probe_train,parity,check}.jsonl, matching *_index.jsonl and out/split.json.
"""

import hashlib
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from loguru import logger
from tqdm import tqdm

HERE = Path(__file__).parent
OUT = HERE / 'out'
SEED = 20261210
HELD_OUT_PER_TIER = 4
SOURCE_SHA256 = 'dfc7c3124f79c75a164a6420f94a7b4cae7265e1369b69433be8bdd31d25fe65'


def main() -> None:
    index = [json.loads(line) for line in (OUT / 'mini200_index.jsonl').open()]
    held = held_out_trajectories(index)
    train_idx = [r for r in index if (r['run'], r['task']) not in held]
    held_idx = [r for r in index if (r['run'], r['task']) in held]
    subsets = {
        'probe_train': probe_rows(train_idx),
        'parity': parity_rows(held_idx),
        'check': check_rows(index),
    }
    targets = {'train': {r['line'] for r in train_idx}, 'heldout': {r['line'] for r in held_idx}}
    targets |= {name: {r['line'] for r in rows} for name, rows in subsets.items()}
    shas = write_subsets(index, targets)
    by_line = {r['line']: r for r in index}
    split = {
        'seed': SEED,
        'source_sha256': SOURCE_SHA256,
        'held_out_trajectories': sorted([run, task] for run, task in held),
        'files': {
            name: {**describe([by_line[line] for line in sorted(lines)]), 'sha256': shas[name]}
            for name, lines in targets.items()
        },
    }
    (OUT / 'split.json').write_text(json.dumps(split, indent=2) + '\n')
    logger.info(json.dumps({k: v for k, v in split['files'].items()}, indent=1))


def held_out_trajectories(index: list[dict]) -> set[tuple[str, str]]:
    tiers: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for r in index:
        tiers[r['tier']].add((r['run'], r['task']))
    rng = random.Random(SEED)
    held: set[tuple[str, str]] = set()
    for tier in sorted(tiers):
        held |= set(rng.sample(sorted(tiers[tier]), HELD_OUT_PER_TIER))
    tasks = [task for _, task in held]
    assert len(set(tasks)) == len(tasks), f'a task appears in two held-out runs: {sorted(tasks)}'
    return held


def probe_rows(train_idx: list[dict]) -> list[dict]:
    rows = sorted(train_idx, key=lambda r: -r['tokens'])
    chosen = [rows[0]]
    median = st.median(r['tokens'] for r in train_idx)
    for target in (40_000, 30_000, median):
        candidates = [r for r in rows if r['carried_turns'] == 1 and r not in chosen]
        chosen.append(min(candidates, key=lambda r: abs(r['tokens'] - target)))
    return chosen


def parity_rows(held_idx: list[dict]) -> list[dict]:
    first = sorted((r for r in held_idx if r['block'] == 1 and r['pages'] == 0), key=lambda r: r['tokens'])
    assert len(first) >= 2, 'fewer than two text-only first-block rows held out'
    tiers = {r['tier'] for r in first}
    # The shortest row of each tier: one easy, one medium, both well under the eval's full-logits memory.
    return [next(r for r in first if r['tier'] == tier) for tier in sorted(tiers)][:2]


def check_rows(index: list[dict]) -> list[dict]:
    rows = sorted(index, key=lambda r: -r['tokens'])
    chosen = [rows[0]]

    def add(pred) -> None:
        pool = [r for r in rows if pred(r) and r not in chosen]
        assert pool, 'no row matches a collator-check category'
        chosen.append(pool[len(pool) // 2])

    add(lambda r: r['block'] == 1)
    add(lambda r: len(r['turns']) == 1)
    add(lambda r: len(r['turns']) == 1 and r['tier'] == 'medium')
    add(lambda r: len(r['turns']) == 2)
    for low, high in ((40_000, 49_000), (25_000, 40_000), (12_000, 25_000)):
        add(lambda r, low=low, high=high: r['carried_turns'] == 1 and low <= r['tokens'] < high)
    add(lambda r: r['carried_turns'] == 1 and r['tier'] == 'easy' and r['run'].startswith('pilot50'))
    add(lambda r: r['carried_turns'] == 1 and r['tier'] == 'medium' and r['run'].startswith('batch200'))
    return chosen


def write_subsets(index: list[dict], targets: dict[str, set[int]]) -> dict[str, str]:
    """One pass over the 4 GB file: each line goes to every subset that names it; returns each file's sha256."""
    handles = {name: (OUT / f'{name}.jsonl').open('wb') for name in targets}
    hashes = {name: hashlib.sha256() for name in targets}
    source = hashlib.sha256()
    with (OUT / 'mini200.jsonl').open('rb') as data:
        for n, line in enumerate(tqdm(data, desc='rows', total=len(index), unit='row')):
            source.update(line)
            for name, lines in targets.items():
                if n in lines:
                    handles[name].write(line)
                    hashes[name].update(line)
    for handle in handles.values():
        handle.close()
    assert n + 1 == len(index), f'the data file has {n + 1} lines, the index {len(index)}'
    assert source.hexdigest() == SOURCE_SHA256, f'mini200.jsonl changed: sha256 {source.hexdigest()}'
    by_line = {r['line']: r for r in index}
    for name, lines in targets.items():
        (OUT / f'{name}_index.jsonl').write_text(''.join(json.dumps(by_line[x]) + '\n' for x in sorted(lines)))
    return {name: h.hexdigest() for name, h in hashes.items()}


def describe(rows: list[dict]) -> dict:
    tokens = [r['tokens'] for r in rows]
    return {
        'rows': len(rows),
        'trajectories': len({(r['run'], r['task']) for r in rows}),
        'tokens_sum': sum(tokens),
        'tokens_max': max(tokens),
        'trained_turns': sum(len(r['turns']) for r in rows),
        'by_tier': {t: sum(r['tier'] == t for r in rows) for t in ('easy', 'medium')},
    }


if __name__ == '__main__':
    main()
