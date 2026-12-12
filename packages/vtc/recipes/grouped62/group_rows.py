"""The training rows grouped by trajectory: trajectories in a seeded random order, each trajectory's rows contiguous
in block order, packed into windows of WINDOW rows (one optimizer step each under a sequential sampler and
gradient_accumulation_steps = WINDOW) so that a step holds whole trajectories.

  uv run python recipes/grouped62/group_rows.py

Packing: walk the shuffled trajectories; each window takes the first remaining trajectory that fits its free rows,
until it is full or none fits; a window that no remaining trajectory can complete takes the next one split across
it and the next window (counted as `split`). Every trajectory has at most 13 rows, so none needs splitting for size.
Writes out/train_grouped.jsonl (rows byte for byte from out/train.jsonl), out/train_grouped_index.jsonl (with each
row's `window`) and out/train_grouped.json (the packing summary).
"""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from loguru import logger

HERE = Path(__file__).parent
OUT = HERE / 'out'
SEED = 20261210
WINDOW = 16


def main() -> None:
    index = [json.loads(line) for line in (OUT / 'train_index.jsonl').open()]
    rows_by_line = _rows_by_line(index)
    trajectories: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in index:
        trajectories[(r['run'], r['task'])].append(r)
    order = sorted(trajectories)
    random.Random(SEED).shuffle(order)
    queue = [sorted(trajectories[key], key=lambda r: r['block']) for key in order]
    windows, split = pack(queue)
    out_index, digest = [], hashlib.sha256()
    with (OUT / 'train_grouped.jsonl').open('wb') as fh:
        for w, window in enumerate(windows):
            for r in window:
                line = rows_by_line[r['line']]
                fh.write(line)
                digest.update(line)
                out_index.append({**r, 'window': w})
    (OUT / 'train_grouped_index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out_index))
    assert sorted(r['line'] for r in out_index) == sorted(r['line'] for r in index), 'rows lost or duplicated'
    sizes = [len(w) for w in windows]
    summary = {
        'seed': SEED,
        'window': WINDOW,
        'rows': len(out_index),
        'windows': len(windows),
        'full_windows': sum(s == WINDOW for s in sizes),
        'last_window_rows': sizes[-1],
        'trajectories': len(order),
        'split_trajectories': split,
        'trajectories_per_window_mean': round(len(order) / len(windows), 2),
        'sha256': digest.hexdigest(),
    }
    (OUT / 'train_grouped.json').write_text(json.dumps(summary, indent=2) + '\n')
    logger.info(json.dumps(summary))


def pack(queue: list[list[dict]]) -> tuple[list[list[dict]], int]:
    windows: list[list[dict]] = []
    current: list[dict] = []
    split = 0
    while queue:
        free = WINDOW - len(current)
        fit = next((i for i, rows in enumerate(queue) if len(rows) <= free), None)
        if fit is not None:
            current.extend(queue.pop(fit))
        else:
            rows = queue.pop(0)
            current.extend(rows[:free])
            queue.insert(0, rows[free:])
            split += 1
        if len(current) == WINDOW:
            windows.append(current)
            current = []
    if current:
        windows.append(current)
    return windows, split


def _rows_by_line(index: list[dict]) -> dict[int, bytes]:
    lines = [r['line'] for r in index]
    with (OUT / 'train.jsonl').open('rb') as fh:
        rows = fh.readlines()
    assert len(rows) == len(lines), f'train.jsonl has {len(rows)} rows, its index {len(lines)}'
    return dict(zip(lines, rows, strict=True))


if __name__ == '__main__':
    main()
