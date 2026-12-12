"""Halo VLM SFT rows from the 200 resolved Mini trajectories (pilot50 + batch200), W = 8 block rows.

Row of a block = the image context of the block's last call (packed turns as stitch pages, inline
PNG data URIs) + that call's assistant turn. Assistant turns before the block's first turn (carried
context, trained in the previous row) get `weight: 0` (Halo's per-message weight). Checks (fail
loudly): the block's last call rebuilt in the run's own mode (page text) has the recorded
prompt_tokens; the image and page-text contexts differ only in packed turns; every row trains at
least one turn.

  uv run python recipes/grouped62/build_rows.py [mini200 | val100 | batch150 | small22]
"""

import base64
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

from loguru import logger
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from tqdm import tqdm

from vtc.agent.block_model import RENDER_CONFIGS
from vtc.agent.model import to_template
from vtc.context import whole_turn
from vtc.providers.tinker import template_model_input
from vtc.render.config import load_render_config
from vtc.render.layouts.stitch import grid

HERE = Path(__file__).parent
RUNS = HERE.parents[1] / 'runs'
OUT = HERE / 'out'
WINDOW = 8
G = grid(load_render_config(RENDER_CONFIGS / 'stitch-dejavu-12px-ls125-w60-c40-v0.yaml'))
# (run, tier): pilot50's paid rerun capped at 200k, but no resolved trajectory there peaked above
# 135k, so all are medium under the 150k tier definition.
SETS = {
    'mini200': [
        ('pilot50-mini-pagetext-w8-free-s1', 'easy'),
        ('pilot50-mini-pagetext-w8-paid200k-s1', 'medium'),
        ('batch200-mini-pagetext-w8-free-s1', 'easy'),
        ('batch200-mini-pagetext-w8-paid150k-s1', 'medium'),
    ],
    # Second generation batch (swe-rebench-v2.1-batch150), its own file so mini200.jsonl stays as trained.
    'batch150': [
        ('batch150-mini-pagetext-w8-free-s1', 'easy'),
        ('batch150-mini-pagetext-w8-paid150k-s1', 'medium'),
    ],
    # Small on page text (250k cap) on the training tasks no Mini run resolved; tier per task from
    # Mini's records (None: hard if Mini's last run of it overflowed, else unresolved). Own file.
    'small22': [('train400-small-pagetext-w8-nebius250k-s1', None)],
    # Held-out validation tasks (swe-rebench-v2.1-val100): eval-loss rows, no hard tier (no Small).
    'val100': [
        ('val100-mini-pagetext-w8-free-s1', 'easy'),
        ('val100-mini-pagetext-w8-paid150k-s1', 'medium'),
    ],
}
EXPECTED = {'mini200': 200, 'val100': 78, 'batch150': 124, 'small22': 22}


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else 'mini200'
    OUT.mkdir(exist_ok=True)
    sources = resolved_sources(SETS[name])
    assert len(sources) == EXPECTED[name], f'expected {EXPECTED[name]} resolved, found {len(sources)}'
    index, n = [], 0
    with (OUT / f'{name}.jsonl').open('w') as data:
        for run, tier, task in tqdm(sources, desc='trajectories', unit='traj'):
            for row, meta in rows_of(run, task):
                data.write(json.dumps(row) + '\n')
                index.append({'line': n, 'run': run, 'tier': tier, 'task': task, **meta})
                n += 1
    (OUT / f'{name}_index.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in index))
    stats = summary(index, OUT / f'{name}.jsonl')
    (OUT / ('stats.json' if name == 'mini200' else f'{name}_stats.json')).write_text(json.dumps(stats, indent=2) + '\n')
    logger.info(json.dumps(stats, indent=2))


def resolved_sources(run_tiers: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    out = []
    for run, tier in run_tiers:
        for grade_path in sorted((RUNS / run / 'grades').glob('*.json')):
            grade = json.loads(grade_path.read_text())
            if grade['resolved']:
                task = grade['instance_id']
                out.append((run, tier or mini_tier(task), task))
    return out


MINI_PAID_RUNS = ('pilot50-mini-pagetext-w8-paid200k-s1', 'batch200-mini-pagetext-w8-paid150k-s1',
                  'batch150-mini-pagetext-w8-paid150k-s1')  # fmt: skip


def mini_tier(task: str) -> str:
    """'hard' if Mini's paid rerun of the task overflowed its cap, else 'unresolved' (Mini
    submitted a patch that failed)."""
    for run in MINI_PAID_RUNS:
        record = RUNS / run / 'records' / f'{task}.json'
        if record.exists():
            return 'hard' if json.loads(record.read_text())['exit_status'] == 'ContextOverflow' else 'unresolved'
    return 'unresolved'


def rows_of(run: str, task: str) -> list[tuple[dict, dict]]:
    record = json.loads((RUNS / run / 'records' / f'{task}.json').read_text())
    messages = json.loads((RUNS / run / record['trajectory']).read_text())['messages']
    calls = [i for i, m in enumerate(messages)
             if m['role'] == 'assistant' and 'seed' in (m.get('extra') or {})]  # fmt: skip
    blocks: dict[int, list[int]] = {}
    for t in range(1, len(calls) + 1):
        blocks.setdefault(whole_turn.packed_turn_count(t, WINDOW), []).append(t)
    image_cache: dict = {}
    text_cache: dict = {}
    out = []
    for number, (packed, turns) in enumerate(blocks.items(), start=1):
        last = calls[turns[-1] - 1]
        history = [to_template(m, True) for m in messages[:last]]
        text_ctx, _, _ = whole_turn.prepare(history, WINDOW, 'text', G, 1.0, text_cache)
        rebuilt = template_model_input(text_ctx, [], 'high', tools=[BASH_TOOL]).length
        recorded = messages[last]['extra']['prompt_tokens']
        assert rebuilt == recorded, f'{task} call {last}: rebuilt {rebuilt}, recorded {recorded}'
        context, pngs, _ = whole_turn.prepare(history, WINDOW, 'images', G, 1.0, image_cache)
        assert len(context) == len(text_ctx), f'{task} call {last}: message counts differ'
        row = [*context, to_template(messages[last], True)]
        tokens = template_model_input(row, pngs, 'high', tools=[BASH_TOOL]).length
        halo, carried = halo_messages(row, pngs, first_trained=turns[0], packed=packed)
        assert carried < sum(m['role'] == 'assistant' for m in halo), f'{task}: nothing trains'
        meta = {'block': number, 'turns': turns, 'carried_turns': carried, 'pages': len(pngs),
                'tokens': tokens}  # fmt: skip
        out.append(({'messages': json.dumps(halo), 'tools': json.dumps([BASH_TOOL]),
                     'effort': 'high'}, meta))  # fmt: skip
    return out


def halo_messages(
    row: list[dict], pngs: list[bytes], first_trained: int, packed: int
) -> tuple[list[dict], int]:
    """Chat-template messages as Halo's VLM rows take them: images as inline PNG data URIs in
    order, tool messages named, `weight: 0` on assistant turns numbered below `first_trained`
    (the row's unpacked assistant turns are numbered from `packed + 1`)."""
    queue = list(pngs)
    out, turn, carried = [], packed, 0
    for m in row:
        content = m.get('content')
        if isinstance(content, list):
            content = [part_of(p, queue) for p in content]
        msg = {'role': m['role'], 'content': content if content is not None else ''}
        if m['role'] == 'assistant':
            turn += 1
            if m.get('reasoning_content'):
                msg['reasoning_content'] = m['reasoning_content']
            if m.get('tool_calls'):
                msg['tool_calls'] = m['tool_calls']
            if turn < first_trained:
                msg['weight'] = 0
                carried += 1
        if m['role'] == 'tool':
            msg['tool_call_id'] = m['tool_call_id']
            msg['name'] = 'bash'
        out.append(msg)
    assert not queue, f'{len(queue)} images left over'
    return out, carried


def part_of(part: dict, queue: list[bytes]) -> dict:
    if part['type'] == 'image':
        return {'type': 'image', 'image': 'data:image/png;base64,' + base64.b64encode(queue.pop(0)).decode()}
    return {'type': 'text', 'text': part['text']}


def summary(index: list[dict], path: Path) -> dict:
    tokens = sorted(r['tokens'] for r in index)
    by_tier = {t: [r for r in index if r['tier'] == t] for t in sorted({r['tier'] for r in index})}
    return {
        'trajectories': len({(r['run'], r['task']) for r in index}),
        'rows': len(index),
        'rows_by_tier': {t: len(v) for t, v in by_tier.items()},
        'trajectories_by_tier': {t: len({r['task'] for r in v}) for t, v in by_tier.items()},
        'tokens_sum': sum(tokens),
        'tokens_median': st.median(tokens),
        'tokens_p90': tokens[len(tokens) * 9 // 10],
        'tokens_max': tokens[-1],
        'rows_over': {str(k): sum(t > k for t in tokens) for k in (60_000, 70_000, 75_000, 79_991, 95_000)},
        'carried_turns': sum(r['carried_turns'] for r in index),
        'trained_turns': sum(len(r['turns']) for r in index),
        'pages': sum(r['pages'] for r in index),
        'file_bytes': path.stat().st_size,
        'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }


if __name__ == '__main__':
    main()
