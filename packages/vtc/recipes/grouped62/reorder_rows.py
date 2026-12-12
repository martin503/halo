"""Inside a Modal CPU container: the grouped training file built from the volume's train.jsonl (no second 3.7 GB
upload), checked against group_rows.py's sha256, then saved with the held-out rows as the grouped run's dataset.

  python /exp/reorder_rows.py <data dir> <expected sha256>
"""

import hashlib
import json
import sys
from pathlib import Path

from datasets import load_dataset


def main(data_dir: str, expected: str) -> None:
    data = Path(data_dir)
    lines = [json.loads(line)['line'] for line in open('/exp/data/train_index.jsonl')]
    order = [json.loads(line)['line'] for line in open('/exp/data/train_grouped_index.jsonl')]
    with (data / 'train.jsonl').open('rb') as fh:
        rows = dict(zip(lines, fh.readlines(), strict=True))
    digest = hashlib.sha256()
    target = Path('/tmp/train_grouped.jsonl')
    with target.open('wb') as fh:
        for line in order:
            fh.write(rows[line])
            digest.update(rows[line])
    assert digest.hexdigest() == expected, f'grouped file sha256 {digest.hexdigest()}, expected {expected}'
    ds = load_dataset('json', data_files={'train': str(target), 'test': str(data / 'heldout.jsonl')})
    ds.save_to_disk(str(data / 'split_grouped'))
    print(json.dumps({'grouped': {k: len(v) for k, v in ds.items()}, 'sha256': expected}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
