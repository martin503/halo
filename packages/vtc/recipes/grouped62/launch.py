"""Run Halo's scripts/training/sft.py in this process, with one experiment-side patch and no Halo change:

With VTC_DUMP_LOGPROBS=<file>, every eval forward of a row of at most VTC_DUMP_MAX_TOKENS tokens (default: any)
scores through the full logits (Halo routes a loss-only eval through the fused loss) and appends one JSON line: the
global step, the row's input ids, and the log-prob of each supervised token (position t, token ids[t], from the logits
at t - 1), as the loss reads them. Longer rows keep the fused loss (full logits of a 41k-token row would not fit). For
the parity checks against vLLM on short text rows: the probes dump every eval row, the main run its short ones.

With VTC_SEQUENTIAL_SAMPLER=1, the train rows are read in file order (`SequentialSampler`) instead of Halo's seeded
shuffle: the grouped run's file holds whole trajectories per optimizer step (group_rows.py).

Run from /workspace (the checkout):  python /exp/launch.py <config.yaml>
"""

import json
import os
import runpy
import sys

import torch
from torch.utils.data import SequentialSampler

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.trainers.sft import DistributedSFTTrainer

SCRIPT = 'scripts/training/sft.py'
CHUNK = 1024


def main() -> None:
    dump = os.environ.get('VTC_DUMP_LOGPROBS')
    if dump:
        _patch_eval_dump(dump)
    if os.environ.get('VTC_SEQUENTIAL_SAMPLER') == '1':
        DistributedSFTTrainer._get_train_sampler = lambda self, *args, **kwargs: SequentialSampler(self.train_dataset)
        print('[vtc] train rows in file order (SequentialSampler)', flush=True)
    sys.argv = [SCRIPT, *sys.argv[1:]]
    runpy.run_path(SCRIPT, run_name='__main__')


def _patch_eval_dump(path: str) -> None:
    max_tokens = int(os.environ.get('VTC_DUMP_MAX_TOKENS', '0')) or None
    compute_loss = DistributedSFTTrainer.compute_loss
    add_forward_inputs = DistributedSFTTrainer._add_trl_forward_inputs

    def add_forward_inputs_with_logits(self, inputs, prediction_loss_only):
        # Halo sets skip_logits from args.prediction_loss_only here, after any caller's value.
        add_forward_inputs(self, inputs, prediction_loss_only)
        if not self.model.training and _dumped(inputs, max_tokens):
            inputs['skip_logits'] = False

    def compute_loss_with_dump(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training or not _dumped(inputs, max_tokens):
            return compute_loss(self, model, inputs, return_outputs, num_items_in_batch)
        ids, labels = inputs['input_ids'].detach().clone(), inputs['labels'].detach().clone()
        loss, outputs = compute_loss(self, model, inputs, True, num_items_in_batch)
        assert outputs.logits is not None, 'the eval forward returned no logits with skip_logits False'
        _append(path, self.state.global_step, ids, labels, outputs.logits, loss)
        return (loss, outputs) if return_outputs else loss

    DistributedSFTTrainer._add_trl_forward_inputs = add_forward_inputs_with_logits
    DistributedSFTTrainer.compute_loss = compute_loss_with_dump


def _dumped(inputs, max_tokens: int | None) -> bool:
    return max_tokens is None or inputs['input_ids'].shape[1] <= max_tokens


@torch.no_grad()
def _append(path: str, step: int, ids: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor, loss) -> None:
    assert ids.shape[0] == 1, f'the dump expects one row per eval batch, got {ids.shape[0]}'
    positions = (labels[0, 1:] != LABEL_IGNORE_INDEX).nonzero().flatten() + 1
    targets = labels[0, positions]
    logprobs = []
    for start in range(0, len(positions), CHUNK):
        rows = logits[0, positions[start:start + CHUNK] - 1].float()
        logprobs.append(rows.log_softmax(-1).gather(-1, targets[start:start + CHUNK, None])[:, 0])
    values = torch.cat(logprobs)
    record = {
        'step': step,
        'input_ids': ids[0].tolist(),
        'positions': positions.tolist(),
        'logprobs': values.tolist(),
        'mean_nll': float(-values.mean()),
        'loss': float(loss),
        'vocab': int(logits.shape[-1]),
    }
    with open(path, 'a') as fh:
        fh.write(json.dumps(record) + '\n')
    print(f'[vtc-dump] step {step}: {len(positions)} tokens, mean nll {record["mean_nll"]:.5f}, '
          f'loss {record["loss"]:.5f}', flush=True)


if __name__ == '__main__':
    main()
