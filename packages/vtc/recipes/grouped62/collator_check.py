"""Collator check without a GPU, inside the Halo image (this checkout mounted): each row of check.jsonl through the
SFT script's VLM data path (row map with its weight validation, over-length filter, VLMDataCollator), against
(a) the row's `tokens` in check_index.jsonl (vtc's count: Inkling's template + the images' patch tokens), and
(b) a hand count sharing no code with Halo's span search: the tokens transformers' {% generation %} mask gives each
assistant message, summed over the messages without `weight: 0`.

  python /exp/collator_check.py /exp/configs/probe_attn.yaml /exp/data/check.jsonl /exp/data/check_index.jsonl

Prints one JSON line per row and a final summary line {"summary": ...}; exits 1 if any row fails.
"""

import json
import sys
from types import SimpleNamespace

import yaml
from datasets import DatasetDict, load_dataset
from transformers import AutoConfig, AutoProcessor, GenerationConfig

from halo.configs.parser import HaloArgumentParser
from halo.configs.sft import SFTScriptArguments
from halo.entrypoints.data_setup import prepare_raw_vlm_split
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def main(config_path: str, data_path: str, index_path: str) -> None:
    values = yaml.safe_load(open(config_path))
    (args,) = HaloArgumentParser((SFTScriptArguments,)).parse_yaml_file(config_path, allow_extra_keys=True)
    model, revision = values['model_name_or_path'], values['model_revision']
    processor = AutoProcessor.from_pretrained(model, revision=revision)
    tokenizer = processor.tokenizer
    model_config = AutoConfig.from_pretrained(model, revision=revision)
    generation_config = GenerationConfig.from_pretrained(model, revision=revision)
    training_config = SimpleNamespace(max_length=values['max_length'], dataset_num_proc=1, remove_unused_columns=True)

    raw = load_dataset('json', data_files=data_path)['train']
    expected = [json.loads(line) for line in open(index_path)]
    assert len(expected) == len(raw), f'{len(raw)} rows but {len(expected)} index lines'
    ds = DatasetDict({'train': raw, 'test': raw.select([])})
    train, _, collator = prepare_raw_vlm_split(
        ds, args, training_config, processor, tokenizer, model_config, generation_config, desc='check'
    )
    assert len(train) == len(raw), f'the over-length filter dropped {len(raw) - len(train)} of {len(raw)} rows'
    failures = 0
    for i, meta in enumerate(expected):
        batch = collator([train[i]])
        row_tokens = int(batch['input_ids'].shape[1])
        trained = int((batch['labels'] != LABEL_IGNORE_INDEX).sum())
        per_message, weights = _hand_counts(processor, tokenizer, raw[i])
        hand_weighted = sum(n for n, w in zip(per_message, weights, strict=True) if w != 0)
        hand_carried = sum(n for n, w in zip(per_message, weights, strict=True) if w == 0)
        checks = {
            'tokens_equal_index': row_tokens == meta['tokens'],
            'trained_equal_hand_weighted': trained == hand_weighted,
            'trained_positive': trained > 0,
            'carried_turns_match': sum(w == 0 for w in weights) == meta['carried_turns'],
            'trained_turns_match': sum(w != 0 for w in weights) == len(meta['turns']),
        }
        failures += not all(checks.values())
        print(json.dumps({
            'line': meta['line'], 'tier': meta['tier'], 'block': meta['block'], 'pages': meta['pages'],
            'index_tokens': meta['tokens'], 'halo_tokens': row_tokens, 'trained_tokens': trained,
            'hand_weighted': hand_weighted, 'hand_carried': hand_carried, 'checks': checks,
        }), flush=True)
    print(json.dumps({'summary': {'rows': len(expected), 'failed_rows': failures}}), flush=True)
    sys.exit(1 if failures else 0)


def _hand_counts(processor, tokenizer, row) -> tuple[list[int], list]:
    """Tokens per assistant message (runs of transformers' assistant mask) and each message's weight."""
    raw_messages = json.loads(row['messages'])
    weights = [m.get('weight') for m in raw_messages if m['role'] == 'assistant']
    messages = [{k: v for k, v in m.items() if k != 'weight'} for m in raw_messages]
    encoded = tokenizer.apply_chat_template(
        messages,
        chat_template=processor.chat_template,
        tools=json.loads(row['tools']),
        reasoning_effort=row['effort'],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    runs, previous = [], 0
    for flag in encoded['assistant_masks']:
        if flag and not previous:
            runs.append(0)
        if flag:
            runs[-1] += 1
        previous = flag
    assert len(runs) == len(weights), f'{len(runs)} generation runs for {len(weights)} assistant messages'
    return runs, weights


if __name__ == '__main__':
    main(*sys.argv[1:4])
