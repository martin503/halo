import re
from pathlib import Path

import pytest

from vtc.context.whole_turn import observation_sections, packed_turn_count, prepare, system_note
from vtc.render.config import load_render_config
from vtc.render.layouts.stitch import grid

CONFIG = Path(__file__).parents[2] / 'configs/render/stitch-dejavu-12px-ls125-w60-c40-v0.yaml'


def test_packed_turn_count_by_hand_for_window_8() -> None:
    counts = {t: packed_turn_count(t, 8) for t in (1, 8, 9, 15, 16, 22, 23)}
    assert counts == {1: 0, 8: 0, 9: 7, 15: 7, 16: 14, 22: 14, 23: 21}


def test_observation_sections_split_output_head_tail_and_notes() -> None:
    content = (
        '<returncode>1</returncode>\n<warning>\nlong\n</warning>\n'
        '<output_head>\na\nb\n</output_head>\n<elided_chars>\n9 characters elided\n'
        '</elided_chars>\n<output_tail>\nz\n</output_tail>'
    )
    assert observation_sections(content) == [
        ('OUTPUT START (exit 1)', ['a', 'b']),
        ('OUTPUT END', ['z']),
        (
            'NOTE',
            [
                '<warning>',
                'long',
                '</warning>',
                '<elided_chars>',
                '9 characters elided',
                '</elided_chars>',
            ],
        ),
    ]


def _conversation(turns: int) -> list[dict]:
    messages: list[dict] = [
        {'role': 'system', 'content': 'S'},
        {'role': 'user', 'content': 'issue'},
    ]
    for t in range(turns):
        messages.append(
            {
                'role': 'assistant',
                'content': '',
                'reasoning_content': f'Look at file {t}.' * 30,
                'tool_calls': [
                    {
                        'id': f'c{t}',
                        'type': 'function',
                        'function': {'name': 'bash', 'arguments': {'command': f'cat f{t}.py'}},
                    }
                ],
            }
        )
        body = '\n'.join(f'    line {i} of file {t} = value_{i}' for i in range(40))
        messages.append(
            {
                'role': 'tool',
                'tool_call_id': f'c{t}',
                'content': f'<returncode>0</returncode>\n<output>\n{body}\n</output>',
            }
        )
    return messages


@pytest.fixture(scope='module')
def both() -> dict[str, tuple[list[dict], list[bytes], dict[str, int]]]:
    g = grid(load_render_config(CONFIG))
    history = _conversation(9)  # the model is about to write turn 10: 7 turns packed
    return {mode: prepare(history, 8, mode, g, 1.0, {}) for mode in ('images', 'text')}


def test_text_and_image_modes_pack_the_same_turns_and_keep_the_rest(both: dict) -> None:
    (img, pngs, img_counts), (txt, txt_pngs, txt_counts) = both['images'], both['text']
    packed_img = [
        i
        for i, m in enumerate(img)
        if isinstance(m['content'], list) and m['content'][0]['type'] == 'image'
    ]
    packed_txt = [
        i
        for i, m in enumerate(txt)
        if isinstance(m['content'], str) and m['content'].startswith('TURN ')
    ]
    result = {
        'packed': (img_counts['turns_rendered'], txt_counts['turns_rendered']),
        'same_positions': packed_img == packed_txt == list(range(2, 9)),
        'rest_equal': [m for i, m in enumerate(img[1:], 1) if i not in packed_img]
        == [m for i, m in enumerate(txt[1:], 1) if i not in packed_txt],
        'pages': (len(pngs) >= 7, len(txt_pngs)),
        'recent_turns_raw': [m['role'] for m in txt[9:]],
    }
    assert result == {
        'packed': (7, 7),
        'same_positions': True,
        'rest_equal': True,
        'pages': (True, 0),
        'recent_turns_raw': ['assistant', 'tool', 'assistant', 'tool'],
    }


def test_text_note_names_no_drawing() -> None:
    words = r'image|purple|red block|blue|column|dark gray'
    result = {
        'text': re.findall(words, system_note(8, 'text'), re.I),
        'images_mentions_blue': 'drawn in blue' in system_note(8, 'images'),
    }
    assert result == {'text': [], 'images_mentions_blue': True}
