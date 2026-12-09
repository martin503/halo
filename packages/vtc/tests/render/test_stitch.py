from pathlib import Path

from vtc.render.config import load_render_config
from vtc.render.layouts.stitch import (
    decode_sections,
    grid,
    page_rows,
    page_text,
    render_sections,
)

CONFIG = Path(__file__).parents[2] / 'configs/render/stitch-dejavu-12px-ls125-w60-c40-v0.yaml'
SECTIONS = [
    ('TURN 3 · REASONING', ['Fix the slice data[3:4] first.', '', '  indented by two']),
    ('BASH CALL', ["printf 'a\\tb'"]),
    ('OUTPUT (exit 0)', ['col\tumn', '日本語 and ー', 'x' * 150, '    def f(self):', '']),
    ('NOTE', []),
]


def test_pages_decode_back_to_the_sections_exactly() -> None:
    g = grid(load_render_config(CONFIG))
    rows = [row for page in page_rows(SECTIONS, g) for row in page]
    assert decode_sections(rows) == SECTIONS


def test_rendering_is_deterministic() -> None:
    g = grid(load_render_config(CONFIG))
    first = [p.png for p in render_sections(SECTIONS, g)]
    second = [p.png for p in render_sections(SECTIONS, g)]
    assert first == second


def test_page_text_rows_fit_the_column_and_start_with_the_header() -> None:
    g = grid(load_render_config(CONFIG))
    lines = page_text(SECTIONS, g).split('\n')
    result = {'longest': max(map(len, lines)) <= 60, 'first': lines[0][:30]}
    assert result == {'longest': True, 'first': 'TURN 3 · REASONING[1:0]Fix the'}
