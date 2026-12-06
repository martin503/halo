import io

import pytest
from PIL import Image
from pydantic import ValidationError

from vtc.render.config import RenderConfig
from vtc.render.layouts.plain import plainindent_rows, render_plain, render_plainindent


def _config(**overrides: object) -> RenderConfig:
    fields: dict[str, object] = {
        'id': 'test',
        'layout': 'plain',
        'font': 'DejaVuSansMono.ttf',
        'font_size_px': 8,
        'margin_px': 4,
    }
    return RenderConfig.model_validate(fields | overrides)


def _code(n_lines: int, width: int = 40) -> str:
    return '\n'.join(
        f'{i:4d}  ' + ('x = foo(bar) + 1  ' * 10)[: width - 6] for i in range(n_lines)
    )


def test_render_is_deterministic() -> None:
    first = [page.png for page in render_plain(_code(50), _config())]
    second = [page.png for page in render_plain(_code(50), _config())]
    assert first == second


def test_page_size_for_known_text() -> None:
    # DejaVu Sans Mono at 8px: 5px advance, 10px line pitch. 10 lines x 20 chars with a 4px
    # margin need 8 + 100 = 108px each way, rounded up to 4 cells = 112px.
    pages = render_plain('\n'.join(['a' * 20] * 10), _config())
    assert [(p.width_px, p.height_px) for p in pages] == [(112, 112)]


def test_pages_cover_every_line_exactly_once() -> None:
    n_lines = 300
    pages = render_plain(_code(n_lines), _config(max_cells=60))
    ranges = [(p.line_start, p.line_end) for p in pages]
    covered = [i for start, end in ranges for i in range(start, end)]
    assert {'pages': len(pages) > 1, 'covered': covered} == {
        'pages': True,
        'covered': list(range(n_lines)),
    }


def test_pages_are_whole_cells_under_cap() -> None:
    max_cells = 60
    pages = render_plain(_code(300), _config(max_cells=max_cells))
    bad = [
        (p.width_px, p.height_px)
        for p in pages
        if p.width_px % 28
        or p.height_px % 28
        or (p.width_px // 28) * (p.height_px // 28) > max_cells
    ]
    assert bad == []


def test_rejects_character_missing_from_font() -> None:
    with pytest.raises(ValueError, match='no glyph'):
        render_plain('ok\nnot ok: 漢', _config())


def test_rejects_tabs() -> None:
    with pytest.raises(ValueError, match='control character'):
        render_plain('\tindented', _config())


def test_rejects_line_wider_than_limit() -> None:
    with pytest.raises(ValueError, match='does not wrap'):
        render_plain('a' * 400, _config(max_width_px=1792))


def test_page_size_in_40px_cells() -> None:
    # Same text as test_page_size_for_known_text: 108px each way, rounded up to 3 x 40px cells.
    pages = render_plain('\n'.join(['a' * 20] * 10), _config(cell_px=40, max_width_px=1800))
    assert [(p.width_px, p.height_px) for p in pages] == [(120, 120)]


def test_row_shading_grays_every_other_row_background() -> None:
    # 8px DejaVu: 10px pitch, 4px margin, so row r spans y = 4 + 10r .. 13 + 10r. Text ends at
    # x = 104, so x = 110 is background. Gray (235) only on odd rows, and only when enabled.
    def background(**overrides: object) -> list[int]:
        page = render_plain('\n'.join(['a' * 20] * 4), _config(**overrides))[0]
        image = Image.open(io.BytesIO(page.png))
        assert image.mode == 'L', f'expected a grayscale page, got {image.mode}'
        pixels = image.tobytes()  # one byte per pixel, row-major
        return [pixels[(8 + 10 * row) * image.width + 110] for row in range(4)]

    assert {'shaded': background(row_shading=True), 'default': background()} == {
        'shaded': [255, 235, 255, 235],
        'default': [255, 255, 255, 255],
    }


def _indent_config(**overrides: object) -> RenderConfig:
    return _config(
        layout='plainindent', cell_px=40, max_width_px=1800, max_height_px=120, **overrides
    )


def test_plainindent_rows_carry_number_and_indent() -> None:
    rows = plainindent_rows(['def f():', '    return 1', ''], first_line=7)
    assert rows == ['     7│0│def f():', '     8│4│return 1', '     9│0│']


def test_plainindent_pages_split_under_height_cap() -> None:
    # 120 px cap: (120 - 2 * 4) // 10 = 11 rows per page, so 25 lines take 11 + 11 + 3.
    pages = render_plainindent(['x = 1'] * 25, 1, _indent_config())
    assert [(p.line_start, p.line_end) for p in pages] == [(0, 11), (11, 22), (22, 25)]


def test_plainindent_page_width_fits_its_own_rows() -> None:
    # Page 1: 11 rows of 10 chars ('     1│0│a') = 50 + 8 px -> 80 wide, 8 + 110 -> 120 tall.
    # Page 2: 2 rows of 39 chars = 195 + 8 px -> 240 wide, 8 + 20 -> 40 tall.
    pages = render_plainindent(['a'] * 11 + ['b' * 30] * 2, 1, _indent_config())
    assert [(p.width_px, p.height_px) for p in pages] == [(80, 120), (240, 40)]


def test_plainindent_requires_height_cap() -> None:
    with pytest.raises(ValidationError, match='needs max_height_px'):
        _config(layout='plainindent')


def test_plainindent_rejects_page_over_cell_cap() -> None:
    with pytest.raises(ValueError, match='cells, over 2'):
        render_plainindent(['a'] * 11, 1, _indent_config(max_cells=2))
