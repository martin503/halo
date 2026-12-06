import re

import pytest

from vtc.render.config import MarkerStyle, RenderConfig
from vtc.render.layouts.packed import line_entry, pack_rows, render_packed

CODE = [
    'def f(x):',
    '    if x:',
    '',
    '',
    '                return  {"a":  1}  # deep, with inner double spaces',
    '    return 2',
    '',
    'class VeryLongNameThatKeepsGoing(Base):  value = compute(alpha, beta, gamma, delta, eps)',
    '  odd_indent = 1',
]


def _decode(stream: str) -> list[tuple[int, str]]:
    lines = []
    for part in stream.split('⏎')[1:]:
        number, indent, content = part.split('│', 2)
        lines.append((int(number), ' ' * int(indent) + content))
    return lines


def _config(**overrides: object) -> RenderConfig:
    fields: dict[str, object] = {
        'id': 'test',
        'layout': 'packed',
        'font': 'DejaVuSansMono.ttf',
        'font_size_px': 8,
        'margin_px': 4,
        'column_chars': 20,
    }
    return RenderConfig.model_validate(fields | overrides)


def test_rows_round_trip_to_original_lines() -> None:
    rows = pack_rows([line_entry(41 + i, line) for i, line in enumerate(CODE)], width=30)
    assert _decode(''.join(rows)) == list(enumerate(CODE, start=41))


def test_rows_never_split_markers_or_touch_spaces() -> None:
    width = 30
    rows = pack_rows([line_entry(41 + i, line) for i, line in enumerate(CODE)], width)
    bad = [
        row
        for i, row in enumerate(rows)
        if len(row) > width
        or row.startswith(' ')
        or row.endswith(' ')
        or re.search(r'⏎(\d+(│\d*)?)?$', row)  # a marker cut at the row's end
        or (i > 0 and re.search(r'⏎(\d+(│\d*)?)?$', rows[i - 1]))
    ]
    assert bad == []


def test_page_size_for_single_short_line() -> None:
    # DejaVu 8px: 5px advance, 10px pitch. One 20-char column = 100px; '⏎1│0│x' is one row.
    # Width 4 + 100 + 4 = 108 -> 112px; height 4 + 10 + 4 = 18 -> 28px.
    pages = render_packed(['x'], first_line=1, config=_config())
    assert [(p.width_px, p.height_px) for p in pages] == [(112, 28)]


def test_render_is_deterministic() -> None:
    first = [p.png for p in render_packed(CODE * 5, 1, _config())]
    second = [p.png for p in render_packed(CODE * 5, 1, _config())]
    assert first == second


def test_pages_cover_every_line_exactly_once() -> None:
    lines = CODE * 40
    pages = render_packed(lines, 1, _config(max_cells=40))
    covered = [i for p in pages for i in range(p.line_start, p.line_end)]
    assert {'pages': len(pages) > 1, 'covered': covered} == {
        'pages': True,
        'covered': list(range(len(lines))),
    }


def test_rejects_marker_character_in_content() -> None:
    with pytest.raises(ValueError, match='marker character'):
        line_entry(1, 'box │ drawing')


def test_rejects_space_run_longer_than_a_row() -> None:
    with pytest.raises(ValueError, match='no allowed row break'):
        pack_rows([line_entry(1, 'a' + ' ' * 40 + 'b')], width=20)


def test_second_column_only_when_one_column_is_too_tall() -> None:
    # 40 lines numbered 10-49, each '⏎NN│0│' + 14 chars = exactly one 20-char row. With pages
    # capped at 280px a side, one 100px column holds (280 - 8) // 10 = 27 rows, so 40 rows take
    # 2 columns of 20: width 4 + 100 + 14 + 100 + 4 = 222 -> 224, height 4 + 200 + 4 -> 224.
    pages = render_packed(['abcdefghijklmn'] * 40, 10, _config(max_width_px=280))
    assert [(p.width_px, p.height_px) for p in pages] == [(224, 224)]


def test_line_starts_row_round_trips_and_starts_each_line_on_a_row() -> None:
    entries = [line_entry(41 + i, line) for i, line in enumerate(CODE)]
    rows = pack_rows(entries, width=30, line_starts_row=True)
    line_rows = [row for row in rows if row.startswith('⏎')]
    assert {
        'decoded': _decode(''.join(rows)),
        'rows starting a line': len(line_rows),
        'markers per row': max(row.count('⏎') for row in rows),
    } == {
        'decoded': list(enumerate(CODE, start=41)),
        'rows starting a line': len(CODE),
        'markers per row': 1,
    }


# Marker characters written out independently of MARKERS: (open, sep, close).
STYLES: dict[MarkerStyle, tuple[str, str, str]] = {
    'arrow': ('⏎', '│', '│'),
    'angle': ('<', ',', '>'),
    'bracket': ('[', ':', ']'),
    'guillemet': ('«', '|', '»'),
}
# Code using the ASCII markers' characters (but no full marker): it must round-trip unharmed.
CODE_WITH_ASCII_MARKS = [
    *CODE,
    '    pairs = {k: v[1:] + v[:4] for k, v in d.items() if x < 3 > y}',
]


def _decode_numbered(stream: str, style: tuple[str, str, str], first: int, n: int) -> list[str]:
    """Lines found by locating each expected marker in turn (line numbers are consecutive)."""
    open_, sep, close = style
    starts = []
    position = 0
    for number in range(first, first + n):
        start = stream.index(f'{open_}{number}{sep}', position)
        indent_end = stream.index(close, start + len(f'{open_}{number}{sep}'))
        indent = int(stream[start + len(f'{open_}{number}{sep}') : indent_end])
        starts.append((start, indent_end + 1, indent))
        position = indent_end + 1
    ends = [s for s, _, _ in starts[1:]] + [len(stream)]
    return [' ' * indent + stream[body:end] for (_, body, indent), end in zip(starts, ends)]


@pytest.mark.parametrize('marker', ['angle', 'bracket', 'guillemet'])
@pytest.mark.parametrize('line_starts_row', [False, True])
def test_marker_styles_round_trip(marker: MarkerStyle, line_starts_row: bool) -> None:
    lines = CODE_WITH_ASCII_MARKS
    entries = [line_entry(41 + i, line, marker) for i, line in enumerate(lines)]
    rows = pack_rows(entries, width=30, line_starts_row=line_starts_row, marker=marker)
    assert _decode_numbered(''.join(rows), STYLES[marker], 41, len(lines)) == lines


@pytest.mark.parametrize('marker', ['angle', 'bracket', 'guillemet'])
def test_marker_styles_never_split_a_marker(marker: MarkerStyle) -> None:
    open_, sep, _ = (re.escape(c) for c in STYLES[marker])
    cut = re.compile(f'{open_}(\\d+({sep}\\d*)?)?$')  # a marker without its closing char
    entries = [line_entry(41 + i, line, marker) for i, line in enumerate(CODE_WITH_ASCII_MARKS)]
    rows = pack_rows(entries, width=30, marker=marker)
    assert [row for row in rows if cut.search(row) or len(row) > 30] == []


def test_entry_formats_for_each_style() -> None:
    entries = {m: line_entry(12, '    x = 1', m) for m in STYLES}
    assert entries == {
        'arrow': '⏎12│4│x = 1',
        'angle': '<12,4>x = 1',
        'bracket': '[12:4]x = 1',
        'guillemet': '«12|4»x = 1',
    }


def test_rejects_content_that_reads_as_a_marker() -> None:
    with pytest.raises(ValueError, match='reads as a bracket marker'):
        line_entry(1, 'y = x[12:4]', 'bracket')


def test_default_config_renders_arrow_markers() -> None:
    explicit = [p.png for p in render_packed(CODE, 1, _config(marker='arrow'))]
    default = [p.png for p in render_packed(CODE, 1, _config())]
    assert explicit == default
