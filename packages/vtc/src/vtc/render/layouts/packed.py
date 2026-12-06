import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

from vtc.render.config import MarkerStyle, RenderConfig
from vtc.render.pages import Page, ceil_to_cell, encode_png
from vtc.render.typeface import FontMetrics, check_drawable, font_metrics, load_font

RULE_GRAY = 160


@dataclass(frozen=True, slots=True)
class Marker:
    """A line marker ``{open}N{sep}K{close}``; ``reserved`` chars may not appear in content."""

    open: str
    sep: str
    close: str
    reserved: str

    def format(self, number: int, indent: int) -> str:
        return f'{self.open}{number}{self.sep}{indent}{self.close}'

    @property
    def pattern(self) -> re.Pattern[str]:
        open_, sep, close = (re.escape(c) for c in (self.open, self.sep, self.close))
        return re.compile(rf'{open_}\d+{sep}\d+{close}')


# ASCII markers reserve nothing: their characters are common in code, so only a full marker in
# a line's content is rejected.
MARKERS: dict[MarkerStyle, Marker] = {
    'arrow': Marker('⏎', '│', '│', reserved='⏎│'),
    'angle': Marker('<', ',', '>', reserved=''),
    'bracket': Marker('[', ':', ']', reserved=''),
    'guillemet': Marker('«', '|', '»', reserved='«»'),
}


@dataclass(frozen=True, slots=True)
class _Layout:
    columns: int
    rows_per_column: int
    width_px: int
    height_px: int


def render_packed(lines: Sequence[str], first_line: int, config: RenderConfig) -> list[Page]:
    """Render code lines as one marked stream (``⏎N│K│text``) wrapped into page columns.

    N is the line number and K the count of leading spaces, which are not drawn; the marker's
    characters come from ``config.marker`` (``MARKERS``). A page uses the
    fewest columns that keep it within ``max_width_px`` on each side and ``max_cells``. Pages
    split only between source lines.
    """
    assert config.layout == 'packed', f'render_packed got a {config.layout!r} config'
    entries = [line_entry(first_line + i, line, config.marker) for i, line in enumerate(lines)]
    font = load_font(config)
    check_drawable(entries, font)
    metrics = font_metrics(font, config)
    pages = []
    start = 0
    while start < len(entries):
        end = _page_end(entries, start, metrics, config)
        rows = pack_rows(
            entries[start:end], config.column_chars, config.line_starts_row, config.marker
        )
        layout = _fit(len(rows), metrics, config)
        assert layout is not None, f'lines {start}-{end} were paged but do not fit a page'
        png = _draw_page(rows, layout, font, metrics, config)
        pages.append(Page(png, layout.width_px, layout.height_px, start, end))
        start = end
    return pages


def line_entry(number: int, line: str, marker: MarkerStyle = 'arrow') -> str:
    """One source line in packed form: a marker (``⏎N│K│``) then the line without its indent."""
    style = MARKERS[marker]
    content = line.lstrip(' ')
    if any(char in content for char in style.reserved):
        raise ValueError(f'line {number} contains a packed-layout marker character')
    if style.pattern.search(content):
        raise ValueError(f'line {number} contains text that reads as a {marker} marker')
    return style.format(number, len(line) - len(content)) + content


def pack_rows(
    entries: Sequence[str],
    width: int,
    line_starts_row: bool = False,
    marker: MarkerStyle = 'arrow',
) -> list[str]:
    """Wrap the joined entries into rows of at most ``width`` characters.

    Concatenating the rows gives back the stream exactly. A row never splits a marker, and never
    starts or ends with a space, so every space is drawn between two visible characters. With
    ``line_starts_row``, every entry begins on a new row instead of flowing on from the last.
    """
    if line_starts_row:
        return [row for entry in entries for row in pack_rows([entry], width, marker=marker)]
    stream = ''.join(entries)
    allowed = _allowed_breaks(entries, MARKERS[marker])
    rows = []
    start = 0
    while start < len(stream):
        end = min(start + width, len(stream))
        if end < len(stream):
            end = next((b for b in range(end, start, -1) if allowed[b]), start)
        if end == start:
            raise ValueError(f'no allowed row break within {width} chars at offset {start}')
        rows.append(stream[start:end])
        start = end
    return rows


def _allowed_breaks(entries: Sequence[str], marker: Marker) -> list[bool]:
    # allowed[i]: a row may start at stream index i.
    allowed: list[bool] = []
    previous = ''
    for entry in entries:
        head = marker.pattern.match(entry)
        assert head is not None, f'entry does not start with a marker: {entry[:20]!r}'
        content_start = head.end()
        for i, char in enumerate(entry):
            in_marker = 0 < i < content_start
            allowed.append(not in_marker and char != ' ' and previous != ' ')
            previous = char
    allowed.append(True)
    return allowed


def _page_end(
    entries: Sequence[str], start: int, metrics: FontMetrics, config: RenderConfig
) -> int:
    def fits(end: int) -> bool:
        rows = pack_rows(
            entries[start:end], config.column_chars, config.line_starts_row, config.marker
        )
        return _fit(len(rows), metrics, config) is not None

    if not fits(start + 1):
        raise ValueError(f'line {start} alone does not fit on one page')
    end = start + 1
    while end < len(entries) and fits(end + 1):
        end += 1
    return end


def _fit(n_rows: int, metrics: FontMetrics, config: RenderConfig) -> _Layout | None:
    """The page with the fewest columns that holds n_rows within the size and cell caps."""
    column_px = math.ceil(config.column_chars * metrics.advance_px)
    margin, gutter = config.margin_px, config.gutter_px
    for columns in range(1, n_rows + 1):
        width_px = ceil_to_cell(
            2 * margin + columns * column_px + (columns - 1) * gutter, config.cell_px
        )
        if width_px > config.max_width_px:
            return None
        per_column = math.ceil(n_rows / columns)
        height_px = ceil_to_cell(2 * margin + per_column * metrics.line_height_px, config.cell_px)
        cells = (width_px // config.cell_px) * (height_px // config.cell_px)
        if height_px <= config.max_width_px and cells <= config.max_cells:
            return _Layout(columns, per_column, width_px, height_px)
    return None


def _draw_page(
    rows: list[str],
    layout: _Layout,
    font: ImageFont.FreeTypeFont,
    metrics: FontMetrics,
    config: RenderConfig,
) -> bytes:
    column_px = math.ceil(config.column_chars * metrics.advance_px)
    margin, gutter = config.margin_px, config.gutter_px
    image = Image.new('L', (layout.width_px, layout.height_px), 255)
    draw = ImageDraw.Draw(image)
    draw.fontmode = 'L' if config.antialias else '1'
    per_column = layout.rows_per_column
    for column in range(layout.columns):
        x = margin + column * (column_px + gutter)
        if column > 0:
            rule_x = x - (gutter + 1) // 2
            bottom = layout.height_px - margin - 1
            draw.line([(rule_x, margin), (rule_x, bottom)], fill=RULE_GRAY)
        for r, row in enumerate(rows[column * per_column : (column + 1) * per_column]):
            draw.text((x, margin + r * metrics.line_height_px), row, font=font, fill=0)
    return encode_png(image)
