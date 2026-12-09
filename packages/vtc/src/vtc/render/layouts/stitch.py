import math
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from vtc.render.config import RenderConfig
from vtc.render.pages import ceil_to_cell, encode_png
from vtc.render.typeface import _is_missing, load_font

# Sections of lines drawn cell by cell on a monospace grid (whole-turn pages, PLAN.md decision log
# 2026-12-08). A section is a header (white on dark gray, always starting a row) and its lines;
# each line starts with a blue `[N:K]` marker (N its number within the section, K its leading
# spaces), then its characters without the indentation. A character the font can't draw at the
# grid's advance becomes a Python escape unit (`\t`, `\x1b`, `ー`) drawn in purple on a tint:
# the unit stands for one character. Rows hold whole units and a row break means "join with
# nothing", so nothing a line contains is refused or mistaken for a marker; `decode_sections`
# recovers the input exactly.

type Kind = Literal['text', 'escape', 'open', 'number', 'sep', 'indent', 'close', 'header']
type Section = tuple[str, list[str]]  # (header, lines)

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RULE = (160, 160, 160)  # column separators
FILL = (205, 20, 20)  # red: the unused cells of a short row
MARKER = (25, 75, 215)  # blue: the brackets, digits and colon of `[N:K]`
ESCAPE_FG = (120, 30, 160)
ESCAPE_BG = (236, 224, 246)
HEADER_BG = (60, 60, 60)


@dataclass(frozen=True, slots=True)
class Cell:
    glyph: str  # one character drawn in this cell
    kind: Kind
    unit: int  # cells with the same unit id are never split across rows


@dataclass(frozen=True, slots=True)
class StitchPage:
    png: bytes
    width_px: int
    height_px: int


@dataclass(frozen=True, slots=True)
class Grid:
    """A stitch config's font and pixel geometry."""

    config: RenderConfig
    font: ImageFont.FreeTypeFont

    @property
    def advance_px(self) -> float:
        return self.font.getlength('M')

    @property
    def line_height_px(self) -> int:
        ascent, descent = self.font.getmetrics()
        return math.ceil((ascent + descent) * self.config.line_spacing)


def grid(config: RenderConfig) -> Grid:
    assert config.layout == 'stitch', f'not a stitch config: {config.id}'
    return Grid(config, load_font(config))


def render_sections(sections: list[Section], g: Grid) -> list[StitchPage]:
    """The sections' pages: each holds as many whole entries (header or line) as fit."""
    return [_draw(rows, g) for rows in page_rows(sections, g)]


def page_text(sections: list[Section], g: Grid) -> str:
    """What the pages draw, as text: one row per line, glyphs only, pages simply continuing."""
    return '\n'.join(
        ''.join(cell.glyph for cell in row) for rows in page_rows(sections, g) for row in rows
    )


def page_rows(sections: list[Section], g: Grid) -> list[list[list[Cell]]]:
    """Each page's rows; pages split only between entries, each as full as the caps allow."""
    entries = encode_sections(sections, g)
    width = g.config.column_chars

    def fits(a: int, b: int) -> bool:
        return _fit(len(wrap(entries[a:b], width)), g) is not None

    pages, start = [], 0
    while start < len(entries):
        if not fits(start, start + 1):
            raise ValueError(f'entry {start + 1} alone does not fit on one page')
        # More entries never take fewer rows, so the last end that fits is found by search.
        good, step = start + 1, 1
        while good + step <= len(entries) and fits(start, good + step):
            good, step = good + step, step * 2
        bad = min(good + step, len(entries) + 1)
        while bad - good > 1:
            mid = (good + bad) // 2
            good, bad = (mid, bad) if fits(start, mid) else (good, mid)
        pages.append(wrap(entries[start:good], width))
        start = good
    return pages


def encode_sections(sections: list[Section], g: Grid) -> list[list[Cell]]:
    """A header entry (one unit) per section, then its lines numbered from 1; units unique."""
    entries: list[list[Cell]] = []
    offset = 0
    for header, lines in sections:
        entries.append([Cell(c, 'header', offset) for c in header])
        offset += 1
        for entry in encode(lines, g):
            entries.append([Cell(c.glyph, c.kind, c.unit + offset) for c in entry])
        offset = max((c.unit for e in entries for c in e), default=offset) + 1
    return entries


def encode(lines: list[str], g: Grid) -> list[list[Cell]]:
    """One entry per line: its marker unit, then one unit per character."""
    unit = 0
    entries = []
    for number, line in enumerate(lines, start=1):
        content = line.lstrip(' ')
        cells = [Cell(c, k, unit) for c, k in marker_cells(number, len(line) - len(content))]
        for char in content:
            unit += 1
            if drawable(char, g):
                cells.append(Cell(char, 'text', unit))
            else:
                cells.extend(Cell(c, 'escape', unit) for c in escape(char))
        unit += 1
        entries.append(cells)
    return entries


def marker_cells(number: int, indent: int) -> list[tuple[str, Kind]]:
    return [
        ('[', 'open'),
        *((c, 'number') for c in str(number)),
        (':', 'sep'),
        *((c, 'indent') for c in str(indent)),
        (']', 'close'),
    ]


def drawable(char: str, g: Grid) -> bool:
    code = ord(char)
    if code < 0x20 or 0x7F <= code < 0xA0:
        return False
    if code < 0x7F:
        return True
    return not _is_missing(g.font, char) and g.font.getlength(char) == g.advance_px


def escape(char: str) -> str:
    """Python-style escape for one character."""
    code = ord(char)
    named = {'\t': '\\t', '\r': '\\r', '\x0b': '\\v', '\x0c': '\\f', '\x00': '\\0'}
    if char in named:
        return named[char]
    if code < 0x100:
        return f'\\x{code:02x}'
    if code < 0x10000:
        return f'\\u{code:04x}'
    return f'\\U{code:08x}'


def wrap(entries: list[list[Cell]], width: int) -> list[list[Cell]]:
    """Fill rows of at most `width` cells with whole units, flowing across lines."""
    stream = [cell for entry in entries for cell in entry]
    starts = [i for i, c in enumerate(stream) if i == 0 or c.unit != stream[i - 1].unit]
    unit_starts = set(starts)
    allowed = {
        i for i in starts if i == 0 or (stream[i].glyph != ' ' and stream[i - 1].glyph != ' ')
    }
    headers = [i for i in starts if i > 0 and stream[i].kind == 'header']
    rows, start = [], 0
    while start < len(stream):
        end = min(start + width, len(stream))
        forced = next((h for h in headers if start < h <= end), None)
        if forced is not None:
            end = forced  # a section header always starts a new row
        elif end < len(stream):
            # Prefer a break away from spaces if it keeps the row at least half full.
            half = start + width // 2
            fallback = next((b for b in range(end, start, -1) if b in unit_starts), start)
            end = next((b for b in range(end, half, -1) if b in allowed), fallback)
        if end == start:
            raise ValueError(f'no allowed row break within {width} cells at {start}')
        rows.append(stream[start:end])
        start = end
    return rows


def decode_sections(rows: list[list[Cell]]) -> list[Section]:
    """The (header, lines) sections back from the cells."""
    cells = [c for row in rows for c in row]
    sections: list[tuple[str, list[Cell]]] = []
    for i, cell in enumerate(cells):
        if cell.kind == 'header':
            if i == 0 or cells[i - 1].unit != cell.unit:
                sections.append(('', []))
            sections[-1] = (sections[-1][0] + cell.glyph, sections[-1][1])
            continue
        assert sections, 'cells before the first header'
        sections[-1][1].append(cell)
    return [(header, _decode_lines(body) if body else []) for header, body in sections]


def _decode_lines(cells: list[Cell]) -> list[str]:
    lines: list[str] = []
    current: list[str] | None = None
    indent = ''
    escape_buffer = ''
    previous_unit = None
    for i, cell in enumerate(cells):
        new_unit = cell.unit != previous_unit
        previous_unit = cell.unit
        if cell.kind == 'escape':
            escape_buffer += cell.glyph
            if i + 1 == len(cells) or cells[i + 1].unit != cell.unit:
                assert current is not None, 'escape before any marker'
                current.append(escape_buffer.encode().decode('unicode_escape'))
                escape_buffer = ''
            continue
        if cell.kind == 'text':
            assert current is not None, 'text before any marker'
            current.append(cell.glyph)
            continue
        if new_unit:  # a new marker: close the previous line
            if current is not None:
                lines.append(' ' * int(indent or 0) + ''.join(current))
            current, indent = [], ''
        if cell.kind == 'indent':
            indent += cell.glyph
    if current is not None:
        lines.append(' ' * int(indent or 0) + ''.join(current))
    return lines


def _fit(n_rows: int, g: Grid) -> tuple[int, int, int, int] | None:
    """(columns, rows per column, width, height) of the narrowest page holding the rows."""
    config = g.config
    assert config.max_height_px is not None, 'the config validator requires max_height_px'
    column_px = math.ceil(config.column_chars * g.advance_px)
    for columns in range(1, n_rows + 1):
        width = ceil_to_cell(
            2 * config.margin_px + columns * column_px + (columns - 1) * config.gutter_px,
            config.cell_px,
        )
        if width > config.max_width_px:
            return None
        per_column = math.ceil(n_rows / columns)
        height = ceil_to_cell(2 * config.margin_px + per_column * g.line_height_px, config.cell_px)
        cells = (width // config.cell_px) * (height // config.cell_px)
        if height <= config.max_height_px and cells <= config.max_cells:
            return columns, per_column, width, height
    return None


def _draw(rows: list[list[Cell]], g: Grid) -> StitchPage:
    fit = _fit(len(rows), g)
    assert fit is not None, 'page_rows only makes pages that fit'
    columns, per_column, width, height = fit
    config = g.config
    image = Image.new('RGB', (width, height), WHITE)
    draw = ImageDraw.Draw(image)
    draw.fontmode = 'L'
    advance, line_height = g.advance_px, g.line_height_px
    column_px = math.ceil(config.column_chars * advance)
    gutter = config.gutter_px
    if config.spread_gutter and columns > 1:
        used = 2 * config.margin_px + columns * column_px + (columns - 1) * gutter
        gutter += (width - used) // (columns - 1)
    for column in range(columns):
        x0 = config.margin_px + column * (column_px + gutter)
        if column > 0:
            rule_x = x0 - (gutter + 1) // 2
            draw.line(
                [(rule_x, config.margin_px), (rule_x, height - config.margin_px - 1)], fill=RULE
            )
        for r, row in enumerate(rows[column * per_column : (column + 1) * per_column]):
            y = config.margin_px + r * line_height
            last_row = column * per_column + r == len(rows) - 1
            if config.fill_short_rows and not last_row and len(row) < config.column_chars:
                left = round(x0 + len(row) * advance) + 1
                right = round(x0 + config.column_chars * advance) - 1
                draw.rectangle((left, y + 2, right, y + line_height - 3), fill=FILL)
            for i, cell in enumerate(row):
                _draw_cell(draw, x0 + i * advance, y, advance, line_height, cell, g.font)
    return StitchPage(encode_png(image), width, height)


def _draw_cell(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: int,
    advance: float,
    line_height: int,
    cell: Cell,
    font: ImageFont.FreeTypeFont,
) -> None:
    box = (round(x), y, round(x + advance) - 1, y + line_height - 1)
    color = BLACK
    if cell.kind == 'header':
        draw.rectangle(box, fill=HEADER_BG)
        color = WHITE
    elif cell.kind == 'escape':
        draw.rectangle(box, fill=ESCAPE_BG)
        color = ESCAPE_FG
    elif cell.kind != 'text':
        color = MARKER
    draw.text((round(x), y), cell.glyph, font=font, fill=color)
