import math

from PIL import Image, ImageDraw, ImageFont

from vtc.render.config import RenderConfig
from vtc.render.pages import Page, ceil_to_cell, encode_png, max_lines_per_page
from vtc.render.typeface import FontMetrics, check_drawable, font_metrics, load_font

SHADE_GRAY = 235  # background of every other row with row_shading


def render_plain(text: str, config: RenderConfig) -> list[Page]:
    """Render text line per line (no wrapping) onto as few pages as the cell cap allows."""
    assert config.layout == 'plain', f'render_plain got a {config.layout!r} config'
    lines = text.split('\n')
    font = load_font(config)
    check_drawable(lines, font)
    metrics = font_metrics(font, config)
    width_px = page_width_px(lines, metrics, config)
    per_page = max_lines_per_page(
        width_px, metrics.line_height_px, config.margin_px, config.max_cells, config.cell_px
    )
    pages = []
    for start in range(0, len(lines), per_page):
        chunk = lines[start : start + per_page]
        png, height_px = _draw_page(chunk, width_px, font, metrics, config)
        pages.append(Page(png, width_px, height_px, start, start + len(chunk)))
    return pages


def page_width_px(lines: list[str], metrics: FontMetrics, config: RenderConfig) -> int:
    """Canvas width that fits the longest line, rounded up to whole cells."""
    longest = max(len(line) for line in lines)
    width_px = ceil_to_cell(
        2 * config.margin_px + math.ceil(longest * metrics.advance_px), config.cell_px
    )
    if width_px > config.max_width_px:
        raise ValueError(
            f'longest line ({longest} chars) needs {width_px}px, over the '
            f'{config.max_width_px}px limit; the plain layout does not wrap'
        )
    return width_px


def _draw_page(
    lines: list[str],
    width_px: int,
    font: ImageFont.FreeTypeFont,
    metrics: FontMetrics,
    config: RenderConfig,
) -> tuple[bytes, int]:
    height_px = ceil_to_cell(
        2 * config.margin_px + len(lines) * metrics.line_height_px, config.cell_px
    )
    image = Image.new('L', (width_px, height_px), 255)
    draw = ImageDraw.Draw(image)
    draw.fontmode = 'L' if config.antialias else '1'
    for i, line in enumerate(lines):
        y = config.margin_px + i * metrics.line_height_px
        if config.row_shading and i % 2 == 1:
            draw.rectangle(
                [(0, y), (width_px - 1, y + metrics.line_height_px - 1)], fill=SHADE_GRAY
            )
        draw.text((config.margin_px, y), line, font=font, fill=0)
    return encode_png(image), height_px
