import math
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache

from PIL import Image, ImageDraw, ImageFont

from vtc.render.config import RenderConfig

# A private-use plane-15 code point no pinned font maps; Pillow draws .notdef for it.
_UNMAPPED = '\U000f0000'


@dataclass(frozen=True, slots=True)
class FontMetrics:
    """Pixel metrics of a font at one size, as Pillow lays it out."""

    advance_px: float
    line_height_px: int


def load_font(config: RenderConfig) -> ImageFont.FreeTypeFont:
    """The config's font at its size, with Pillow's BASIC layout."""
    # BASIC layout: raqm may be missing in the Halo image, and it would change glyph positions.
    return _load_font(str(config.font_path), config.font_size_px)


def font_metrics(font: ImageFont.FreeTypeFont, config: RenderConfig) -> FontMetrics:
    """Advance width of one monospace character and the line pitch, in pixels."""
    ascent, descent = font.getmetrics()
    return FontMetrics(
        advance_px=font.getlength('M'),
        line_height_px=math.ceil((ascent + descent) * config.line_spacing),
    )


def check_drawable(lines: Iterable[str], font: ImageFont.FreeTypeFont) -> None:
    """Raise if a line has a control character or a character the font has no glyph for."""
    advance = font.getlength('M')
    for number, line in enumerate(lines, start=1):
        for char in sorted(set(line)):
            if ord(char) < 0x20 or ord(char) == 0x7F:
                raise ValueError(f'line {number} has control character {char!r}')
            if ord(char) < 0x7F:
                continue
            if _is_missing(font, char):
                raise ValueError(f'line {number}: font has no glyph for {char!r}')
            if font.getlength(char) != advance:
                raise ValueError(f'line {number}: {char!r} is not monospace in this font')


@cache
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


def _is_missing(font: ImageFont.FreeTypeFont, char: str) -> bool:
    return _glyph_pixels(font, char) == _glyph_pixels(font, _UNMAPPED)


def _glyph_pixels(font: ImageFont.FreeTypeFont, char: str) -> bytes:
    size = int(font.size) * 2
    image = Image.new('L', (size, size), 0)
    ImageDraw.Draw(image).text((0, 0), char, font=font, fill=255)
    return image.tobytes()
