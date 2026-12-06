import io
import math
from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True, slots=True)
class Page:
    """One rendered page: PNG bytes plus the 0-based half-open line range it shows."""

    png: bytes
    width_px: int
    height_px: int
    line_start: int
    line_end: int


def encode_png(image: Image.Image) -> bytes:
    """Deterministic PNG bytes (no metadata, fixed compression)."""
    buffer = io.BytesIO()
    image.save(buffer, format='PNG', compress_level=6)
    return buffer.getvalue()


def ceil_to_cell(px: float, cell_px: int) -> int:
    """Smallest multiple of cell_px that is >= px (at least one cell)."""
    return max(cell_px, math.ceil(px / cell_px) * cell_px)


def max_lines_per_page(
    width_px: int, line_height_px: int, margin_px: int, max_cells: int, cell_px: int
) -> int:
    """Most text lines that fit on a page of this width without exceeding max_cells."""
    assert width_px % cell_px == 0, f'width {width_px} is not a multiple of {cell_px}'
    max_height_px = (max_cells // (width_px // cell_px)) * cell_px
    lines = (max_height_px - 2 * margin_px) // line_height_px
    if lines < 1:
        raise ValueError(
            f'no line fits: width {width_px}px, line height {line_height_px}px, '
            f'margin {margin_px}px, max cells {max_cells}'
        )
    return lines
