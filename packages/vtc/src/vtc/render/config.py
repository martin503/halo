from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FONTS_DIR = Path(__file__).parent / 'fonts'

type FontFile = Literal['DejaVuSansMono.ttf', 'JetBrainsMono-Regular.ttf']
type MarkerStyle = Literal['arrow', 'angle', 'bracket', 'guillemet']


class RenderConfig(BaseModel):
    """Versioned rendering parameters. Never change a config that already has results."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    layout: Literal['plain', 'packed']
    font: FontFile
    font_size_px: int = Field(ge=4, le=64)
    line_spacing: float = Field(default=1.0, ge=1.0, le=3.0)
    margin_px: int = Field(default=4, ge=0)
    # Packed layout only: characters per column row, and the gap between columns.
    column_chars: int = Field(default=100, ge=16)
    gutter_px: int = Field(default=14, ge=4)
    line_starts_row: bool = False  # True: each source line begins a new row (no flow)
    marker: MarkerStyle = 'arrow'  # see layouts/packed.py MARKERS
    # Plain layout only: a light gray background on every other row, to keep each row's
    # number and text visually aligned.
    row_shading: bool = False
    antialias: bool = True
    # The model's image grid: Glimmer's processor snaps images to 28 px cells (14 px patches,
    # merged 2x2) and Inkling 2 pads them to 40 px patches. Canvases in whole cells reach the
    # model unresized and unpadded (tests/render/test_tokens.py checks Glimmer's).
    cell_px: int = Field(default=28, ge=1)
    max_cells: int = Field(default=4096, ge=1)
    max_width_px: int = Field(default=1792, ge=28)

    @property
    def font_path(self) -> Path:
        return FONTS_DIR / self.font
