from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

FONTS_DIR = Path(__file__).parent / 'fonts'

type FontFile = Literal['DejaVuSansMono.ttf', 'JetBrainsMono-Regular.ttf']
type MarkerStyle = Literal['arrow', 'angle', 'bracket', 'guillemet']


class RenderConfig(BaseModel):
    """Versioned rendering parameters. Never change a config that already has results."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    id: str
    # plain: text as given, one line per row. plainindent: source lines as `N│K│text` rows
    # (line number, leading-space count, the line without them). packed: see layouts/packed.py.
    # stitch: sections of lines drawn cell by cell, markers and escapes set apart by colour, every
    # character drawable (layouts/stitch.py; whole-turn pages).
    layout: Literal['plain', 'plainindent', 'packed', 'stitch']
    font: FontFile
    font_size_px: int = Field(ge=4, le=64)
    line_spacing: float = Field(default=1.0, ge=1.0, le=3.0)
    margin_px: int = Field(default=4, ge=0)
    # Packed layout only: characters per column row, and the gap between columns.
    column_chars: int = Field(default=100, ge=16)
    gutter_px: int = Field(default=14, ge=4)
    line_starts_row: bool = False  # True: each source line begins a new row (no flow)
    marker: MarkerStyle = 'arrow'  # see layouts/packed.py MARKERS
    # Plain and plainindent layouts: a light gray background on every other row, to keep each
    # row's number and text aligned. Tried in Phase 1 stage C2; it didn't help.
    # number and text visually aligned.
    row_shading: bool = False
    antialias: bool = True
    # The model's image grid. Inkling 2 pads images to 40 px patches, one token each, so
    # canvases in whole 40 px cells reach it unpadded (tests/render/test_tokens.py). The 28 px
    # default is Muse Glimmer's grid, kept so configs from the Phase 1 experiment still parse.
    cell_px: int = Field(default=28, ge=1)
    max_cells: int = Field(default=4096, ge=1)
    max_width_px: int = Field(default=1792, ge=28)
    # Plainindent and stitch (required there): page height cap. Phase 1 tested up to 1800 px.
    max_height_px: int | None = Field(default=None, ge=28)
    # Stitch only: fill the unused cells of a short row (not a page's last) with a red block, and
    # give multi-column pages' rounding slack to the gaps between columns.
    fill_short_rows: bool = False
    spread_gutter: bool = False

    @model_validator(mode='after')
    def _paged_layouts_have_height_cap(self) -> 'RenderConfig':
        if self.layout in ('plainindent', 'stitch') and self.max_height_px is None:
            raise ValueError(f'a {self.layout} config needs max_height_px')
        if self.layout == 'stitch' and self.marker != 'bracket':
            raise ValueError(
                'the stitch layout draws `[N:K]` markers in blue: marker must be bracket'
            )
        return self

    @property
    def font_path(self) -> Path:
        return FONTS_DIR / self.font


def load_render_config(path: Path) -> RenderConfig:
    """A render config from its YAML file; the file must be named after the config id."""
    config = RenderConfig.model_validate(yaml.safe_load(path.read_text()))
    if config.id != path.stem:
        raise ValueError(f'{path.name} holds config {config.id!r}; name the file after its id')
    return config
