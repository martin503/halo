from pathlib import Path

import pytest

from vtc.render.config import load_render_config

CONFIGS = Path(__file__).parents[2] / 'configs/render'


def test_target_config_loads_with_phase1_parameters() -> None:
    config = load_render_config(CONFIGS / 'plainindent-dejavu-12px-ls125-c40-v0.yaml')
    fields = config.model_dump(
        include={'layout', 'font', 'font_size_px', 'line_spacing', 'cell_px', 'max_height_px'}
    )
    assert fields == {
        'layout': 'plainindent',
        'font': 'DejaVuSansMono.ttf',
        'font_size_px': 12,
        'line_spacing': 1.25,
        'cell_px': 40,
        'max_height_px': 1800,
    }


def test_rejects_file_named_differently_from_its_id(tmp_path: Path) -> None:
    source = (CONFIGS / 'plainindent-dejavu-12px-ls125-c40-v0.yaml').read_text()
    path = tmp_path / 'renamed.yaml'
    path.write_text(source)
    with pytest.raises(ValueError, match='name the file after its id'):
        load_render_config(path)
