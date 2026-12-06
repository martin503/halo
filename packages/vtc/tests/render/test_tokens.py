import pytest

from vtc.render.config import RenderConfig
from vtc.render.layouts.plain import render_plain
from vtc.render.tokens import image_cost

# Needs the Glimmer processor files: downloaded from HF Hub on first use.
pytestmark = pytest.mark.network


def test_image_cost_is_cells_plus_two_markers() -> None:
    # Expected: (W/28) * (H/28) cells, plus <|image_start|> and <|image_end|>.
    sizes = [(28, 28), (224, 224), (896, 896), (1792, 1792), (560, 280)]
    costs = {size: image_cost(*size).tokens for size in sizes}
    assert costs == {
        (28, 28): 3,
        (224, 224): 66,
        (896, 896): 1026,
        (1792, 1792): 4098,
        (560, 280): 202,
    }


def test_non_cell_canvas_is_resampled() -> None:
    cost = image_cost(512, 512)
    assert (cost.seen_width_px, cost.seen_height_px) == (532, 532)


def test_rendered_pages_reach_model_unresized() -> None:
    config = RenderConfig(
        id='test', layout='plain', font='JetBrainsMono-Regular.ttf', font_size_px=9
    )
    pages = render_plain('\n'.join(f'line {i}: ' + 'y' * (i % 70) for i in range(400)), config)
    resized = [
        (p.width_px, p.height_px)
        for p in pages
        if (
            image_cost(p.width_px, p.height_px).seen_width_px,
            image_cost(p.width_px, p.height_px).seen_height_px,
        )
        != (p.width_px, p.height_px)
    ]
    assert resized == []
