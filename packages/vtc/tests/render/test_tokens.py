from pathlib import Path

import pytest

from vtc.render.config import load_render_config
from vtc.render.layouts.plain import render_plainindent
from vtc.render.tokens import image_cost

# Needs the Inkling processor files: downloaded from HF Hub on first use.
pytestmark = pytest.mark.network

TARGET = Path(__file__).parents[2] / 'configs/render/plainindent-dejavu-12px-ls125-c40-v0.yaml'


def test_image_cost_is_patches_plus_segment_tokens() -> None:
    # Expected: ceil(W/40) * ceil(H/40) patches, plus <|message_user|>, <|content_image|> and
    # <|end_message|> around each image.
    sizes = [(40, 40), (80, 40), (100, 50), (1800, 1800)]
    costs = {size: image_cost(*size).tokens for size in sizes}
    assert costs == {(40, 40): 4, (80, 40): 5, (100, 50): 9, (1800, 1800): 2028}


def test_partial_patches_are_padded() -> None:
    cost = image_cost(100, 50)
    assert (cost.seen_width_px, cost.seen_height_px) == (120, 80)


def test_target_pages_reach_model_unpadded() -> None:
    config = load_render_config(TARGET)
    lines = [
        ' ' * (4 * (i % 5)) + f'value_{i} = compute({i})' + 'x' * (i % 90) for i in range(300)
    ]
    pages = render_plainindent(lines, 1, config)
    padded = [
        (p.width_px, p.height_px)
        for p in pages
        if (
            image_cost(p.width_px, p.height_px).seen_width_px,
            image_cost(p.width_px, p.height_px).seen_height_px,
        )
        != (p.width_px, p.height_px)
    ]
    assert padded == []
