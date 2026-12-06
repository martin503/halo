import io
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

from PIL import Image
from transformers import AutoProcessor
from transformers.processing_utils import ProcessorMixin
from transformers.utils.chat_template_utils import render_jinja_template

GLIMMER_REPO = 'meta-models/Muse-Glimmer-30B'
GLIMMER_REVISION = '1297fd7dfeac4598948a5d15886968435c81c2b7'

# A chat message in the HF chat-template format: image parts are {'type': 'image'} placeholders,
# and the image bytes are passed separately, in order.
type TemplateMessage = dict[str, object]


@dataclass(frozen=True, slots=True)
class ImageCost:
    """What one image costs in the prompt and the size the model actually sees."""

    tokens: int
    seen_width_px: int
    seen_height_px: int


@cache
def load_processor() -> ProcessorMixin:
    """The Glimmer processor at the pinned revision (tokenizer plus image processor)."""
    processor = AutoProcessor.from_pretrained(GLIMMER_REPO, revision=GLIMMER_REVISION)
    assert isinstance(processor, ProcessorMixin), f'unexpected processor {type(processor)}'
    return processor


def count_text_tokens(text: str) -> int:
    """Tokens the text takes as plain text, without special tokens."""
    tokenizer = load_processor().tokenizer
    return len(tokenizer.encode(text, add_special_tokens=False))


def count_prompt_tokens(messages: Sequence[TemplateMessage], images: Sequence[bytes]) -> int:
    """Prompt tokens for a chat (with generation prompt), counted by the Glimmer processor."""
    processor = load_processor()
    encoded = processor(
        text=[render_chat(messages)],
        images=[Image.open(io.BytesIO(png)) for png in images] or None,
        return_tensors='np',
    )
    return int(encoded['input_ids'].shape[1])


def render_chat(messages: Sequence[TemplateMessage]) -> str:
    """The prompt string Glimmer's chat template produces, with the generation prompt."""
    # Same call ProcessorMixin.apply_chat_template makes for tokenize=False; its own signature
    # is annotated for text-only messages.
    processor = load_processor()
    chat_template = processor.chat_template
    assert isinstance(chat_template, str), 'Glimmer processor has no single chat template'
    prompts, _ = render_jinja_template(
        conversations=[list(messages)],
        chat_template=chat_template,
        add_generation_prompt=True,
        **processor.tokenizer.special_tokens_map,
    )
    return prompts[0]


@cache
def image_cost(width_px: int, height_px: int) -> ImageCost:
    """Prompt tokens added by one image of this size, including its start/end markers."""
    png = _blank_png(width_px, height_px)
    with_image = [_user([{'type': 'image'}, {'type': 'text', 'text': 'x'}])]
    without_image = [_user([{'type': 'text', 'text': 'x'}])]
    tokens = count_prompt_tokens(with_image, [png]) - count_prompt_tokens(without_image, [])
    seen_width_px, seen_height_px = _seen_size(png)
    return ImageCost(tokens, seen_width_px, seen_height_px)


def _seen_size(png: bytes) -> tuple[int, int]:
    image_processor = load_processor().image_processor
    encoded = image_processor(images=[Image.open(io.BytesIO(png))], return_tensors='np')
    _, grid_h, grid_w = (int(v) for v in encoded['image_grid_thw'][0])
    patch = image_processor.patch_size
    return grid_w * patch, grid_h * patch


def _user(content: list[dict[str, str]]) -> TemplateMessage:
    return {'role': 'user', 'content': content}


def _blank_png(width_px: int, height_px: int) -> bytes:
    buffer = io.BytesIO()
    Image.new('L', (width_px, height_px), 255).save(buffer, format='PNG')
    return buffer.getvalue()
