import io
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Literal

from PIL import Image
from transformers import AutoProcessor
from transformers.processing_utils import ProcessorMixin
from transformers.utils.chat_template_utils import render_jinja_template

INKLING_REPO = 'thinkingmachines/Inkling-2-Mini'
INKLING_REVISION = 'fcd43a4241eb71e9f56f5f4d4bb125438cc613d9'
IMAGE_TOKEN = '<|unused_200054|>'  # the template's placeholder for one image's patches
PATCH_PX = 40  # Inkling2ImageProcessor pads to 40x40 px patches, one token each, no resizing

# The chat template's named levels ("Thinking effort level: <number>"); it defaults to "high".
type ReasoningEffort = Literal['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max']

# A chat message in the HF chat-template format: image parts are {'type': 'image'} placeholders,
# and the image bytes are passed separately, in order.
type TemplateMessage = dict[str, object]


@dataclass(frozen=True, slots=True)
class ImageCost:
    """What one image adds to the prompt, and the padded size the model actually sees."""

    tokens: int  # patches plus the 3 tokens of the image's own message segment
    seen_width_px: int
    seen_height_px: int


@cache
def load_processor() -> ProcessorMixin:
    """The Inkling-2-Mini processor at the pinned revision (tokenizer plus image processor)."""
    processor = AutoProcessor.from_pretrained(INKLING_REPO, revision=INKLING_REVISION)
    assert isinstance(processor, ProcessorMixin), f'unexpected processor {type(processor)}'
    return processor


def count_text_tokens(text: str) -> int:
    """Tokens the text takes as plain text, without special tokens."""
    tokenizer = load_processor().tokenizer
    return len(tokenizer.encode(text, add_special_tokens=False))


def count_prompt_tokens(
    messages: Sequence[TemplateMessage],
    images: Sequence[bytes],
    effort: ReasoningEffort,
    tools: Sequence[dict] | None = None,
) -> int:
    """Prompt tokens for a chat, counted by the Inkling processor."""
    processor = load_processor()
    encoded = processor(
        text=[render_chat(messages, effort, tools)],
        images=[Image.open(io.BytesIO(png)).convert('RGB') for png in images] or None,
        return_tensors='np',
    )
    return int(encoded['input_ids'].shape[1])


def render_chat(
    messages: Sequence[TemplateMessage],
    effort: ReasoningEffort,
    tools: Sequence[dict] | None = None,
) -> str:
    """The prompt string Inkling's chat template produces, with the tools declared if given.

    The template has no generation prompt: the model writes its own message header.
    """
    # Same call ProcessorMixin.apply_chat_template makes for tokenize=False; its own signature
    # is annotated for text-only messages.
    processor = load_processor()
    chat_template = processor.chat_template
    assert isinstance(chat_template, str), 'Inkling processor has no single chat template'
    prompts, _ = render_jinja_template(
        conversations=[list(messages)],
        chat_template=chat_template,
        tools=list(tools) if tools else None,
        reasoning_effort=effort,
        **processor.tokenizer.special_tokens_map,
    )
    return prompts[0]


@cache
def image_cost(width_px: int, height_px: int) -> ImageCost:
    """Prompt tokens one image of this size adds, measured as a prompt-length difference."""
    png = _blank_png(width_px, height_px)
    with_image = [_user([{'type': 'image'}, {'type': 'text', 'text': 'x'}])]
    without_image = [_user([{'type': 'text', 'text': 'x'}])]
    tokens = count_prompt_tokens(with_image, [png], 'low') - count_prompt_tokens(
        without_image, [], 'low'
    )
    seen_width_px, seen_height_px = _seen_size(png)
    return ImageCost(tokens, seen_width_px, seen_height_px)


def _seen_size(png: bytes) -> tuple[int, int]:
    image_processor = load_processor().image_processor
    image = Image.open(io.BytesIO(png)).convert('RGB')
    encoded = image_processor(images=[image], return_tensors='np')
    _, rows, cols = (int(v) for v in encoded['image_grid_thw'][0])
    return cols * PATCH_PX, rows * PATCH_PX


def _user(content: list[dict[str, str]]) -> TemplateMessage:
    return {'role': 'user', 'content': content}


def _blank_png(width_px: int, height_px: int) -> bytes:
    buffer = io.BytesIO()
    Image.new('L', (width_px, height_px), 255).save(buffer, format='PNG')
    return buffer.getvalue()
