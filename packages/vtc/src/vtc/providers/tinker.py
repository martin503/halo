import io
import os
from collections.abc import Sequence

import pyqwest
import tinker
import tinker._base_client as tinker_base_client
from PIL import Image
from pyqwest.httpx import AsyncPyqwestTransport

from vtc.providers.base import Completion, ImagePart, Message, Sampling, TextPart, Usage
from vtc.render.tokens import (
    IMAGE_TOKEN,
    ReasoningEffort,
    TemplateMessage,
    count_prompt_tokens,
    image_cost,
    load_processor,
    render_chat,
)

FREE_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'
PAID_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:262144'
THINKING, ANSWER, END = '<|content_thinking|>', '<|content_text|>', '<|end_message|>'


class TinkerProvider:
    """Inkling-2-Mini sampled on Tinker from token-level prompts (text and image chunks)."""

    def __init__(self, model: str, client: tinker.SamplingClient) -> None:
        self.model = model
        self._client = client

    @classmethod
    async def connect(cls, model: str = FREE_MODEL) -> 'TinkerProvider':
        _use_ca_bundle_if_set()
        client = await tinker.ServiceClient().create_sampling_client(base_model=model)
        return cls(model, client)

    async def chat(self, messages: Sequence[Message], sampling: Sampling) -> Completion:
        model_input = build_model_input(messages, sampling.effort)
        params = tinker.SamplingParams(
            max_tokens=sampling.max_tokens, seed=sampling.seed, temperature=sampling.temperature
        )
        response = await self._client.sample(
            prompt=model_input, num_samples=1, sampling_params=params
        )
        sequence = response.sequences[0]
        tokens = list(sequence.tokens)
        tokenizer = load_processor().tokenizer
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        thinking, text = parse_reply(raw)
        answer_id = tokenizer.convert_tokens_to_ids(ANSWER)
        usage = Usage(
            prompt_tokens=model_input.length,
            completion_tokens=len(tokens),
            reasoning_tokens=tokens.index(answer_id) if answer_id in tokens else len(tokens),
            cached_prompt_tokens=response.prompt_cache_hit_tokens,
        )
        return Completion(
            text=text,
            thinking=thinking,
            finish_reason=sequence.stop_reason,
            usage=usage,
            raw=raw,
            provider=f'tinker:{self.model}',
        )


def build_model_input(messages: Sequence[Message], effort: ReasoningEffort) -> tinker.ModelInput:
    """The rendered chat as Tinker chunks: text tokens, with an image chunk at each image slot."""
    template_messages, pngs = to_template(messages)
    return template_model_input(template_messages, pngs, effort)


def template_model_input(
    template_messages: Sequence[TemplateMessage],
    pngs: Sequence[bytes],
    effort: ReasoningEffort,
    tools: Sequence[dict] | None = None,
) -> tinker.ModelInput:
    """Chat-template messages (image parts as placeholders, `pngs` in prompt order) as Tinker
    chunks. Asserts the length equals the Inkling processor's count of the same prompt."""
    text = render_chat(template_messages, effort, tools)
    pieces = text.split(IMAGE_TOKEN)
    assert len(pieces) == len(pngs) + 1, f'{len(pieces) - 1} image slots for {len(pngs)} images'
    tokenizer = load_processor().tokenizer
    chunks: list[tinker.types.EncodedTextChunk | tinker.types.ImageChunk] = []
    for i, piece in enumerate(pieces):
        ids = tokenizer.encode(piece, add_special_tokens=False)
        if ids:
            chunks.append(tinker.types.EncodedTextChunk(tokens=ids))
        if i < len(pngs):
            width, height = Image.open(io.BytesIO(pngs[i])).size
            patches = _patches(width, height)
            chunks.append(
                tinker.types.ImageChunk(data=pngs[i], format='png', expected_tokens=patches)
            )
    model_input = tinker.ModelInput(chunks=chunks)
    expected = count_prompt_tokens(template_messages, pngs, effort, tools)
    assert model_input.length == expected, (
        f'Tinker prompt has {model_input.length} tokens, the processor counts {expected}'
    )
    return model_input


def _patches(width_px: int, height_px: int) -> int:
    # image_cost counts the image's 3 segment tokens too; those are text in the template.
    return image_cost(width_px, height_px).tokens - 3


def to_template(messages: Sequence[Message]) -> tuple[list[TemplateMessage], list[bytes]]:
    """Messages in the chat-template format, plus the image bytes in prompt order."""
    template: list[TemplateMessage] = []
    pngs: list[bytes] = []
    for message in messages:
        if message.role != 'user':
            texts = [p.text for p in message.parts if isinstance(p, TextPart)]
            if len(texts) != len(message.parts):
                raise ValueError(f'{message.role} messages take text only')
            template.append({'role': message.role, 'content': ''.join(texts)})
            continue
        content: list[dict[str, str]] = []
        for part in message.parts:
            if isinstance(part, ImagePart):
                content.append({'type': 'image'})
                pngs.append(part.png)
            else:
                content.append({'type': 'text', 'text': part.text})
        template.append({'role': 'user', 'content': content})
    return template, pngs


def parse_reply(raw: str) -> tuple[str | None, str | None]:
    """(thinking, answer) from a decoded completion; None for a part that never started."""
    return _segment(raw, THINKING), _segment(raw, ANSWER)


def _segment(raw: str, marker: str) -> str | None:
    if marker not in raw:
        return None
    return raw.rsplit(marker, 1)[1].split(END, 1)[0]


def _use_ca_bundle_if_set() -> None:
    # Dev-sandbox workaround: the SDK's pyqwest transport checks TLS against the macOS keychain,
    # which the Claude Code sandbox blocks (OSStatus -26276). When SSL_CERT_FILE names a CA
    # bundle (the sandbox also needs it for the SDK's httpx client), the pyqwest transport is
    # given the same bundle. The SDK takes no transport argument, so this swaps its private
    # factory. Unset (the normal case), nothing changes. Written against tinker 0.42.0.
    path = os.environ.get('SSL_CERT_FILE')
    if not path:
        return
    bundle = open(path, 'rb').read()

    def transport() -> AsyncPyqwestTransport:
        return AsyncPyqwestTransport(
            transport=pyqwest.HTTPTransport(tls_ca_cert=bundle, use_system_dns=True)
        )

    setattr(tinker_base_client, '_default_pyqwest_transport', transport)
