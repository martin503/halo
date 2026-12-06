import io

import pytest
from PIL import Image

from vtc.providers.base import ImagePart, Message, Sampling, TextPart
from vtc.providers.tinker import TinkerProvider, build_model_input, parse_reply, to_template


def _png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new('L', (width, height), 255).save(buffer, format='PNG')
    return buffer.getvalue()


def test_parse_reply_splits_thinking_and_answer() -> None:
    raw = (
        '<|message_model|><|content_thinking|>look at line 3<|end_message|>'
        '<|message_model|><|content_text|>```text\nfoo\n```<|end_message|>'
        '<|content_model_end_sampling|>'
    )
    assert parse_reply(raw) == ('look at line 3', '```text\nfoo\n```')


def test_parse_reply_truncated_in_thinking_has_no_answer() -> None:
    raw = '<|message_model|><|content_thinking|>still reading the pa'
    assert parse_reply(raw) == ('still reading the pa', None)


def test_to_template_keeps_image_order_and_places() -> None:
    first, second = _png(40, 40), _png(80, 40)
    messages = [
        Message('system', (TextPart('spec'),)),
        Message('user', (ImagePart(first), TextPart('between'), ImagePart(second))),
        Message('assistant', (TextPart('ok'),)),
    ]
    assert to_template(messages) == (
        [
            {'role': 'system', 'content': 'spec'},
            {
                'role': 'user',
                'content': [
                    {'type': 'image'},
                    {'type': 'text', 'text': 'between'},
                    {'type': 'image'},
                ],
            },
            {'role': 'assistant', 'content': 'ok'},
        ],
        [first, second],
    )


def test_to_template_rejects_images_outside_user_messages() -> None:
    with pytest.raises(ValueError, match='take text only'):
        to_template([Message('assistant', (ImagePart(_png(40, 40)),))])


@pytest.mark.network
def test_model_input_interleaves_text_and_image_chunks() -> None:
    # 40x40 is 1 patch, 80x40 is 2; build_model_input also asserts the processor's total.
    messages = [Message('user', (ImagePart(_png(40, 40)), TextPart('x'), ImagePart(_png(80, 40))))]
    model_input = build_model_input(messages, 'low')
    kinds = [
        (type(c).__name__, c.expected_tokens if hasattr(c, 'expected_tokens') else None)
        for c in model_input.chunks
    ]
    assert kinds == [
        ('EncodedTextChunk', None),
        ('ImageChunk', 1),
        ('EncodedTextChunk', None),
        ('ImageChunk', 2),
        ('EncodedTextChunk', None),
    ]


@pytest.mark.network
@pytest.mark.anyio
async def test_tinker_smoke_answers_a_text_question() -> None:
    # Free variant: no cost. Needs TINKER_API_KEY.
    provider = await TinkerProvider.connect()
    sampling = Sampling(max_tokens=1024, seed=1, effort='low')
    question = 'What is 2 + 3? Reply with only the number.'
    completion = await provider.chat([Message('user', (TextPart(question),))], sampling)
    assert {
        'answer': (completion.text or '').strip(),
        'finish': completion.finish_reason,
        'provider': completion.provider,
    } == {'answer': '5', 'finish': 'stop', 'provider': 'tinker:' + provider.model}
