import io
import os
import time
from pathlib import Path
from typing import Any

from loguru import logger
from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from vtc.agent.model import (
    SEEDS_PER_RUN_SEED,
    InklingTinkerModel,
    MiniMessage,
    Prepared,
    _as_litellm,
    _overflow,
    _processor_lock,
    _text_tokens,
    is_context_cut,
    to_template,
)
from vtc.context import whole_turn
from vtc.providers.nebius import NebiusClient, RequestRefused, image_id, to_openai
from vtc.render.config import load_render_config
from vtc.render.layouts.stitch import grid
from vtc.render.tokens import count_prompt_tokens, image_cost

RENDER_CONFIGS = Path(__file__).parents[3] / 'configs' / 'render'
VLLM_API_KEY_ENV = 'VLLM_API_KEY'


class BlockConfig(BaseModel):
    """The block schedule's settings, from the run config's model options."""

    model_config = ConfigDict(extra='ignore')

    window: int = Field(ge=2)
    pack_as: whole_turn.PackAs
    render_config: str  # a stitch config id under configs/render
    max_image_to_text: float = Field(default=1.0, gt=0)


class BlockModel(InklingTinkerModel):
    """Inkling on Tinker with old turns packed W - 1 at a time, as stitch pages (`images`) or as
    the exact text those pages draw (`text`)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.block = BlockConfig(**kwargs)
        config = load_render_config(RENDER_CONFIGS / f'{self.block.render_config}.yaml')
        self.grid = grid(config)
        self._cache: dict[str, Any] = {}

    def prepare(self, text_messages: list[MiniMessage]) -> Prepared:
        b = self.block
        return whole_turn.prepare(
            text_messages, b.window, b.pack_as, self.grid, b.max_image_to_text, self._cache
        )


class NebiusBlockModel(BlockModel):
    """`BlockModel` sampling Inkling-2-Small on Nebius Token Factory.

    `prompt_tokens` is our processor's count (the prompt as our template renders it); Nebius's own
    count is recorded beside it and should be lower by exactly the tool calls kept as text.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._client = self._build_client(kwargs)

    def _build_client(self, options: dict[str, Any]) -> NebiusClient:
        return NebiusClient()

    def _usage(
        self, response: dict[str, Any], prompt_tokens: int, tmsgs: list[MiniMessage]
    ) -> dict:
        return nebius_usage(response, prompt_tokens, tmsgs)

    def query(self, messages: list[MiniMessage], **kwargs: Any) -> MiniMessage:
        config = self.config
        text_messages = [to_template(m, config.keep_past_thinking) for m in messages]
        with _processor_lock:
            tmsgs, pngs, render_info = self.prepare(text_messages)
            prompt_tokens = count_prompt_tokens(tmsgs, pngs, config.effort, [BASH_TOOL])
            text_prompt_tokens = _text_tokens(text_messages, config.effort)
        if prompt_tokens >= self.context:
            raise _overflow(prompt_tokens, 'prompt alone fills the context')
        seed = config.seed * SEEDS_PER_RUN_SEED + self._calls
        self._calls += 1
        started = time.monotonic()
        response = self.send({
            'model': config.model_name,
            'tools': [BASH_TOOL],
            'max_tokens': config.max_tokens,
            'temperature': config.temperature,
            'seed': seed,
            'chat_template_kwargs': {'reasoning_effort': config.effort},
        }, tmsgs, pngs)  # fmt: skip
        usage = self._usage(response, prompt_tokens, tmsgs)
        usage |= {
            'text_prompt_tokens': text_prompt_tokens,
            'image_tokens': sum(_patches(png) for png in pngs),
            **render_info,
            'seed': seed,
            'sample_seconds': round(time.monotonic() - started, 2),
            'cost': 0.0,
            'timestamp': time.time(),
        }
        if is_context_cut(
            usage['finish_reason'], prompt_tokens, usage['completion_tokens'], self.context
        ):
            raise _overflow(prompt_tokens, 'reply cut at the end of the context', usage)
        return self._reply(response['choices'][0]['message'], usage)

    def send(
        self, body: dict[str, Any], tmsgs: list[MiniMessage], pngs: list[bytes]
    ) -> dict[str, Any]:
        """The response to `body` with the prompt `tmsgs` (and its pages `pngs`) as messages."""
        return self._client.chat(body | {'messages': to_openai(tmsgs, pngs)})

    def _reply(self, message: dict[str, Any], usage: dict[str, Any]) -> MiniMessage:
        tool_calls = [
            {
                'id': f'call_{self._calls}_{i}',
                'type': 'function',
                'function': {
                    'name': tc['function']['name'],
                    'arguments': tc['function']['arguments'],
                },
            }
            for i, tc in enumerate(message.get('tool_calls') or [])
        ]
        extra = {'raw': None, 'nebius_content': message.get('content'), **usage}
        try:
            actions = parse_toolcall_actions(
                [_as_litellm(tc) for tc in tool_calls],
                format_error_template=self.config.format_error_template,
                template_kwargs={'finish_reason': usage['finish_reason']},
            )
        except FormatError as error:
            error.messages[0]['extra'].update(extra)
            raise
        return {
            'role': 'assistant',
            'content': message.get('content') or '',
            # vLLM names the parsed thinking `reasoning`; Nebius `reasoning_content`.
            'reasoning_content': message.get('reasoning_content') or message.get('reasoning'),
            'tool_calls': tool_calls,
            'extra': {'actions': actions, **extra},
        }


class VllmOptions(BaseModel):
    """Where a `VllmBlockModel` samples, from the run config's model options."""

    model_config = ConfigDict(extra='ignore')

    url: str  # the server's chat completions URL


class VllmBlockModel(NebiusBlockModel):
    """`BlockModel` sampling a self-hosted vLLM server (OpenAI-style chat at `url`), e.g. a
    Halo-trained adapter served under its own name. vLLM renders the chat with the model's own
    template, so its prompt count should equal ours; both are recorded."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._on_server: set[str] = set()

    def _build_client(self, options: dict[str, Any]) -> NebiusClient:
        # A Modal web endpoint answers a request still running after 150 s with a 303 to a URL
        # that returns its result; the client follows it (as a GET, as 303 asks).
        return NebiusClient(
            api_key=os.environ[VLLM_API_KEY_ENV],
            url=VllmOptions(**options).url,
            label='vLLM',
            follow_redirects=True,
        )

    def _usage(
        self, response: dict[str, Any], prompt_tokens: int, tmsgs: list[MiniMessage]
    ) -> dict:
        return vllm_usage(response, prompt_tokens)

    def send(
        self, body: dict[str, Any], tmsgs: list[MiniMessage], pngs: list[bytes]
    ) -> dict[str, Any]:
        """Pages the server already took from this agent go as their id alone: a call re-sends
        every past page, and 30 agents uploading them all (median 5.9 MB a call) saturated the
        client's uplink (261211_final_b300). If the server refuses a request that skipped
        pages (its cache evicted one), the same request goes once more with every page."""
        ids = {image_id(png) for png in pngs}
        try:
            response = self._client.chat(
                body | {'messages': to_openai(tmsgs, pngs, self._on_server)}
            )
        except RequestRefused as refused:
            if not ids & self._on_server:
                raise
            logger.warning(f'{refused}; sending the request again with every page')
            response = self._client.chat(body | {'messages': to_openai(tmsgs, pngs, set())})
        self._on_server |= ids
        return response


class VllmTextModel(VllmBlockModel):
    """Text mode (L0) on a self-hosted vLLM server: the history sent as it is (no pages, no
    note in the system prompt), with `VllmBlockModel`'s client and token accounting. The final
    eval's baseline: the base model as it runs without our rendering."""

    def __init__(self, **kwargs: Any) -> None:
        # Skips BlockModel's block schedule (window, render config), which text mode has none of.
        InklingTinkerModel.__init__(self, **kwargs)
        self._client = self._build_client(kwargs)
        self._on_server: set[str] = set()

    def prepare(self, text_messages: list[MiniMessage]) -> Prepared:
        return InklingTinkerModel.prepare(self, text_messages)


def vllm_usage(response: dict[str, Any], prompt_tokens: int) -> dict:
    """Token usage of one vLLM call, with the server's prompt count beside ours."""
    reported = response.get('usage') or {}
    server_prompt = int(reported.get('prompt_tokens') or 0)
    if server_prompt != prompt_tokens:
        logger.warning(f'vLLM counts {server_prompt} prompt tokens, ours {prompt_tokens}')
    details = reported.get('prompt_tokens_details') or {}
    return {
        'prompt_tokens': prompt_tokens,
        'server_prompt_tokens': server_prompt,
        'cache_hit_tokens': int(details.get('cached_tokens') or 0),
        'completion_tokens': int(reported.get('completion_tokens') or 0),
        'finish_reason': response['choices'][0].get('finish_reason') or 'stop',
        'response_id': response.get('id'),
    }


def nebius_usage(response: dict[str, Any], prompt_tokens: int, tmsgs: list[MiniMessage]) -> dict:
    """Token usage of one Nebius call, with its count's gap to ours."""
    reported = response.get('usage') or {}
    nebius_prompt = int(reported.get('prompt_tokens') or 0)
    text_calls = sum(len(m.get('tool_calls') or []) for m in tmsgs)
    gap = nebius_prompt - prompt_tokens
    if gap != -text_calls:
        logger.warning(
            f'Nebius counts {nebius_prompt}, ours {prompt_tokens}, {text_calls} text calls'
        )
    details = reported.get('prompt_tokens_details') or {}
    return {
        'prompt_tokens': prompt_tokens,
        'nebius_prompt_tokens': nebius_prompt,
        'nebius_prompt_gap': gap,
        'text_tool_calls': text_calls,
        'cache_hit_tokens': int(details.get('cached_tokens') or 0),
        'completion_tokens': int(reported.get('completion_tokens') or 0),
        'finish_reason': response['choices'][0].get('finish_reason') or 'stop',
        'nebius_id': response.get('id'),
    }


def _patches(png: bytes) -> int:
    # image_cost counts the image's 3 segment tokens too; those are text in the template.
    width, height = Image.open(io.BytesIO(png)).size
    return image_cost(width, height).tokens - 3
