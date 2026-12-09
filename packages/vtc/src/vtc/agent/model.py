import asyncio
import json
import threading
import time
from collections.abc import Awaitable
from types import SimpleNamespace
from typing import Any

import tinker
from minisweagent.exceptions import FormatError, InterruptAgentFlow
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)
from pydantic import BaseModel, ConfigDict, Field

from vtc.providers.tinker import (
    FREE_MODEL,
    PAID_MODEL,
    _use_ca_bundle_if_set,
    template_model_input,
)
from vtc.render.tokens import ReasoningEffort, load_processor, render_chat

# Prompt plus reply, per Tinker variant. The free server also refuses prompts over 65,530 tokens
# (its error message), which the request-error path below turns into an overflow.
CONTEXT_TOKENS = {FREE_MODEL: 65_536, PAID_MODEL: 262_144}
MODEL_HEADER = '<|message_model|>'
END = '<|end_message|>'
THINKING, TEXT, TOOL_JSON = (
    '<|content_thinking|>',
    '<|content_text|>',
    '<|content_invoke_tool_json|>',
)
SEEDS_PER_RUN_SEED = 1_000_000  # call k of an instance under run seed s samples with s * this + k

# mini-swe-agent's messages are plain dicts it builds and reads itself.
type MiniMessage = dict[str, Any]
# What `prepare` hands to the prompt builder: chat-template messages, the PNG of each image
# part in prompt order, and facts about the rendering to store with the call's usage.
type Prepared = tuple[list[MiniMessage], list[bytes], dict[str, int]]

# Prompt building runs the Inkling processor from mini-swe-agent's worker threads; HF fast
# tokenizers can raise "Already borrowed" when several threads encode with them at once.
_processor_lock = threading.Lock()


class InklingModelConfig(BaseModel):
    """Model settings; mini-swe-agent passes its `model:` config section as keyword arguments."""

    model_config = ConfigDict(extra='ignore')  # swebench_modal.yaml carries provider-specific keys

    model_name: str = FREE_MODEL
    effort: ReasoningEffort = 'high'
    max_tokens: int = 16_384
    temperature: float = 1.0
    keep_past_thinking: bool = True
    seed: int = 0
    observation_template: str = ''
    format_error_template: str = '{{ error }}'
    # Prompt plus reply, below the model's own limit (CONTEXT_TOKENS): e.g. 95k for SFT rows that
    # still train, or 200k for paid Mini's page-text reruns. Required for models not listed there.
    context_tokens: int | None = Field(default=None, gt=0)


class ContextOverflow(InterruptAgentFlow):
    """The context is full: the instance ends unresolved, with exit status `ContextOverflow`."""


class InklingTinkerModel:
    """mini-swe-agent `Model` for Inkling-2-Mini on Tinker, with Inkling's native tool calls.

    mini-swe-agent creates one per instance and calls `query` synchronously from a worker thread.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.config = InklingModelConfig(**kwargs)
        self.context = context_limit(self.config.model_name, self.config.context_tokens)
        self._calls = 0

    def query(self, messages: list[MiniMessage], **kwargs: Any) -> MiniMessage:
        config = self.config
        text_messages = [to_template(m, config.keep_past_thinking) for m in messages]
        with _processor_lock:  # prepare may count tokens with the processor too
            template_messages, pngs, render_info = self.prepare(text_messages)
            model_input = template_model_input(
                template_messages, pngs, config.effort, tools=[BASH_TOOL]
            )
            # The prompt in text mode: itself, unless prepare packed something (pages or text).
            text_prompt_tokens = (
                model_input.length
                if template_messages is text_messages
                else _text_tokens(text_messages, config.effort)
            )
        prompt_tokens = model_input.length
        context = self.context
        if prompt_tokens >= context:
            raise _overflow(prompt_tokens, 'prompt alone fills the context')
        seed = config.seed * SEEDS_PER_RUN_SEED + self._calls
        self._calls += 1
        started = time.monotonic()
        try:
            response = _sampler(config.model_name).sample(
                model_input, config.max_tokens, config.temperature, seed
            )
        except tinker.RequestFailedError as exc:
            if 'exceeds the maximum allowed length' not in str(exc):
                raise
            raise _overflow(prompt_tokens, f'Tinker refused the prompt: {exc}') from exc
        sequence = response.sequences[0]
        tokens = list(sequence.tokens)
        usage = {
            'prompt_tokens': prompt_tokens,
            'text_prompt_tokens': text_prompt_tokens,
            'image_tokens': prompt_tokens
            - sum(
                len(c.tokens)
                for c in model_input.chunks
                if isinstance(c, tinker.types.EncodedTextChunk)
            ),
            **render_info,
            'cache_hit_tokens': response.prompt_cache_hit_tokens,
            'completion_tokens': len(tokens),
            'finish_reason': sequence.stop_reason,
            'seed': seed,
            'sample_seconds': round(time.monotonic() - started, 2),
            'cost': 0.0,  # mini-swe-agent's own cost limit is off; costs come from token counts
            'timestamp': time.time(),
        }
        if is_context_cut(sequence.stop_reason, prompt_tokens, len(tokens), context):
            raise _overflow(prompt_tokens, 'reply cut at the end of the context', usage)
        raw = load_processor().tokenizer.decode(tokens, skip_special_tokens=False)
        thinking, text, calls = parse_reply(raw)
        tool_calls = [_tool_call(self._calls, i, call) for i, call in enumerate(calls)]
        extra = {'raw': raw, **usage}
        try:
            actions = parse_toolcall_actions(
                [_as_litellm(tc) for tc in tool_calls],
                format_error_template=config.format_error_template,
                template_kwargs={'finish_reason': sequence.stop_reason},
            )
        except FormatError as error:
            error.messages[0]['extra'].update(extra)
            raise
        return {
            'role': 'assistant',
            'content': text or '',
            'reasoning_content': thinking,
            'tool_calls': tool_calls,
            'extra': {'actions': actions, **extra},
        }

    def prepare(self, text_messages: list[MiniMessage]) -> Prepared:
        """The prompt's chat-template messages and images. Text mode (L0) sends the history as
        it is; a rendering level overrides this to put images in place of text."""
        return text_messages, [], {}

    def format_message(self, **kwargs: Any) -> MiniMessage:
        return dict(kwargs)

    def format_observation_messages(
        self, message: MiniMessage, outputs: list[dict], template_vars: dict | None = None
    ) -> list[MiniMessage]:
        return format_toolcall_observation_messages(
            actions=message.get('extra', {}).get('actions', []),
            outputs=outputs,
            observation_template=self.config.observation_template,
            template_vars=template_vars,
        )

    def get_template_vars(self, **kwargs: Any) -> dict[str, Any]:
        return self.config.model_dump()

    def serialize(self) -> dict:
        model_type = f'{type(self).__module__}.{type(self).__name__}'
        return {
            'info': {
                'config': {'model': self.config.model_dump(mode='json'), 'model_type': model_type}
            }
        }


def context_limit(model_name: str, cap: int | None) -> int:
    """Prompt plus reply allowed: the cap if set, else the model's own limit."""
    limit = CONTEXT_TOKENS.get(model_name)
    if cap is None:
        if limit is None:
            raise ValueError(f'unknown context size for {model_name}: set context_tokens')
        return limit
    if limit is not None and cap > limit:
        raise ValueError(f'context_tokens {cap} is above {model_name} limit {limit}')
    return cap


def is_context_cut(
    stop_reason: str, prompt_tokens: int, completion_tokens: int, context: int
) -> bool:
    """Whether a reply stopped because the context was full, not at its own token cap."""
    return stop_reason == 'length' and prompt_tokens + completion_tokens >= context


def to_template(message: MiniMessage, keep_thinking: bool) -> MiniMessage:
    """A mini-swe-agent message as Inkling's chat template takes it."""
    role = message['role']
    assert role in ('system', 'user', 'assistant', 'tool'), f'unexpected role {role!r} in history'
    out: MiniMessage = {'role': role, 'content': message.get('content') or ''}
    if role == 'tool':
        out['tool_call_id'] = message['tool_call_id']
    if role != 'assistant':
        return out
    if keep_thinking and message.get('reasoning_content'):
        out['reasoning_content'] = message['reasoning_content']
    if message.get('tool_calls'):
        # The template refuses arguments given as JSON text.
        out['tool_calls'] = [
            {
                'id': tc['id'],
                'type': 'function',
                'function': {
                    'name': tc['function']['name'],
                    'arguments': json.loads(tc['function']['arguments']),
                },
            }
            for tc in message['tool_calls']
        ]
    return out


def _text_tokens(text_messages: list[MiniMessage], effort: ReasoningEffort) -> int:
    """Prompt tokens of the same history in text mode, with the bash tool."""
    prompt = render_chat(text_messages, effort, [BASH_TOOL])
    return len(load_processor().tokenizer.encode(prompt, add_special_tokens=False))


def parse_reply(raw: str) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """(thinking, text, tool calls) from a decoded reply.

    A tool call is `{'name', 'args'}`, or `{'name', 'error'}` when its JSON doesn't parse.
    """
    thinking: list[str] = []
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for segment in raw.split(MODEL_HEADER)[1:]:
        marker = next((m for m in (THINKING, TEXT, TOOL_JSON) if m in segment), None)
        if marker is None:
            continue
        name, body = segment.split(marker, 1)
        body = body.split(END, 1)[0]
        if marker == THINKING:
            thinking.append(body)
        elif marker == TEXT:
            texts.append(body)
        else:
            calls.append(_parse_call(name, body))
    return ('\n'.join(thinking) or None), ('\n'.join(texts) or None), calls


def _parse_call(name: str, body: str) -> dict[str, Any]:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        return {'name': name, 'error': f'tool call JSON does not parse: {exc}'}
    if not isinstance(payload, dict):
        return {'name': name, 'error': 'tool call JSON is not an object'}
    return {'name': payload.get('name', name), 'args': payload.get('args')}


def _tool_call(call: int, index: int, parsed: dict[str, Any]) -> MiniMessage:
    # A call whose JSON didn't parse keeps the error as its arguments, so mini-swe-agent's parser
    # raises its usual format error for it.
    arguments = json.dumps(parsed['args']) if 'args' in parsed else parsed['error']
    return {
        'id': f'call_{call}_{index}',
        'type': 'function',
        'function': {'name': parsed['name'], 'arguments': arguments},
    }


def _as_litellm(tool_call: MiniMessage) -> SimpleNamespace:
    function = tool_call['function']
    return SimpleNamespace(
        id=tool_call['id'],
        function=SimpleNamespace(name=function['name'], arguments=function['arguments']),
    )


def _overflow(prompt_tokens: int, reason: str, usage: dict | None = None) -> ContextOverflow:
    extra: dict[str, object] = {
        'exit_status': 'ContextOverflow',
        'submission': '',
        'reason': reason,
    }
    extra |= usage or {'prompt_tokens': prompt_tokens}
    return ContextOverflow({'role': 'exit', 'content': 'ContextOverflow', 'extra': extra})


class _Sampler:
    """A Tinker sampling client on its own event loop, callable from any thread.

    mini-swe-agent's runner is threaded and calls the model synchronously; Tinker is async.
    A deliberate exception to the anyio-only rule, confined to this adapter (PLAN.md, risks).
    """

    def __init__(self, model: str) -> None:
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name='tinker').start()
        _use_ca_bundle_if_set()
        self._client = self._run(tinker.ServiceClient().create_sampling_client(base_model=model))

    def sample(
        self, model_input: tinker.ModelInput, max_tokens: int, temperature: float, seed: int
    ) -> tinker.SampleResponse:
        params = tinker.SamplingParams(max_tokens=max_tokens, seed=seed, temperature=temperature)
        return self._run(
            self._client.sample(prompt=model_input, num_samples=1, sampling_params=params)
        )

    def _run[T](self, awaitable: Awaitable[T]) -> T:
        # Tinker returns awaitables that aren't coroutines, which run_coroutine_threadsafe refuses.
        async def wait() -> T:
            return await awaitable

        return asyncio.run_coroutine_threadsafe(wait(), self._loop).result()


_samplers: dict[str, _Sampler] = {}
_samplers_lock = threading.Lock()


def _sampler(model: str) -> _Sampler:
    with _samplers_lock:
        if model not in _samplers:
            _samplers[model] = _Sampler(model)
        return _samplers[model]
