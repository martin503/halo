import base64
import hashlib
import json
import os
import time
from collections.abc import Sequence, Set
from typing import Any

import httpx
from loguru import logger

# Inkling-2-Small on Nebius Token Factory (OpenAI-style chat, PLAN.md decision log 2026-12-09):
# same tokens as our template except that each past tool call loses its tool-name header token;
# images unresized; past thinking kept when sent as `reasoning_content`.
URL = 'https://api.tokenfactory.nebius.com/v1/chat/completions'
API_KEY_ENV = 'NEBIUS_TF_API_KEY'
# 529 ("System is overloaded") came in bursts of several minutes on 2026-12-10, so the backoff
# spans about 16 minutes.
RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
BACKOFF_SECONDS = (5, 15, 30, 60, 120, 240, 480)

type Message = dict[str, Any]


def to_openai(
    messages: Sequence[Message], pngs: Sequence[bytes], on_server: Set[str] | None = None
) -> list[Message]:
    """Chat-template messages (image parts as placeholders, `pngs` in order) as OpenAI chat
    messages: images as base64 PNG parts, thinking as `reasoning_content` (dropped if sent as
    `reasoning`), tool messages with `name` (Nebius doesn't resolve it from `tool_call_id`),
    tool-call arguments as JSON text.

    With `on_server` (vLLM), every image also carries its `image_id` as `uuid`, and an image
    whose id is in `on_server` is sent as the id alone: vLLM takes it from its multimodal cache
    (the request fails if the cache no longer holds it)."""
    queue = list(pngs)
    names = {
        tc['id']: tc['function']['name'] for m in messages for tc in m.get('tool_calls') or []
    }
    out = []
    for m in messages:
        o: Message = {
            'role': m['role'],
            'content': _content(m.get('content', ''), queue, on_server),
        }
        if m['role'] == 'tool':
            o['tool_call_id'] = m['tool_call_id']
            o['name'] = names[m['tool_call_id']]
        if m.get('reasoning_content'):
            o['reasoning_content'] = m['reasoning_content']
        if m.get('tool_calls'):
            o['tool_calls'] = [
                {
                    'id': tc['id'],
                    'type': 'function',
                    'function': {
                        'name': tc['function']['name'],
                        'arguments': json.dumps(tc['function']['arguments']),
                    },
                }
                for tc in m['tool_calls']
            ]
        out.append(o)
    assert not queue, f'{len(queue)} images left over'
    return out


def image_id(png: bytes) -> str:
    """An image's identity in vLLM's multimodal cache: the hash of its bytes, so equal pages share
    an entry and different pages never do (vLLM trusts the id without checking it)."""
    return hashlib.sha256(png).hexdigest()


def _content(content: object, queue: list[bytes], on_server: Set[str] | None) -> object:
    if not isinstance(content, list):
        return content
    parts = []
    for part in content:
        if part['type'] == 'image':
            parts.append(_image_part(queue.pop(0), on_server))
        else:
            parts.append({'type': 'text', 'text': part['text']})
    return parts


def _image_part(png: bytes, on_server: Set[str] | None) -> Message:
    url = {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}
    if on_server is None:
        return {'type': 'image_url', 'image_url': url}
    uuid = image_id(png)
    return {'type': 'image_url', 'image_url': None if uuid in on_server else url, 'uuid': uuid}


class RequestRefused(RuntimeError):
    """The server answered with a status that retrying won't change (e.g. 400)."""


class NebiusClient:
    """Synchronous chat completions with bounded retries, on Nebius by default or on another
    OpenAI-style server at `url` (a self-hosted vLLM).

    Sync on purpose: mini-swe-agent calls the model from its worker threads (PLAN.md risks, the
    same exception as the Tinker bridge).
    """

    def __init__(
        self,
        api_key: str | None = None,
        transport: httpx.BaseTransport | None = None,
        backoff: Sequence[float] = BACKOFF_SECONDS,
        url: str = URL,
        label: str = 'Nebius',
        follow_redirects: bool = False,
    ) -> None:
        self._http = httpx.Client(
            timeout=1200, transport=transport, follow_redirects=follow_redirects
        )
        self._headers = {'Authorization': 'Bearer ' + (api_key or os.environ[API_KEY_ENV])}
        self._backoff = backoff
        self._url = url
        self._label = label

    def chat(self, body: Message) -> Message:
        """The response JSON; retries 408/409/425/429/5xx and transport errors, then raises."""
        problem = ''
        for attempt, wait in enumerate([*self._backoff, None]):
            try:
                response = self._http.post(self._url, json=body, headers=self._headers)
            except httpx.TransportError as exc:
                problem = f'{type(exc).__name__}: {exc}'
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in RETRY_STATUS:
                    raise RequestRefused(
                        f'{self._label} HTTP {response.status_code}: {response.text[:2000]}'
                    )
                problem = f'HTTP {response.status_code}: {response.text[:300]}'
            if wait is None:
                break
            logger.warning(
                f'{self._label} attempt {attempt + 1} failed ({problem}); retry in {wait} s'
            )
            time.sleep(wait)
        raise RuntimeError(
            f'{self._label} failed after {len(self._backoff) + 1} attempts: {problem}'
        )
