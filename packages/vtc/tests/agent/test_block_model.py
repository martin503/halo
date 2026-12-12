import base64
import json
from typing import Any

import httpx
import pytest

from vtc.agent.block_model import VllmBlockModel, VllmTextModel, vllm_usage
from vtc.providers.nebius import NebiusClient, to_openai

PAGE_A = b'page-a'
PAGE_B = b'page-b'
ID_A = '6ac37ee584f94363f73f1a87e07459ab681534c78243396a4d774cb62665eabb'
ID_B = 'd75c0014a02fe970f827d4ba118d2c3db0329e966ed7d3d7cc902d9e6a178be3'


def test_vllm_usage_records_the_server_prompt_count_beside_ours() -> None:
    response = {
        'id': 'r1',
        'choices': [{'finish_reason': 'tool_calls'}],
        'usage': {
            'prompt_tokens': 1203,
            'completion_tokens': 88,
            'prompt_tokens_details': {'cached_tokens': 1024},
        },
    }
    assert vllm_usage(response, 1200) == {
        'prompt_tokens': 1200,
        'server_prompt_tokens': 1203,
        'cache_hit_tokens': 1024,
        'completion_tokens': 88,
        'finish_reason': 'tool_calls',
        'response_id': 'r1',
    }


def test_chat_client_posts_to_the_given_url_with_its_key() -> None:
    seen = {}

    def reply(request: httpx.Request) -> httpx.Response:
        seen['url'] = str(request.url)
        seen['auth'] = request.headers['Authorization']
        return httpx.Response(200, json={'id': 'ok'})

    client = NebiusClient(
        api_key='k',
        transport=httpx.MockTransport(reply),
        url='https://vllm.example/v1/chat/completions',
    )
    client.chat({})
    assert seen == {'url': 'https://vllm.example/v1/chat/completions', 'auth': 'Bearer k'}


def test_chat_client_follows_a_long_request_redirect_to_its_result() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        if 'attempt' not in request.url.params:
            return httpx.Response(303, headers={'Location': str(request.url) + '?attempt=1'})
        return httpx.Response(200, json={'id': 'done', 'method': request.method})

    client = NebiusClient(
        api_key='k',
        transport=httpx.MockTransport(reply),
        url='https://vllm.example/v1/chat/completions',
        follow_redirects=True,
    )
    assert client.chat({}) == {'id': 'done', 'method': 'GET'}


def test_vllm_text_model_sends_the_history_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('VLLM_API_KEY', 'k')
    model = VllmTextModel(
        model_name='thinkingmachines/Inkling-2-Mini',
        context_tokens=95000,
        url='https://vllm.example/v1/chat/completions',
    )
    history = [
        {'role': 'system', 'content': 'S'},
        {'role': 'user', 'content': 'issue'},
        {'role': 'assistant', 'content': 'a'},
        {'role': 'user', 'content': 'output'},
    ]
    assert model.prepare(history) == (history, [], {})


def _image_parts(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for m in body['messages'] if isinstance(m['content'], list) for p in m['content']
            if p['type'] == 'image_url']  # fmt: skip


def _data_url(png: bytes) -> dict[str, str]:
    return {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}


def _prompt(pngs: list[bytes]) -> list[dict[str, Any]]:
    return [{'role': 'user', 'content': [{'type': 'image'} for _ in pngs]}]


class _ScriptedVllm(VllmBlockModel):
    """A `VllmBlockModel` whose server answers from `statuses` in order (then 200) and keeps
    every request body."""

    def __init__(self, statuses: list[int]) -> None:
        self.statuses = statuses
        self.bodies: list[dict[str, Any]] = []
        super().__init__(
            model_name='m', context_tokens=95000, url='https://vllm.example/v1/chat/completions',
            window=8, pack_as='images', render_config='stitch-dejavu-12px-ls125-w60-c40-v0',
        )  # fmt: skip

    def _build_client(self, options: dict[str, Any]) -> NebiusClient:
        def reply(request: httpx.Request) -> httpx.Response:
            self.bodies.append(json.loads(request.content))
            status = self.statuses.pop(0) if self.statuses else 200
            return httpx.Response(status, json={'id': 'r', 'error': 'not in the cache'})

        return NebiusClient(api_key='k', transport=httpx.MockTransport(reply), backoff=())


def test_image_ids_are_the_sha256_of_the_page_bytes() -> None:
    parts = _image_parts(
        {'messages': to_openai(_prompt([PAGE_A, PAGE_B]), [PAGE_A, PAGE_B], set())}
    )
    assert [p['uuid'] for p in parts] == [ID_A, ID_B]


def test_nebius_messages_carry_no_image_ids() -> None:
    parts = _image_parts({'messages': to_openai(_prompt([PAGE_A]), [PAGE_A])})
    assert parts == [{'type': 'image_url', 'image_url': _data_url(PAGE_A)}]


def test_pages_the_server_took_go_as_their_id_alone() -> None:
    model = _ScriptedVllm([])
    model.send({}, _prompt([PAGE_A]), [PAGE_A])
    model.send({}, _prompt([PAGE_A, PAGE_B]), [PAGE_A, PAGE_B])
    assert _image_parts(model.bodies[1]) == [
        {'type': 'image_url', 'image_url': None, 'uuid': ID_A},
        {'type': 'image_url', 'image_url': _data_url(PAGE_B), 'uuid': ID_B},
    ]


def test_a_refused_request_with_skipped_pages_goes_again_with_every_page() -> None:
    model = _ScriptedVllm([200, 400])
    model.send({}, _prompt([PAGE_A]), [PAGE_A])
    model.send({}, _prompt([PAGE_A, PAGE_B]), [PAGE_A, PAGE_B])
    assert [[p['image_url'] for p in _image_parts(b)] for b in model.bodies] == [
        [_data_url(PAGE_A)],
        [None, _data_url(PAGE_B)],
        [_data_url(PAGE_A), _data_url(PAGE_B)],
    ]


def test_a_refused_request_that_skipped_no_page_raises() -> None:
    model = _ScriptedVllm([400])
    with pytest.raises(RuntimeError, match='HTTP 400'):
        model.send({}, _prompt([PAGE_A]), [PAGE_A])
