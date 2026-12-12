import httpx
import pytest

from vtc.agent.block_model import VllmTextModel, vllm_usage
from vtc.providers.nebius import NebiusClient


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
