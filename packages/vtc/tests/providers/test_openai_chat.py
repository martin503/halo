import httpx
import pytest

from vtc.providers.openai_chat import OpenAIChatClient


@pytest.mark.anyio
async def test_chat_retries_an_overloaded_server() -> None:
    statuses = iter([529, 200])

    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), json={'id': 'ok'})

    client = OpenAIChatClient('https://x/v1', 'k', httpx.MockTransport(reply), backoff=(0,))
    assert await client.chat({}) == {'id': 'ok'}
