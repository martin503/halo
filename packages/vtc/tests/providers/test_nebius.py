import httpx

from vtc.providers.nebius import NebiusClient, to_openai


def test_to_openai_names_tools_keeps_thinking_and_orders_images() -> None:
    messages = [
        {'role': 'system', 'content': 'S'},
        {
            'role': 'user',
            'content': [{'type': 'image'}, {'type': 'text', 'text': 'q'}, {'type': 'image'}],
        },
        {
            'role': 'assistant',
            'content': '',
            'reasoning_content': 'think',
            'tool_calls': [
                {
                    'id': 'c1',
                    'type': 'function',
                    'function': {'name': 'bash', 'arguments': {'command': 'ls'}},
                }
            ],
        },
        {'role': 'tool', 'tool_call_id': 'c1', 'content': 'a.py'},
    ]
    out = to_openai(messages, [b'\x89PNG-one', b'\x89PNG-two'])
    parts = out[1]['content']
    result = {
        'part_types': [p['type'] for p in parts],
        'image_order': [p['image_url']['url'][-12:] for p in parts if p['type'] == 'image_url'],
        'thinking': out[2]['reasoning_content'],
        'arguments': out[2]['tool_calls'][0]['function']['arguments'],
        'tool_name': out[3]['name'],
    }
    assert result == {
        'part_types': ['image_url', 'text', 'image_url'],
        'image_order': ['iVBORy1vbmU=', 'iVBORy10d28='],
        'thinking': 'think',
        'arguments': '{"command": "ls"}',
        'tool_name': 'bash',
    }


def test_chat_retries_an_overloaded_server() -> None:
    statuses = iter([529, 200])

    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(next(statuses), json={'id': 'ok'})

    client = NebiusClient(api_key='k', transport=httpx.MockTransport(reply), backoff=(0,))
    assert client.chat({}) == {'id': 'ok'}
