from vtc.agent.judge import ChatClient


class FakeChatClient(ChatClient):
    """Answers every chat with one scripted response; keeps the request bodies."""

    def __init__(self, response: dict[str, object]) -> None:
        self.response = response
        self.bodies: list[dict[str, object]] = []

    async def chat(self, body: dict[str, object]) -> dict[str, object]:
        self.bodies.append(body)
        return self.response
