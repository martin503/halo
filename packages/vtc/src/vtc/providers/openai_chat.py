import os
from collections.abc import Sequence

import anyio
import httpx
from loguru import logger

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
BACKOFF_SECONDS = (5, 15, 30, 60, 120, 240, 480)

type Body = dict[str, object]


class OpenAIChatClient:
    """Async chat completions on any OpenAI-compatible endpoint (Baseten's Model APIs), with
    bounded retries. The caller bounds concurrency."""

    def __init__(
        self,
        url: str,
        api_key: str,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff: Sequence[float] = BACKOFF_SECONDS,
    ) -> None:
        self._url = url
        self._http = httpx.AsyncClient(timeout=600, transport=transport)
        self._headers = {'Authorization': 'Bearer ' + api_key}
        self._backoff = backoff

    @classmethod
    def from_env(cls, url: str, api_key_env: str) -> 'OpenAIChatClient':
        return cls(url, os.environ[api_key_env])

    async def chat(self, body: Body) -> dict[str, object]:
        """The response JSON; retries 408/409/425/429/5xx/529 and transport errors, then raises."""
        problem = ''
        for attempt, wait in enumerate([*self._backoff, None]):
            try:
                response = await self._http.post(self._url, json=body, headers=self._headers)
            except httpx.TransportError as exc:
                problem = f'{type(exc).__name__}: {exc}'
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in RETRY_STATUS:
                    raise RuntimeError(f'HTTP {response.status_code}: {response.text[:2000]}')
                problem = f'HTTP {response.status_code}: {response.text[:300]}'
            if wait is None:
                break
            logger.warning(f'chat attempt {attempt + 1} failed ({problem}); retry in {wait} s')
            await anyio.sleep(wait)
        raise RuntimeError(f'chat failed after {len(self._backoff) + 1} attempts: {problem}')

    async def aclose(self) -> None:
        await self._http.aclose()
