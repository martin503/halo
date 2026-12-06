from collections.abc import Iterator

import aiohttp
import pytest
import swerex.runtime.remote as swerex_remote

from vtc.agent.proxy import route_swerex_through_proxy


@pytest.fixture
def restore_swerex_aiohttp() -> Iterator[None]:
    original = swerex_remote.aiohttp
    yield
    setattr(swerex_remote, 'aiohttp', original)


@pytest.mark.usefixtures('restore_swerex_aiohttp')
def test_without_proxy_swerex_keeps_real_aiohttp() -> None:
    routed = route_swerex_through_proxy({'PATH': '/bin'})
    assert {'routed': routed, 'module': swerex_remote.aiohttp is aiohttp} == {
        'routed': False,
        'module': True,
    }


@pytest.mark.usefixtures('restore_swerex_aiohttp')
def test_with_proxy_only_swerex_sessions_trust_env() -> None:
    routed = route_swerex_through_proxy({'HTTPS_PROXY': 'http://localhost:3128'})
    session = getattr(swerex_remote.aiohttp, 'ClientSession')
    assert {
        'routed': routed,
        'session defaults': (session.func, session.keywords),
        'errors still real': swerex_remote.aiohttp.ClientError is aiohttp.ClientError,
        'global aiohttp untouched': isinstance(aiohttp.ClientSession, type),
    } == {
        'routed': True,
        'session defaults': (aiohttp.ClientSession, {'trust_env': True}),
        'errors still real': True,
        'global aiohttp untouched': True,
    }
