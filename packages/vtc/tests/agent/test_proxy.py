from collections.abc import Iterator

import aiohttp
import daytona_api_client.rest as daytona_rest
import pytest
import swerex.runtime.remote as swerex_remote
from daytona_api_client.configuration import Configuration
from urllib3 import ProxyManager

from vtc.agent.proxy import (
    DAYTONA_REST_MODULES,
    route_daytona_through_proxy,
    route_swerex_through_proxy,
)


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


@pytest.fixture
def restore_daytona_rest() -> Iterator[None]:
    originals = [module.RESTClientObject for module in DAYTONA_REST_MODULES]
    yield
    for module, original in zip(DAYTONA_REST_MODULES, originals, strict=True):
        setattr(module, 'RESTClientObject', original)


@pytest.mark.usefixtures('restore_daytona_rest')
def test_daytona_clients_get_the_proxy_only_when_set() -> None:
    unset = route_daytona_through_proxy({'PATH': '/bin'})
    plain = daytona_rest.RESTClientObject(Configuration(host='https://example.invalid'))
    routed = route_daytona_through_proxy({'HTTPS_PROXY': 'http://localhost:3128'})
    again = route_daytona_through_proxy({'HTTPS_PROXY': 'http://localhost:3128'})
    explicit = Configuration(host='https://example.invalid')
    explicit.proxy = 'http://other:8080'
    proxied = daytona_rest.RESTClientObject(Configuration(host='https://example.invalid'))
    kept = daytona_rest.RESTClientObject(explicit)
    assert {
        'routed': (unset, routed, again),
        'plain pool': type(plain.pool_manager).__name__,
        'proxied pool': (type(proxied.pool_manager).__name__, str(proxied.pool_manager.proxy)),
        'explicit kept': str(kept.pool_manager.proxy),
        'wrapped once': daytona_rest.RESTClientObject.__mro__[2].__name__,
    } == {
        'routed': (False, True, True),
        'plain pool': 'PoolManager',
        'proxied pool': ('ProxyManager', 'http://localhost:3128'),
        'explicit kept': 'http://other:8080',
        'wrapped once': 'object',
    }


@pytest.mark.usefixtures('restore_daytona_rest')
def test_daytona_proxy_credentials_become_a_proxy_authorization_header() -> None:
    route_daytona_through_proxy({'HTTPS_PROXY': 'http://user:p%40ss@localhost:3128'})
    client = daytona_rest.RESTClientObject(Configuration(host='https://example.invalid'))
    manager = client.pool_manager
    assert isinstance(manager, ProxyManager), f'no proxy pool: {type(manager).__name__}'
    # base64("user:p@ss") = "dXNlcjpwQHNz"
    assert (str(manager.proxy), manager.proxy_headers) == (
        'http://localhost:3128',
        {'proxy-authorization': 'Basic dXNlcjpwQHNz'},
    )
