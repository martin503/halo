import functools
import types
import urllib.parse
from collections.abc import Mapping

import aiohttp
import daytona_api_client.rest as daytona_rest
import daytona_toolbox_api_client.rest as daytona_toolbox_rest
import swerex.runtime.remote as swerex_remote
import urllib3

PROXY_VARS = ('HTTPS_PROXY', 'https_proxy', 'ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy')
DAYTONA_REST_MODULES = (daytona_rest, daytona_toolbox_rest)


def route_swerex_through_proxy(environ: Mapping[str, str]) -> bool:
    """Make SWE-ReX's runtime client honor proxy variables; True if a proxy is configured.

    SWE-ReX 1.4.0 talks to the runtime inside each Modal sandbox (a tunnel on *.modal.host) with
    aiohttp sessions created without `trust_env`, so they ignore HTTPS_PROXY and connect directly.
    Where egress only goes through a proxy (the Claude Code sandbox), every runtime request then
    fails at DNS and the instance times out. This gives `swerex.runtime.remote` alone a copy of
    the aiohttp namespace whose ClientSession defaults to `trust_env=True`; exception and helper
    classes stay the real ones. Without a proxy variable nothing changes.
    """
    if not any(environ.get(name) for name in PROXY_VARS):
        return False
    shim = types.ModuleType('aiohttp_trust_env')
    shim.__dict__.update({k: v for k, v in vars(aiohttp).items() if not k.startswith('__')})
    setattr(shim, 'ClientSession', functools.partial(aiohttp.ClientSession, trust_env=True))
    setattr(swerex_remote, 'aiohttp', shim)
    return True


def route_daytona_through_proxy(environ: Mapping[str, str]) -> bool:
    """Make Daytona's v0 API clients use HTTPS_PROXY; True if it is set.

    The v0 SDK's generated clients (`daytona_api_client` for the control API,
    `daytona_toolbox_api_client` for command execution) use urllib3, which ignores proxy
    variables: `configuration.proxy` is the only way in, and the SDK never sets it. Where egress
    only goes through a proxy (the Claude Code sandbox), every request then fails at DNS. This
    points each module's `RESTClientObject` at a subclass that fills `configuration.proxy` from
    HTTPS_PROXY when unset. Without HTTPS_PROXY nothing changes.
    """
    proxy = environ.get('HTTPS_PROXY') or environ.get('https_proxy')
    if not proxy:
        return False
    for module, proxied in _PROXIED_DAYTONA_CLIENTS:
        proxied.proxy_url = proxy
        setattr(module, 'RESTClientObject', proxied)
    return True


def _fill_proxy(configuration: object, proxy: str) -> None:
    """Set the proxy unless one is set; credentials in its URL become a Proxy-Authorization
    header, which urllib3 (unlike requests and httpx) does not derive from the URL."""
    if getattr(configuration, 'proxy', None):
        return
    parts = urllib.parse.urlsplit(proxy)
    if parts.username is not None:
        credentials = (
            f'{urllib.parse.unquote(parts.username)}:{urllib.parse.unquote(parts.password or "")}'
        )
        setattr(configuration, 'proxy_headers', urllib3.make_headers(proxy_basic_auth=credentials))
        host = parts.hostname or ''
        proxy = parts._replace(netloc=f'{host}:{parts.port}' if parts.port else host).geturl()
    setattr(configuration, 'proxy', proxy)


class _ProxiedApiRESTClient(daytona_rest.RESTClientObject):
    proxy_url = ''

    def __init__(self, configuration: object) -> None:
        _fill_proxy(configuration, self.proxy_url)
        super().__init__(configuration)


class _ProxiedToolboxRESTClient(daytona_toolbox_rest.RESTClientObject):
    proxy_url = ''

    def __init__(self, configuration: object) -> None:
        _fill_proxy(configuration, self.proxy_url)
        super().__init__(configuration)


_PROXIED_DAYTONA_CLIENTS = (
    (daytona_rest, _ProxiedApiRESTClient),
    (daytona_toolbox_rest, _ProxiedToolboxRESTClient),
)
