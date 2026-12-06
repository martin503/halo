import functools
import types
from collections.abc import Mapping

import aiohttp
import swerex.runtime.remote as swerex_remote

PROXY_VARS = ('HTTPS_PROXY', 'https_proxy', 'ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy')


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
