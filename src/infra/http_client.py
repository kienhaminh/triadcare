"""Event-loop-scoped shared httpx.AsyncClient cache for connection reuse."""

from __future__ import annotations

import asyncio
import weakref

import httpx

_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, httpx.AsyncClient]] = (
    weakref.WeakKeyDictionary()
)


def get_async_client(
    key: str,
    *,
    timeout: httpx.Timeout | float = 60.0,
    follow_redirects: bool = False,
) -> httpx.AsyncClient:
    """Return a cached httpx.AsyncClient bound to the running event loop."""
    loop = asyncio.get_running_loop()
    bucket = _CLIENTS.setdefault(loop, {})
    client = bucket.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=follow_redirects,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
        )
        bucket[key] = client
    return client


async def close_loop_clients() -> None:
    """Close all cached clients for the current event loop."""
    loop = asyncio.get_running_loop()
    bucket = _CLIENTS.pop(loop, {})
    for client in bucket.values():
        if not client.is_closed:
            await client.aclose()
