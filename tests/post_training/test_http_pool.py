"""The SDK's HTTP clients keep every connection they may open alive between requests.

With httpx's default pool (100 connections, 20 kept alive), httpcore prunes idle
connections on every request once more than 20 are open, and can close one it has just
handed to another request, which then fails with "[Errno 9] Bad file descriptor" or hangs
until its timeout. A pool that keeps as many idle connections as it may open never prunes.
"""

import asyncio

import httpx

from macrocosmos.post_training import _http


def _limits(client) -> tuple:
    pool = client._transport._pool  # httpx's own transport: an httpcore pool
    return pool._max_connections, pool._max_keepalive_connections


def test_every_client_keeps_all_its_connections_alive():
    gw = _http.Gateway(api_key="test-key", base_url="https://gateway.invalid")
    sampling = httpx.AsyncClient(**gw._async_args)  # what `arequest` makes on the loop
    try:
        for client in (
            gw._http,  # training, sessions, futures: many threads
            sampling,  # sampling, on the SDK's event loop
            gw._storage,  # signed downloads
        ):
            opened, kept = _limits(client)
            assert kept == opened
    finally:
        asyncio.run(sampling.aclose())
        gw.close()


def test_a_custom_transport_is_used_as_given():
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={}))
    gw = _http.Gateway(api_key="test-key", transport=transport)
    try:
        assert gw._http._transport is transport
        assert gw._storage._transport is transport
    finally:
        gw.close()
