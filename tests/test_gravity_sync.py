"""The sync Gravity client offers the same calls as the async one."""

import inspect

import pytest

from macrocosmos.generated.gravity.v1 import gravity_pb2
from macrocosmos.resources.gravity import AsyncGravity, SyncGravity


def public(cls):
    return {n for n, _ in inspect.getmembers(cls, inspect.isfunction) if n[0].isupper()}


def test_sync_gravity_has_every_async_call():
    assert public(AsyncGravity) - public(SyncGravity) == set()


def test_sync_get_crawler_sends_the_crawler_id(monkeypatch):
    sent = []

    async def fake_request(self, method, request):
        sent.append((method, request))
        return gravity_pb2.GetCrawlerResponse()

    monkeypatch.setattr(AsyncGravity, "_make_request", fake_request)
    gravity = SyncGravity(client=object())
    assert isinstance(gravity.GetCrawler("crawler-1"), gravity_pb2.GetCrawlerResponse)
    assert sent == [
        ("GetCrawler", gravity_pb2.GetCrawlerRequest(crawler_id="crawler-1"))
    ]


def test_sync_get_crawler_needs_an_id():
    with pytest.raises(AttributeError, match="crawler_id"):
        SyncGravity(client=object()).GetCrawler("")
