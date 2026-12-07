import time

import pytest

from .fake_gateway import FakeGateway
from .helpers import client


@pytest.fixture
def gw():
    return FakeGateway()


@pytest.fixture
def service(gw):
    with client(gw) as service:
        yield service


@pytest.fixture
def no_backoff(monkeypatch):
    """Retries and polls don't sleep (patches the `time` module every client uses)."""
    monkeypatch.setattr(time, "sleep", lambda _s: None)
