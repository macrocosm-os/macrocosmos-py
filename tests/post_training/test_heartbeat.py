"""Session heartbeats: the client tells the gateway its open sessions are alive."""

import logging
import time

import pytest

from macrocosmos.post_training import service_client

from .helpers import MODEL, client

BEAT = r"/v1/sessions/[^/]+/heartbeat"


@pytest.fixture(autouse=True)
def fast_beats(monkeypatch):
    monkeypatch.setattr(service_client, "HEARTBEAT_PERIOD_S", 0.01)


def wait_until(check, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def beats(gw, sid=None):
    return [
        r
        for r in gw.calls("POST", BEAT)
        if sid is None or r.url.path == f"/v1/sessions/{sid}/heartbeat"
    ]


def test_no_heartbeat_before_a_session_opens(gw):
    service = client(gw)
    time.sleep(0.05)
    assert service._heartbeat is None and not beats(gw)
    service.close()


def test_an_open_session_beats_until_close(gw):
    service = client(gw)
    trainer = service.create_lora_training_client(MODEL).result()
    wait_until(lambda: len(beats(gw, trainer.session_id)) >= 3)
    assert service._heartbeat.daemon

    service.close()
    service._heartbeat.join(timeout=5)
    assert not service._heartbeat.is_alive()
    sent = len(beats(gw))
    time.sleep(0.05)
    assert len(beats(gw)) == sent


def test_a_session_the_gateway_closed_stops_beating_and_says_so(gw, caplog):
    with client(gw) as service:
        gone = service.create_lora_training_client(MODEL).result().session_id
        alive = service.create_lora_training_client(MODEL).result().session_id
        with caplog.at_level(logging.WARNING, logger=service_client.__name__):
            gw.expire(gone)
            wait_until(lambda: gone in service._unbeaten)
            sent = len(beats(gw, gone))
            before = len(beats(gw, alive))
            wait_until(lambda: len(beats(gw, alive)) >= before + 3)
        assert len(beats(gw, gone)) == sent  # the other session keeps beating
        assert f"session {gone} was closed by the gateway" in caplog.text


def test_a_gateway_without_heartbeats_is_left_alone(gw, caplog):
    gw.heartbeats_supported = False
    with caplog.at_level(logging.WARNING, logger=service_client.__name__):
        with client(gw) as service:
            sid = service.create_lora_training_client(MODEL).result().session_id
            wait_until(lambda: sid in service._unbeaten)
            assert len(beats(gw)) == 1
            # Training is unaffected.
            assert service._heartbeat.is_alive()
    assert caplog.text == ""


def test_failing_heartbeats_warn_once_and_keep_trying(gw, caplog, monkeypatch):
    monkeypatch.setattr(service_client, "HEARTBEAT_WARN_AFTER_S", 0.0)
    with client(gw) as service:
        sid = service.create_lora_training_client(MODEL).result().session_id
        with caplog.at_level(logging.WARNING, logger=service_client.__name__):
            gw.fail_next(503, 503, 503)
            wait_until(lambda: len(beats(gw, sid)) >= 6)
        assert caplog.text.count("heartbeats have failed") == 1
        assert sid not in service._unbeaten  # a blip doesn't stop the beats
