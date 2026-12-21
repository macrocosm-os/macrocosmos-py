"""`PostTrainingClient(display_name=...)` names the sessions it opens, as Tinker's
`ServiceClient(display_name=...)` does, on a gateway that says it takes the name."""

import json
import logging

import pytest

from macrocosmos.post_training import service_client

from .helpers import MODEL, client

pytestmark = pytest.mark.usefixtures("no_backoff")


def _opens(gw):
    return [json.loads(r.content) for r in gw.calls("POST", r"/v1/sessions")]


@pytest.fixture
def names(gw):
    gw.client_config["session_display_name"] = True
    return gw


def test_every_session_the_client_opens_is_named(names):
    gw = names
    with client(gw, display_name="nightly run") as service:
        trainer = service.create_lora_training_client(MODEL).result()
        service.create_sampling_client(base_model=MODEL)
        assert [b["display_name"] for b in _opens(gw)] == ["nightly run"] * 2
        assert {s["display_name"] for s in gw.sessions.values()} == {"nightly run"}
        rest = service.create_rest_client()
        session = rest.get_session(trainer.session_id).result()
        assert session.display_name == "nightly run"


def test_without_a_name_none_is_sent(names, service):
    trainer = service.create_lora_training_client(MODEL).result()
    [body] = _opens(names)
    assert "display_name" not in body
    rest = service.create_rest_client()
    assert rest.get_session(trainer.session_id).result().display_name is None


def test_a_gateway_that_cant_name_sessions_opens_them_unnamed_and_says_so(gw, caplog):
    with caplog.at_level(logging.WARNING, logger=service_client.__name__):
        with client(gw, display_name="nightly run") as service:
            service.create_lora_training_client(MODEL).result()
            service.create_lora_training_client(MODEL).result()
    assert all("display_name" not in b for b in _opens(gw))
    told = [r for r in caplog.records if "can't name sessions" in r.getMessage()]
    assert len(told) == 1  # once per client, not per open


def test_a_replica_that_refuses_the_name_still_opens_and_naming_stops(names, caplog):
    gw = names
    gw.client_config["client_session_id"] = True
    gw.old_build = True  # refuses both of the open's optional fields at once
    with caplog.at_level(logging.WARNING, logger=service_client.__name__):
        with client(gw, display_name="nightly run") as service:
            service.create_lora_training_client(MODEL).result()
            gw.old_build = False
            service.create_lora_training_client(MODEL).result()
    refused, plain, later = _opens(gw)
    assert refused["display_name"] == "nightly run" and "session_id" in refused
    assert "display_name" not in plain and "session_id" not in plain
    assert "display_name" not in later and "session_id" not in later
    assert len(gw.sessions) == 2
    assert any("can't name sessions" in r.getMessage() for r in caplog.records)


def test_a_replica_that_refuses_only_the_name_keeps_the_session_id(names, monkeypatch):
    """It knows the client's session id, so the open without the name is still
    sent again after a lost reply, and finds the session the first send opened."""
    gw = names
    gw.client_config["client_session_id"] = True
    monkeypatch.setattr(
        gw, "_takes", lambda capability: capability != "session_display_name"
    )
    real, seen = gw._open, []

    def lose_the_unnamed_opens_reply(body):
        seen.append(body)
        if len(seen) == 2:  # the open without the name: taken, its reply lost
            gw.lose_reply_next.append(("POST", r"/v1/sessions"))
        return real(body)

    monkeypatch.setattr(gw, "_open", lose_the_unnamed_opens_reply)
    with client(gw, display_name="nightly run") as service:
        trainer = service.create_lora_training_client(MODEL).result()
    named, unnamed, again = _opens(gw)
    assert named["display_name"] == "nightly run"
    assert unnamed == again == {k: v for k, v in named.items() if k != "display_name"}
    assert list(gw.sessions) == [trainer.session_id] == [named["session_id"]]


def test_a_name_that_isnt_a_str_is_a_type_error(gw):
    with pytest.raises(TypeError, match="display_name must be a str"):
        client(gw, display_name=123)
