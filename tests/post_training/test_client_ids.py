"""Calls that create something name it themselves when the gateway takes that, so a
call whose reply was lost (the connection dropped after the gateway took it) is
sent again and finds what the first one made, instead of failing the run or
paying twice."""

import json

import httpx
import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http, service_client

from .helpers import MODEL, client

pytestmark = pytest.mark.usefixtures("no_backoff")


def _bodies(gw, pattern):
    return [json.loads(r.content) for r in gw.calls("POST", pattern)]


@pytest.fixture
def takes_ids(gw):
    gw.client_config.update(client_batch_id=True, client_session_id=True)
    return gw


def test_a_sample_whose_reply_was_lost_is_sent_again_and_sampled_once(
    takes_ids, service
):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.lose_reply_next.append(("POST", r"/v1/sampling"))
    response = sampler.sample([1, 2, 3], num_samples=2).result()
    assert len(response.sequences) == 2
    first, again = _bodies(gw, r"/v1/sampling")
    assert first == again and len(first["batch_id"]) == 32
    # The resend found the batch the first one made: one sampling job.
    assert [h for h in gw.jobs if first["batch_id"] in h] == [
        f"{first['session_id']}.{first['batch_id']}.1"
    ]


def test_a_resend_after_a_failed_result_names_a_new_batch(takes_ids, service):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next_samples = [("sampler restarted", True)]
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    first, resent = _bodies(gw, r"/v1/sampling")
    # The failed batch's keys hold its failure: the resend's results need their own.
    assert first["batch_id"] != resent["batch_id"]
    assert {k: v for k, v in first.items() if k != "batch_id"} == {
        k: v for k, v in resent.items() if k != "batch_id"
    }


def test_a_named_sample_that_may_have_been_taken_is_resent_only_a_few_times(
    takes_ids, service
):
    # A resend after a 502 is deduplicated only by the replica that took the
    # batch, so it gets the usual few retries, not the 30 a busy gateway gets.
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(*([502] * (_http._RETRIES + 1)))
    with pytest.raises(post_training.InternalServerError):
        sampler.sample([1, 2, 3], num_samples=2).result()
    bodies = _bodies(gw, r"/v1/sampling")
    assert len(bodies) == _http._RETRIES + 1
    assert len({b["batch_id"] for b in bodies}) == 1


def test_a_sample_whose_results_were_released_unread_is_sampled_again(
    takes_ids, service
):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.results_gone_next = 1  # the first answer was lost, and the gateway let it go
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    first, again = _bodies(gw, r"/v1/sampling")
    # A new batch: the released one's keys can't hold results again.
    assert first["batch_id"] != again["batch_id"]
    assert {k: v for k, v in first.items() if k != "batch_id"} == {
        k: v for k, v in again.items() if k != "batch_id"
    }


def test_without_the_gateways_say_so_a_sample_is_neither_named_nor_sent_twice(
    gw, service
):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.lose_reply_next.append(("POST", r"/v1/sampling"))
    with pytest.raises(post_training.APIConnectionError):
        sampler.sample([1, 2, 3], num_samples=2).result()
    [body] = _bodies(gw, r"/v1/sampling")
    assert "batch_id" not in body


def test_an_open_whose_reply_was_lost_gets_the_session_the_first_one_opened(
    takes_ids, service
):
    gw = takes_ids
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    first, again = _bodies(gw, r"/v1/sessions")
    assert first == again and first["session_id"].startswith("pts-")
    assert list(gw.sessions) == [first["session_id"]]
    assert trainer.model_id.startswith(first["session_id"])


def test_without_the_gateways_say_so_an_open_is_neither_named_nor_sent_twice(
    gw, service
):
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    with pytest.raises(post_training.APIConnectionError):
        service.create_lora_training_client(base_model=MODEL)
    [body] = _bodies(gw, r"/v1/sessions")
    assert "session_id" not in body


def test_an_unreadable_config_means_no_ids_rather_than_no_session(gw, service):
    gw.config_status = 500
    service.create_lora_training_client(base_model=MODEL).result()
    [body] = _bodies(gw, r"/v1/sessions")
    assert "session_id" not in body


def test_a_replica_that_drops_the_batch_id_turns_naming_off(takes_ids, service):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.old_build = True  # the config came from a newer replica than this one
    sampler.sample([1, 2, 3], num_samples=2).result()
    gw.old_build = False
    gw.lose_reply_next.append(("POST", r"/v1/sampling"))
    with pytest.raises(post_training.APIConnectionError):  # not sent again blindly
        sampler.sample([1, 2, 3], num_samples=2).result()
    named, unnamed = _bodies(gw, r"/v1/sampling")
    assert "batch_id" in named and "batch_id" not in unnamed


def test_a_replica_that_refuses_the_session_id_still_opens(takes_ids, service):
    gw = takes_ids
    gw.old_build = True
    service.create_lora_training_client(base_model=MODEL).result()
    gw.old_build = False
    service.create_lora_training_client(base_model=MODEL).result()
    named, plain, later = _bodies(gw, r"/v1/sessions")
    assert "session_id" in named and "session_id" not in plain
    assert "session_id" not in later  # off for the rest of this client
    assert len(gw.sessions) == 2


def test_a_config_that_cant_be_read_isnt_asked_for_on_every_open(gw, service):
    gw.config_status = 503
    service.create_lora_training_client(base_model=MODEL).result()
    reads = len(gw.calls("GET", r"/v1/client/config"))
    service.create_lora_training_client(base_model=MODEL).result()
    assert len(gw.calls("GET", r"/v1/client/config")) == reads


def _fail_on_resend(gw, monkeypatch, status=422):
    """The first open is taken and its reply lost; the resend is refused."""
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    real = gw._open

    def open_(body):
        if gw.sessions:
            return httpx.Response(status, json={"detail": "refused"})
        return real(body)

    monkeypatch.setattr(gw, "_open", open_)


def test_a_session_whose_cleanup_failed_is_closed_by_close(takes_ids, monkeypatch):
    gw = takes_ids
    _fail_on_resend(gw, monkeypatch)
    gw.fail_next(None, None, 503, 503)  # open, resend, then the cleanup's close twice
    with client(gw) as service:
        with pytest.raises(post_training.UnprocessableEntityError):
            service.create_lora_training_client(base_model=MODEL)
        [sid] = gw.sessions
        assert gw.sessions[sid]["state"] == "open"  # the gateway was busy
    assert gw.sessions[sid]["state"] == "closed"  # close() tried it again


def test_a_refused_open_sends_no_cleanup_close(takes_ids, monkeypatch):
    gw = takes_ids
    gw.models = []  # every open is refused: nothing opens
    with client(gw) as service:
        with pytest.raises(post_training.UnprocessableEntityError):
            service.create_lora_training_client(base_model=MODEL)
    assert not gw.sessions
    assert not gw.calls("POST", r".*/close")  # nothing could have opened: no cleanup


def test_refused_opens_leave_nothing_to_close_at_exit(takes_ids):
    gw = takes_ids
    with client(gw) as service:
        gw.fail_next(401, 401, 401)  # the key is revoked after the config read
        for _ in range(3):
            with pytest.raises(post_training.AuthenticationError):
                service.create_lora_training_client(base_model=MODEL)
    # exiting raised nothing, and sent no closes for sessions never opened
    assert not gw.sessions and not gw.calls("POST", r".*/close")


def test_the_older_replica_fallback_closes_what_the_named_send_opened(
    takes_ids, monkeypatch
):
    gw = takes_ids
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    real = gw._open

    def newer_then_older(body):
        reply = real(body)
        gw.old_build = True  # the resend lands on an older replica
        return reply

    monkeypatch.setattr(gw, "_open", newer_then_older)
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        named, kept = gw.sessions
        assert gw.sessions[named]["state"] == "closed"
        assert gw.sessions[kept]["state"] == "open"
        assert trainer.session_id == kept


def test_an_id_conflict_never_closes_the_session_holding_it(takes_ids, monkeypatch):
    gw = takes_ids
    with client(gw) as other:
        other.create_lora_training_client(base_model=MODEL).result()
        [taken] = gw.sessions
        monkeypatch.setattr(
            service_client.secrets, "token_hex", lambda n: taken[len("pts-") :]
        )
        with client(gw) as service:
            with pytest.raises(post_training.ConflictError):
                service.create_lora_training_client(base_model=MODEL, rank=8)
        assert gw.sessions[taken]["state"] == "open"


@pytest.mark.parametrize(
    "reply",
    [
        lambda: httpx.Response(200, text="<html>a proxy's page</html>"),
        lambda: httpx.Response(201, json={"state": "open"}),  # no session_id
    ],
)
def test_an_open_whose_2xx_cant_be_read_closes_what_it_opened(
    takes_ids, monkeypatch, reply
):
    gw = takes_ids
    real = gw._open

    def opened_but_unreadable(body):
        real(body)
        return reply()

    monkeypatch.setattr(gw, "_open", opened_but_unreadable)
    with client(gw) as service:
        with pytest.raises(post_training.PostTrainingError):
            service.create_lora_training_client(base_model=MODEL)
    [sid] = gw.sessions
    assert gw.sessions[sid]["state"] == "closed"


def test_ctrl_c_during_an_accepted_open_still_closes_it(takes_ids, monkeypatch):
    gw = takes_ids
    real = gw._open

    def opened_then_interrupted(body):
        real(body)
        raise KeyboardInterrupt  # Ctrl-C while the reply is on its way

    monkeypatch.setattr(gw, "_open", opened_then_interrupted)
    with pytest.raises(KeyboardInterrupt):
        with client(gw) as service:
            service.create_lora_training_client(base_model=MODEL)
    [sid] = gw.sessions
    assert gw.sessions[sid]["state"] == "closed"  # closed on the way out


def test_a_reply_naming_another_session_closes_only_the_one_asked_for(
    takes_ids, monkeypatch
):
    gw = takes_ids
    with client(gw) as other:
        other.create_lora_training_client(base_model=MODEL).result()
        [theirs] = gw.sessions
        real = gw._open

        def wrong_session(body):
            real(body)
            return httpx.Response(201, json=gw.sessions[theirs])

        monkeypatch.setattr(gw, "_open", wrong_session)
        with client(gw) as service:
            with pytest.raises(post_training.PostTrainingError, match="isn't"):
                service.create_lora_training_client(base_model=MODEL)
        asked = next(s for s in gw.sessions if s != theirs)
        assert gw.sessions[asked]["state"] == "closed"
        assert gw.sessions[theirs]["state"] == "open"  # never touched


def test_a_malformed_fallback_reply_still_closes_the_named_session(
    takes_ids, monkeypatch
):
    gw = takes_ids
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    real = gw._open

    def newer_then_older_and_malformed(body):
        if "session_id" not in body:  # the anonymous open after the older 422
            return httpx.Response(201, json={"state": "open"})  # no session_id
        reply = real(body)
        gw.old_build = True  # the resend lands on an older replica
        return reply

    monkeypatch.setattr(gw, "_open", newer_then_older_and_malformed)
    with client(gw) as service:  # exiting (close()) must not hang
        with pytest.raises(post_training.PostTrainingError, match="isn't"):
            service.create_lora_training_client(base_model=MODEL)
    [named] = gw.sessions
    assert gw.sessions[named]["state"] == "closed"
    assert "session_id" not in _bodies(gw, r"/v1/sessions")[-1]  # the fallback ran


def test_an_open_whose_reply_body_cant_be_decoded_closes_it(takes_ids, monkeypatch):
    gw = takes_ids
    real = gw._open

    def corrupt_gzip(body):
        real(body)
        return httpx.Response(
            201, content=b"not gzip", headers={"content-encoding": "gzip"}
        )

    monkeypatch.setattr(gw, "_open", corrupt_gzip)
    with client(gw) as service:
        with pytest.raises(post_training.PostTrainingError, match="couldn't be read"):
            service.create_lora_training_client(base_model=MODEL)
    [sid] = gw.sessions
    assert gw.sessions[sid]["state"] == "closed"


def test_a_blank_session_id_from_an_older_gateway_is_refused(gw, monkeypatch):
    real = gw._open

    def blank_id(body):
        reply = real(body)
        return httpx.Response(201, json={**json.loads(reply.content), "session_id": ""})

    monkeypatch.setattr(gw, "_open", blank_id)
    with client(gw) as service:
        with pytest.raises(post_training.PostTrainingError, match="isn't"):
            service.create_lora_training_client(base_model=MODEL)
