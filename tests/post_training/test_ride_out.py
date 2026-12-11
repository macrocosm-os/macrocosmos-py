"""Training calls ride out a busy or unreachable gateway for minutes, as on
Tinker, so a short outage (a credit check, a deploy) pauses a run instead of
ending it. A sample still waiting says so now and then."""

import logging

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http, sampling_client

from .helpers import MODEL, client, datum

pytestmark = pytest.mark.usefixtures("no_backoff")


def test_a_training_step_rides_out_more_503s_than_the_retry_count(gw, caplog):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        gw.fail_next(*[503] * (_http._RETRIES * 3))  # the send, then its polls
        with caplog.at_level(logging.WARNING, logger=_http.__name__):
            out = trainer.forward_backward([datum(8)], "importance_sampling").result()
        assert len(out.loss_fn_outputs) == 1
        assert any("still retrying" in r.getMessage() for r in caplog.records)


def test_a_training_poll_rides_out_a_dropped_gateway(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        future = trainer.forward_backward([datum(8)], "importance_sampling")
        gw.fail_next(*[502, 504, 503] * 3)  # nine bad polls in a row
        assert len(future.result().loss_fn_outputs) == 1


def test_the_ride_out_ends_after_its_time(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        monkeypatch.setattr(_http, "RIDE_OUT_S", 0.0)  # the first 503 is final
        gw.fail_next(503)
        with pytest.raises(post_training.APIStatusError):
            trainer.optim_step(post_training.types.AdamParams()).result()


def test_other_calls_keep_the_retry_count(gw):
    with client(gw) as service:
        rest = service.create_rest_client()
        gw.fail_next(*[503] * (_http._RETRIES + 1))
        with pytest.raises(post_training.APIStatusError):
            rest.list_sessions().result()


def test_a_waiting_sample_says_so_again_while_it_waits(gw, monkeypatch, caplog):
    monkeypatch.setattr(sampling_client, "SLOW_SAMPLE_NOTICE_S", 0.0)
    monkeypatch.setattr(sampling_client, "SLOW_SAMPLE_REPEAT_S", 0.0)
    gw.polls_until_done = 4
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        with caplog.at_level(logging.WARNING, logger=sampling_client.__name__):
            sampler.sample([1, 2], num_samples=1).result()
    told = [r for r in caplog.records if "has waited" in r.getMessage()]
    assert len(told) >= 2  # not once only


def _always_503():
    raise post_training.InternalServerError("503 busy", status_code=503)


def test_a_poll_through_an_outage_still_ends_at_the_callers_timeout(monkeypatch):
    from macrocosmos.post_training import futures

    monkeypatch.setattr(_http, "RIDE_OUT_S", 60.0)
    with pytest.raises(post_training.APITimeoutError):
        futures.poll(_always_503, bool, timeout=0.3, what="job")


def test_a_poll_raises_the_gateways_error_once_the_outage_outlasts_the_ride_out(
    monkeypatch,
):
    from macrocosmos.post_training import futures

    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.3)
    with pytest.raises(post_training.InternalServerError):
        futures.poll(_always_503, bool, timeout=None, what="job")


def test_a_poll_that_gets_through_carries_on(monkeypatch):
    from macrocosmos.post_training import futures

    replies = iter([_always_503, _always_503, lambda: {"state": "done"}])
    job = futures.poll(lambda: next(replies)(), bool, timeout=5, what="job")
    assert job == {"state": "done"}
