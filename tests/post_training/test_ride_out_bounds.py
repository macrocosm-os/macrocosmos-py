"""The limits around riding out a busy gateway: a cancelled call sends nothing
more, a wait ends at its caller's timeout, the outage window is checked before
each resend and doesn't count credit pauses, retries are never a flood, the
gateway's Retry-After holds across polls, and a stuck sample says so."""

import asyncio
import logging
import time

import httpx
import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http, futures, sampling_client, types

from .helpers import MODEL, client


def _posts(gw, op):
    return len(gw.calls("POST", rf".*/{op}"))


def test_a_cancelled_optim_step_sends_nothing_more(gw, monkeypatch):
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.05)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        gw.fail_next(*[503] * 500)  # the gateway turns the step away, again and again

        async def go():
            task = asyncio.ensure_future(trainer.optim_step_async(types.AdamParams()))
            while _posts(gw, "optim_step") < 5:
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return _posts(gw, "optim_step")

        sent = asyncio.run(go())
        gw._fail_next.clear()  # the gateway takes the next one: there mustn't be one
        time.sleep(0.4)
        assert _posts(gw, "optim_step") <= sent + 1  # one may have been on its way
        assert gw.trainer[trainer.model_id]["step"] == 0  # the model never moved


def test_the_outage_window_is_checked_again_before_a_resend(gw, monkeypatch):
    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.035)
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.11)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        gw.fail_next(*[503] * 5)
        with pytest.raises(post_training.APIStatusError):
            trainer.optim_step(types.AdamParams()).result()
        assert _posts(gw, "optim_step") == 1  # the window ended during the wait
        gw._fail_next.clear()


def test_a_credit_pause_doesnt_use_up_the_outage_window(gw, monkeypatch):
    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.3)
    monkeypatch.setattr(_http, "BILLING_RETRY_S", 0.4)  # longer than the window
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.01)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        gw.fail_next(402, 503)  # out of credit, topped up, then one busy moment
        trainer.optim_step(types.AdamParams()).result()
        assert gw.trainer[trainer.model_id]["step"] == 1


def test_retry_after_zero_is_never_a_flood(monkeypatch):
    monkeypatch.setattr(_http, "RIDE_OUT_S", 1.2)
    hits = []

    def busy(request):
        hits.append(request)
        return httpx.Response(
            503, headers={"retry-after": "0"}, json={"detail": "busy"}
        )

    gw = _http.Gateway("k", "http://gw.test", transport=httpx.MockTransport(busy))
    with pytest.raises(post_training.APIStatusError):
        gw.request("POST", "/models/m-m0/optim_step", {}, ride_out=True)
    assert len(hits) <= 4  # at most one every _MIN_RETRY_WAIT_S
    assert _http._backoff(10_000) <= 12.0  # and no overflow, however many retries


def test_a_poll_honours_the_gateways_retry_after_across_requests():
    error = post_training.InternalServerError("503 busy", status_code=503)
    error.retry_after = 0.4
    times = []

    def fetch():
        times.append(time.monotonic())
        if len(times) == 1:
            raise error
        return {"state": "done"}

    futures.poll(fetch, bool, timeout=5, what="job")
    assert times[1] - times[0] >= 0.4


def test_a_stuck_sample_says_so_while_its_poll_hangs(gw, monkeypatch, caplog):
    monkeypatch.setattr(sampling_client, "SLOW_SAMPLE_NOTICE_S", 0.05)
    monkeypatch.setattr(sampling_client, "SLOW_SAMPLE_REPEAT_S", 0.1)
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        get = sampler._get_result

        async def hanging(handle, started):  # a result GET with no reply for a while
            await asyncio.sleep(0.45)
            return await get(handle, started)

        monkeypatch.setattr(sampler, "_get_result", hanging)
        with caplog.at_level(logging.WARNING, logger=sampling_client.__name__):
            sampler.sample([1, 2], num_samples=1).result(timeout=10)
    told = [r.getMessage() for r in caplog.records if "has waited" in r.getMessage()]
    assert len(told) >= 3  # during the one hanging GET, not after it
    assert all("(sample " in m for m in told)  # names the sample
