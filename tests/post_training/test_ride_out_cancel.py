"""Cancelling an awaited call stops it only while the gateway has taken nothing
of it; once a write may have been taken the call finishes, so the SDK's state
stays the trainer's. A cancelled wait isn't the job's outcome, cleanup still
goes out, and the caller's deadline holds before every request and across
waits."""

import asyncio
import time

import httpx
import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http, types

from .helpers import MODEL, client, datum


def _steps(trainer, n):
    for _ in range(n):
        trainer.forward_backward([datum(8)], "importance_sampling")
        trainer.optim_step(types.AdamParams()).result()


def _until(check, timeout=5.0):
    end = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


def test_a_load_cancelled_after_the_gateway_took_it_still_sets_the_step(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        _steps(trainer, 1)
        path = trainer.save_state("at1").result().path
        _steps(trainer, 2)
        assert trainer._step == 3
        gw.hold.add("load_state")  # taken, not finished yet

        async def go():
            task = asyncio.ensure_future(trainer.load_state_async(path))
            while not gw.calls("POST", r".*/load_state"):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        gw.release()
        _until(lambda: trainer._step == 1)  # the load finished and set the step
        _steps(trainer, 1)  # the next step is at the trainer's step
        assert gw.trainer[trainer.model_id]["step"] == 2


def test_a_step_cancelled_after_a_lost_reply_is_applied_once_and_kept(gw, monkeypatch):
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.2)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        trainer.forward_backward([datum(8)], "importance_sampling")
        gw.lose_reply_next.append(("POST", r".*/optim_step"))  # taken, reply lost

        async def go():
            task = asyncio.ensure_future(trainer.optim_step_async(types.AdamParams()))
            while not gw.calls("POST", r".*/optim_step"):
                await asyncio.sleep(0.01)
            task.cancel()  # during the retry wait
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        _until(lambda: len(gw.calls("POST", r".*/optim_step")) == 2)  # resent
        time.sleep(0.2)
        _steps(trainer, 1)
        assert gw.trainer[trainer.model_id]["step"] == 2  # once each, in step


def test_cancelling_one_waiter_leaves_the_job_for_another(gw, monkeypatch):
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.2)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        future = trainer.save_state("s")  # taken
        gw.fail_next(503, 503)  # its first polls are turned away

        async def go():
            task = asyncio.ensure_future(future.result_async())
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        assert future.result(timeout=5).path.endswith("/states/s")


def test_a_cancelled_create_still_closes_a_session_whose_model_failed(gw, monkeypatch):
    def refused_late(*_args):  # the model request is in flight when the cancel lands
        time.sleep(0.2)
        return httpx.Response(422, json={"detail": "model refused"})

    monkeypatch.setattr(gw, "_create_model", refused_late)
    with client(gw) as service:

        async def go():
            task = asyncio.ensure_future(
                service.create_lora_training_client_async(MODEL)
            )
            while not gw.sessions:
                await asyncio.sleep(0.001)
            task.cancel()
            with pytest.raises((asyncio.CancelledError, post_training.APIStatusError)):
                await task

        asyncio.run(go())
        [sid] = gw.sessions
        _until(lambda: gw.sessions[sid]["state"] == "closed", 2.0)  # not at exit


def test_no_new_request_starts_past_the_callers_deadline(gw, service, monkeypatch):
    source = service.create_lora_training_client(MODEL).result()
    path = source.save_state("s").result().path
    job = gw._job

    def slow_job(body, handle):  # the new session's create job answers late
        time.sleep(0.12)
        return job(body, handle)

    future = service.create_training_client_from_state(path)
    monkeypatch.setattr(gw, "_job", slow_job)
    with pytest.raises(post_training.APITimeoutError):
        future.result(timeout=0.01)
    assert not gw.calls("POST", r".*/load_state")  # not started past the deadline
    monkeypatch.setattr(gw, "_job", job)
    assert future.result(timeout=10).get_info().model_data.model_name == MODEL
    assert len(gw.calls("POST", r".*/load_state")) == 1


def test_the_gateways_retry_after_holds_for_the_next_wait(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        future = trainer.save_state("s")
        job = gw._job
        refused = []

        def busy_once(body, handle):
            if not refused:
                refused.append(handle)
                return httpx.Response(
                    429, headers={"retry-after": "3"}, json={"detail": "busy"}
                )
            return job(body, handle)

        monkeypatch.setattr(gw, "_job", busy_once)
        with pytest.raises(post_training.APITimeoutError):
            future.result(timeout=0.01)
        polls = len(gw.calls("GET", r"/v1/training/.+"))
        with pytest.raises(post_training.APITimeoutError):
            future.result(timeout=0.05)  # still inside the gateway's 3 s
        assert len(gw.calls("GET", r"/v1/training/.+")) == polls  # nothing sent
