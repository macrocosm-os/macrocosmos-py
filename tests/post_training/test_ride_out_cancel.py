"""Cancelling an awaited submission stops it only while the gateway has taken
nothing of it; once a write may have been taken it finishes, so the SDK's state
stays the trainer's. Cancelling a waiter never touches the job's own work (a
replay, the create's session), and cleanup still goes out. A run rides out a
gateway outage with each write applied once."""

import asyncio
import contextlib
import json
import threading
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


# --- the merge checks: an outage, and waiters during a gradient replay ---------


def test_a_run_rides_out_a_gateway_outage_and_applies_each_write_once(gw, monkeypatch):
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.01)
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        for _ in range(3):
            gw.fail_next(*[503] * 8)  # sends and polls turned away for a while
            _steps(trainer, 1)
        assert gw.trainer[trainer.model_id]["step"] == 3
        sent = gw.calls("POST", r".*/(forward_backward|optim_step)")
        seqs = {json.loads(r.content)["seq_id"] for r in sent}
        assert len(seqs) == 6  # resends reused their seq_id: one write each


def _busy_resends(gw, monkeypatch, times):
    """Turn away the trainer's first `times` resends of forward_backward after a
    restart (503, Retry-After 0.1 s); install it after the original was sent.
    Returns the count of forward_backward POSTs since."""
    op = gw._op
    seen = {"posts": 0}

    def maybe_busy(body, model_id, name):
        if name == "forward_backward":
            seen["posts"] += 1
            if seen["posts"] <= times:  # installed after the original was sent
                return httpx.Response(
                    503, headers={"retry-after": "0.1"}, json={"detail": "busy"}
                )
        return op(body, model_id, name)

    monkeypatch.setattr(gw, "_op", maybe_busy)
    return seen


def _stepped_with_its_batch(gw, trainer):
    last = json.loads(gw.calls("POST", r".*/optim_step")[-1].content)
    return last["pending"] == 1 and gw.trainer[trainer.model_id]["step"] == 1


def test_a_short_wait_during_a_gradient_replay_keeps_the_batch(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        trainer.forward_backward([datum(8)], "importance_sampling")
        gw.restart_trainer()  # the step's gradients are lost: it replays them
        seen = _busy_resends(gw, monkeypatch, 1)
        busy = threading.Event()  # keep the background settler off this step,
        trainer._settler.submit(busy.wait, 10)  # so the short wait does the replay
        future = trainer.optim_step(types.AdamParams())
        with contextlib.suppress(post_training.APITimeoutError):
            future.result(timeout=0.015)
        busy.set()
        future.result(timeout=10)
        assert seen["posts"] == 2  # the resend was turned away once, then taken
        assert _stepped_with_its_batch(gw, trainer)  # as on main: pending=1


def test_cancelling_a_waiter_during_a_gradient_replay_keeps_the_batch(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        trainer.forward_backward([datum(8)], "importance_sampling")
        gw.restart_trainer()
        seen = _busy_resends(gw, monkeypatch, 3)
        future = trainer.optim_step(types.AdamParams())

        async def go():
            task = asyncio.ensure_future(future.result_async())
            while seen["posts"] < 1:  # the replay is resending the batch
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        future.result(timeout=10)
        assert seen["posts"] == 4  # turned away three times, then taken
        assert _stepped_with_its_batch(gw, trainer)


def test_cancelling_one_create_waiter_leaves_a_usable_trainer(gw):
    gw.polls_until_done = 5  # the create takes a few polls
    with client(gw) as service:
        future = service.create_lora_training_client(MODEL)

        async def go():
            task = asyncio.ensure_future(future.result_async())
            await asyncio.sleep(0.1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        trainer = future.result(timeout=10)
        _steps(trainer, 1)  # its session is open: a real training op works
        assert gw.trainer[trainer.model_id]["step"] == 1


@pytest.mark.parametrize("refusals", [3, 1])  # the replay still refused / taken
def test_a_cancelled_load_leaves_the_earlier_step_its_batch_and_sends_nothing(
    gw, monkeypatch, refusals
):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        _steps(trainer, 1)
        path = trainer.save_state("at1").result().path
        trainer.forward_backward([datum(8)], "importance_sampling")
        gw.restart_trainer()  # the next step replays its gradients
        seen = _busy_resends(gw, monkeypatch, refusals)
        busy = threading.Event()  # the load, not the settler, resolves the step
        trainer._settler.submit(busy.wait, 10)
        step = trainer.optim_step(types.AdamParams())

        async def go():
            task = asyncio.ensure_future(trainer.load_state_async(path))
            while seen["posts"] < 1:  # the load is waiting on the step's replay
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        busy.set()
        step.result(timeout=10)
        _until(lambda: seen["posts"] == refusals + 1)
        time.sleep(0.2)  # the load's thread has finished the step by now
        last = json.loads(gw.calls("POST", r".*/optim_step")[-1].content)
        assert last["pending"] == 1  # the step kept its batch, as on main
        assert gw.trainer[trainer.model_id]["step"] == 2
        assert not gw.calls("POST", r".*/load_state")  # the cancelled load: nothing
        assert trainer._step == 2


def test_a_cancelled_config_read_isnt_remembered_as_a_failed_one(gw):
    gw.client_config["client_session_id"] = True
    with client(gw) as service:
        scope = _http.CancelScope()
        scope.event.set()  # cancelled before the config read goes out
        with _http.cancel_scope(scope), pytest.raises(_http.Cancelled):
            service._gw.supports("client_session_id")
        assert service._gw.supports("client_session_id")  # the next caller asks


def test_the_outage_window_is_checked_after_a_credit_pause(gw, monkeypatch):
    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.04)
    monkeypatch.setattr(_http, "BILLING_RETRY_S", 0.02)
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.001)
    op = gw._op
    posts = []

    def busy_then_late_402(body, model_id, name):
        if name != "optim_step":
            return op(body, model_id, name)
        posts.append(name)
        if len(posts) == 1:
            return httpx.Response(503, json={"detail": "busy"})
        if len(posts) == 2:
            time.sleep(0.06)  # sent inside the window, answered after it
            return httpx.Response(402, json={"detail": gw.credit_detail})
        return op(body, model_id, name)

    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        monkeypatch.setattr(gw, "_op", busy_then_late_402)
        with pytest.raises(post_training.APIStatusError):
            trainer.optim_step(types.AdamParams()).result()
        assert len(posts) == 2  # no POST after the window ran out
        assert gw.trainer[trainer.model_id]["step"] == 0


def test_a_pure_credit_pause_stays_on_the_billing_limit(gw, monkeypatch):
    # Only 402s, each slow to come back, for longer than the outage window in
    # all: no outage happened, so only the billing limit can end the call.
    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.05)
    monkeypatch.setattr(_http, "BILLING_RETRY_S", 0.005)
    op = gw._op
    posts = []

    def out_of_credit_for_a_while(body, model_id, name):
        if name != "optim_step":
            return op(body, model_id, name)
        posts.append(name)
        if len(posts) <= 6:  # 6 x 0.02 s of responses: past the 0.05 s window
            time.sleep(0.02)
            return httpx.Response(402, json={"detail": gw.credit_detail})
        return op(body, model_id, name)  # credit added

    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        monkeypatch.setattr(gw, "_op", out_of_credit_for_a_while)
        trainer.optim_step(types.AdamParams()).result()
        assert len(posts) == 7
        assert gw.trainer[trainer.model_id]["step"] == 1
