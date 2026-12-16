"""The client's idea of the trainer's state stays true through interrupted loads,
late named saves and cancelled async creates."""

import asyncio
import json
import threading

import httpx
import pytest

from macrocosmos import post_training as pt
from macrocosmos.post_training import _http, training_client

from .helpers import MODEL, client, datum


def step(trainer, tokens=4):
    trainer.forward_backward([datum(tokens)], "importance_sampling").result()
    trainer.optim_step(pt.AdamParams(learning_rate=1e-4)).result()


def interrupted_load(gw, trainer, path, monkeypatch, method="load_state"):
    """A load the trainer applies while the client's wait for it times out."""
    gw.hold.add("load_state")
    with monkeypatch.context() as patch:
        patch.setattr(training_client, "DEFAULT_TRAIN_TIMEOUT_S", 0.01)
        with pytest.raises(pt.APITimeoutError):
            getattr(trainer, method)(path).result()


def posts_since(gw, before):
    return [r.url.path for r in gw.requests[before:] if r.method == "POST"]


# --- an interrupted load ------------------------------------------------------------


@pytest.mark.parametrize("method", ["load_state", "load_state_with_optimizer"])
def test_the_next_step_after_an_interrupted_load_follows_the_loaded_state(
    gw, monkeypatch, method
):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        interrupted_load(gw, trainer, path, monkeypatch, method)
        gw.release()  # the load finishes on the trainer
        remote = gw.trainer[trainer.model_id]
        assert remote["step"] == 1

        step(trainer)
        sent = json.loads(gw.calls("POST", r".*/optim_step")[-1].content)
        assert (sent["at_step"], trainer._step, remote["step"]) == (1, 2, 2)
        assert len(gw.loads) == 1  # settled from the load's own job, not loaded again


def test_nothing_is_sent_while_an_interrupted_load_is_still_running(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        interrupted_load(gw, trainer, path, monkeypatch)  # still held

        before = len(gw.requests)
        for write in (
            lambda: trainer.forward_backward([datum(4)], "importance_sampling"),
            lambda: trainer.optim_step(pt.AdamParams(learning_rate=1e-4)),
            lambda: trainer.save_state("two"),
            lambda: trainer.save_weights_for_sampler(),
        ):
            with pytest.raises(pt.PostTrainingError, match="hasn't finished"):
                write()
        assert posts_since(gw, before) == []
        assert trainer._unstepped == []  # a refused forward_backward isn't queued

        gw.release()
        step(trainer)  # once it has finished, training goes on from the loaded state
        assert gw.trainer[trainer.model_id]["step"] == 2


def test_loading_again_recovers_from_an_interrupted_load(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        interrupted_load(gw, trainer, path, monkeypatch)
        gw.release()

        trainer.load_state(path).result()
        step(trainer)
        assert (trainer._step, gw.trainer[trainer.model_id]["step"]) == (2, 2)


def test_loading_again_after_a_rejected_step_recovers(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        gw.trainer[trainer.model_id]["step"] = 7  # the trainer moved on without us

        trainer.forward_backward([datum(4)], "importance_sampling").result()
        rejected = trainer.optim_step(pt.AdamParams(learning_rate=1e-4))
        with pytest.raises(pt.RequestFailedError, match="trainer is at step 7"):
            rejected.result()

        trainer.load_state(path).result()  # not stopped by the rejected step's error
        step(trainer)
        assert (trainer._step, gw.trainer[trainer.model_id]["step"]) == (2, 2)


def test_a_load_waits_for_a_step_that_could_still_replay(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        other = service.create_lora_training_client(MODEL).result()
        step(trainer, 4)
        step(other, 8)
        path = other.save_state("other").result().path  # at the same step number
        trainer.forward_backward([datum(6)], "importance_sampling").result()
        gw.restart_trainer()  # the step will need its data again
        gw.hold.add("optim_step")
        with monkeypatch.context() as patch:
            patch.setattr(training_client, "DEFAULT_TRAIN_TIMEOUT_S", 0.01)
            pending = trainer.optim_step(pt.AdamParams(learning_rate=1e-4))
            with pytest.raises(pt.APITimeoutError):
                pending.result()
            # Loading now would let the step's replay land on the loaded weights.
            with pytest.raises(pt.APITimeoutError):
                trainer.load_state(path).result()
        assert gw.loads == []
        gw.release()
        pending.result(timeout=3)
        trainer.load_state(path).result()
        assert trainer._step == gw.trainer[trainer.model_id]["step"] == 1


def test_a_load_whose_reply_was_lost_is_settled_from_that_same_load(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        monkeypatch.setattr(_http, "RIDE_OUT_S", 0.0)
        gw.lose_reply_next.append(("POST", r"/v1/models/[^/]+/load_state"))
        with pytest.raises(pt.APIConnectionError):
            trainer.load_state(path)
        assert len(gw.loads) == 1  # the gateway took it

        step(trainer)
        assert len(gw.loads) == 1  # found again under its seq_id, not loaded twice
        assert (trainer._step, gw.trainer[trainer.model_id]["step"]) == (2, 2)


@pytest.mark.parametrize("failure", ["503", "no connection"])
def test_a_load_turned_away_is_never_sent_again_later(gw, monkeypatch, failure):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        with monkeypatch.context() as patch:
            patch.setattr(_http, "RIDE_OUT_S", 0.0)
            if failure == "503":
                gw.fail_next(503)
            else:
                gw.raise_next.append(httpx.ConnectError("could not connect"))
            with pytest.raises(pt.APIError):
                trainer.load_state(path)
        backup = trainer.save_state("backup").result().path
        assert gw.states[backup] == 2  # not rewound by a load that never happened
        assert gw.loads == []


def test_a_refused_resend_doesnt_disprove_a_load_that_may_have_happened(
    gw, monkeypatch
):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        path = trainer.save_state("one").result().path
        step(trainer)
        monkeypatch.setattr(_http, "RIDE_OUT_S", 0.0)
        gw.lose_reply_next.append(("POST", r".*/load_state"))
        with pytest.raises(pt.APIConnectionError):
            trainer.load_state(path)
        assert len(gw.loads) == 1  # it was taken

        before = len(gw.requests)
        gw.fail_next(429)  # the resend that settles it is turned away
        with pytest.raises(pt.PostTrainingError, match="load_state"):
            trainer.save_state("backup")
        assert not [
            r for r in gw.requests[before:] if r.url.path.endswith("/save_state")
        ]

        backup = trainer.save_state("backup").result().path  # settled this time
        assert gw.states[backup] == 1 and trainer._step == 1
        assert len(gw.loads) == 1


def test_a_lost_reply_then_a_refused_retry_still_invalidates_named_saves(
    gw, monkeypatch
):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        other = service.create_lora_training_client(MODEL).result()
        step(trainer, 4)
        step(other, 8)
        named = trainer.save_weights_for_sampler("before").result().path
        path = other.save_state("other").result().path
        monkeypatch.setattr(_http, "_backoff", lambda attempt: 0)
        gw.lose_reply_next.append(("POST", r".*/load_state"))
        gw.fail_next(None, 403)  # the first send is taken, its retry refused
        with pytest.raises(pt.PostTrainingError):
            trainer.load_state(path)
        assert len(gw.loads) == 1

        before = len(gw.calls("POST", r".*/save_weights_for_sampler"))
        with pytest.raises(pt.PostTrainingError):
            trainer.create_sampling_client(named)
        assert len(gw.calls("POST", r".*/save_weights_for_sampler")) == before


# --- named saves --------------------------------------------------------------------


def test_a_named_save_resolved_after_a_load_cant_sample_the_loaded_weights(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        other = service.create_lora_training_client(MODEL).result()
        step(trainer, 4)
        step(other, 8)  # same step number, different weights
        saved = trainer.save_weights_for_sampler(name="before-load")
        trainer.load_state(other.save_state("other").result().path).result()
        old_path = saved.result().path  # resolved only after the load

        before = len(gw.calls("POST", r".*/save_weights_for_sampler"))
        with pytest.raises(pt.NotSupportedError, match="named save"):
            trainer.create_sampling_client(old_path)
        assert len(gw.calls("POST", r".*/save_weights_for_sampler")) == before


def test_an_interrupted_load_at_the_same_step_invalidates_named_saves(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        other = service.create_lora_training_client(MODEL).result()
        step(trainer, 4)
        step(other, 8)
        named = trainer.save_weights_for_sampler(name="mine").result().path
        other_state = other.save_state("other").result().path

        interrupted_load(gw, trainer, other_state, monkeypatch)
        before = len(gw.calls("POST", r".*/save_weights_for_sampler"))
        with pytest.raises(pt.PostTrainingError, match="hasn't finished"):
            trainer.create_sampling_client(named)  # still loading: nothing sent
        gw.release()
        with pytest.raises(pt.NotSupportedError, match="named save"):
            trainer.create_sampling_client(named)  # loaded: other weights now
        assert len(gw.calls("POST", r".*/save_weights_for_sampler")) == before


def test_a_named_save_of_unchanged_weights_can_still_be_sampled(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)
        named = trainer.save_weights_for_sampler(name="kept").result().path
        sampler = trainer.create_sampling_client(named)
        assert sampler.model_path != named  # through a fresh unnamed save
        assert "/adapters/rollout-" in sampler.model_path


def test_a_load_whose_reply_was_lost_invalidates_named_saves(gw, monkeypatch):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        other = service.create_lora_training_client(MODEL).result()
        step(trainer, 4)
        step(other, 8)
        named = trainer.save_weights_for_sampler("before-load").result().path
        path = other.save_state("other").result().path
        monkeypatch.setattr(_http, "RIDE_OUT_S", 0.0)
        gw.lose_reply_next.append(("POST", r"/v1/models/[^/]+/load_state"))
        with pytest.raises(pt.APIConnectionError):
            trainer.load_state(path)

        before = len(gw.calls("POST", r".*/save_weights_for_sampler"))
        with pytest.raises(pt.NotSupportedError, match="named save"):
            trainer.create_sampling_client(named)
        assert len(gw.calls("POST", r".*/save_weights_for_sampler")) == before


def test_a_late_save_doesnt_replace_a_newer_one_under_the_same_name(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        other = service.create_lora_training_client(MODEL).result()
        step(trainer, 4)
        step(other, 8)
        old = trainer.save_weights_for_sampler("best")
        trainer.load_state(other.save_state("other").result().path).result()
        current = trainer.save_weights_for_sampler("best").result().path
        assert old.result().path == current  # resolves last
        assert (
            "/adapters/rollout-" in trainer.create_sampling_client(current).model_path
        )


# --- a cancelled async create ---------------------------------------------------------


def test_an_async_create_cancelled_before_anything_was_sent_sends_nothing(
    gw, monkeypatch
):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    real = gw._client_config

    def delayed_config(body):
        entered.set()
        assert release.wait(5)
        return real(body)

    monkeypatch.setattr(gw, "_client_config", delayed_config)
    with client(gw) as service:
        create = service.create_lora_training_client

        def observed(*args, **kw):
            try:
                return create(*args, **kw)
            finally:
                finished.set()

        monkeypatch.setattr(service, "create_lora_training_client", observed)

        async def go():
            task = asyncio.ensure_future(
                service.create_lora_training_client_async(MODEL)
            )
            loop = asyncio.get_running_loop()
            try:
                assert await loop.run_in_executor(None, entered.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
            assert await loop.run_in_executor(None, finished.wait, 5)

        asyncio.run(go())
        assert [r.url.path for r in gw.requests if r.method == "POST"] == []


def test_a_cancelled_async_create_closes_its_own_session(gw, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = gw._job

    def blocked_poll(body, handle):
        entered.set()
        assert release.wait(5), "the test never released the model's creation"
        return original(body, handle)

    monkeypatch.setattr(gw, "_job", blocked_poll)

    async def exercise(service):
        task = asyncio.ensure_future(service.create_lora_training_client_async(MODEL))
        try:
            loop = asyncio.get_running_loop()
            assert await loop.run_in_executor(None, entered.wait, 5)
            [sid] = gw.sessions
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        deadline = loop.time() + 3  # checked before the client itself closes
        while gw.sessions[sid]["state"] != "closed" and loop.time() < deadline:
            await asyncio.sleep(0.02)
        assert gw.sessions[sid]["state"] == "closed"

    with client(gw) as service:
        asyncio.run(asyncio.wait_for(exercise(service), 12))
        trainer = service.create_lora_training_client(MODEL).result()
        step(trainer)  # the client is still usable


def test_an_async_create_that_succeeds_keeps_its_session(gw):
    async def create(service):
        return await service.create_lora_training_client_async(MODEL)

    with client(gw) as service:
        trainer = asyncio.run(create(service))
        step(trainer)
        assert gw.sessions[trainer.session_id]["state"] == "open"


# --- a busy gateway at startup, in real time (no backoff patched out) -----------------


@pytest.mark.parametrize("wait", [0.05, 30.0])  # short waits, and waits past the limit
def test_a_create_keeps_to_the_callers_timeout_while_the_gateway_is_busy(
    gw, monkeypatch, wait
):
    import time

    monkeypatch.setattr(_http, "_backoff", lambda attempt: wait)
    with client(gw) as service:
        future = service.create_lora_training_client(MODEL)
        gw.fail_next(None, *[503] * 10_000)  # the job is read; its info is refused on
        started = time.monotonic()
        with pytest.raises(pt.APITimeoutError, match="creating the LoRA"):
            future.result(timeout=1.0)
        assert time.monotonic() - started < 2.5  # the caller's limit, not the window
        gw._fail_next.clear()
        assert future.result().model_id  # the job's answer was kept


def test_a_cancelled_async_create_stops_resending_the_lora_create(gw, monkeypatch):
    import time

    monkeypatch.setattr(_http, "_backoff", lambda attempt: 0.01)
    with client(gw) as service:
        gw.fail_next(None, *[503] * 10_000)  # the session opens; the create is refused

        async def go():
            task = asyncio.ensure_future(
                service.create_lora_training_client_async(MODEL)
            )
            await asyncio.sleep(0.2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(go())
        [sid] = gw.sessions
        gw._fail_next.clear()  # the gateway is back: a create still being resent lands
        time.sleep(0.5)  # real time: resends every 10 ms would have landed by now
        assert gw.sessions[sid]["model"] is None  # no LoRA made after the cancel
        service.close()  # its close was refused too: closed now, not holding GPUs
        assert gw.sessions[sid]["state"] == "closed"


@pytest.mark.parametrize(
    "request_timeout, wait_timeout", [(30.0, None), (2.0, 60.0), (30.0, 1.0)]
)
def test_a_create_keeps_the_shorter_of_the_http_and_caller_timeouts(
    gw, request_timeout, wait_timeout
):
    # The caller's deadline caps each send, but never lengthens the client's own
    # HTTP timeout (30 s by default) to the whole wait.
    with client(gw, timeout=request_timeout) as service:
        future = service.create_lora_training_client(MODEL)
        assert future.result(timeout=wait_timeout).model_id
        [req] = gw.calls("GET", r"/v1/models/[^/]+$")
        limit = req.extensions["timeout"]
        most = (
            request_timeout
            if wait_timeout is None
            else min(request_timeout, wait_timeout)
        )
        assert 0 < limit["read"] <= most and 0 < limit["connect"] <= most
