"""The client's idea of the trainer's state stays true through interrupted loads,
late named saves and cancelled async creates."""

import asyncio
import json
import threading

import pytest

from macrocosmos import post_training as pt
from macrocosmos.post_training import training_client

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


# --- a cancelled async create ---------------------------------------------------------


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
