"""Saving the trainer's state and resuming from it, as on Tinker: `save_state`,
`load_state(_with_optimizer)` and `create_training_client_from_state(_with_optimizer)`.
A state is the LoRA's weights, AdamW's moments and the step; the trainer also
keeps one after every step and at close, `mc://{model_id}/latest`."""

import asyncio
import json

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import types

from .helpers import MODEL, client, datum

pytestmark = pytest.mark.usefixtures("no_backoff")
ADAM = types.AdamParams(learning_rate=1e-4)


def train(trainer, steps: int) -> None:
    for _ in range(steps):
        trainer.forward_backward([datum(4)], "importance_sampling")
        trainer.optim_step(ADAM).result()


def sent(gw, op: str) -> list:
    return [json.loads(r.content) for r in gw.calls("POST", rf".+/{op}")]


def test_save_state_saves_the_trainers_state_under_its_name(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    train(trainer, 2)
    saved = trainer.save_state("ckpt-2").result()
    assert saved.path == f"mc://{trainer.model_id}/states/ckpt-2"
    assert sent(gw, "save_state")[0]["name"] == "ckpt-2"
    assert gw.states[saved.path] == 2


def test_resuming_with_the_optimizer_continues_at_the_saved_step(gw, service):
    old = service.create_lora_training_client(base_model=MODEL).result()
    train(old, 3)
    path = old.save_state("ckpt-3").result().path
    trainer = service.create_training_client_from_state_with_optimizer(path).result()
    assert trainer.model_id != old.model_id
    assert gw.loads[-1] == {
        "model_id": trainer.model_id,
        "seq_id": 1,
        "path": path,
        "optimizer": True,
    }
    # The next optim_step applies at step 3, so the trainer takes it: no replay.
    train(trainer, 1)
    assert sent(gw, "optim_step")[-1]["at_step"] == 3
    assert gw.trainer[trainer.model_id]["step"] == 4


def test_a_closed_session_resumes_from_its_latest_state(gw):
    with client(gw) as first:
        old = first.create_lora_training_client(base_model=MODEL).result()
        train(old, 2)
    with client(gw) as second:  # a new client, after the old one closed its session
        trainer = second.create_training_client_from_state(
            f"mc://{old.model_id}/latest"
        ).result()
        assert gw.loads[-1]["optimizer"] is False
        train(trainer, 1)
        assert sent(gw, "optim_step")[-1]["at_step"] == 2


def test_from_state_opens_the_session_on_the_states_base_model_and_rank(gw, service):
    old = service.create_lora_training_client(
        base_model="Qwen/Qwen3-8B", rank=16
    ).result()
    service.create_training_client_from_state(f"mc://{old.model_id}/latest").result()
    opened = [json.loads(r.content) for r in gw.calls("POST", r"/v1/sessions")]
    assert opened[-1]["base_model"] == "Qwen/Qwen3-8B"
    assert opened[-1]["requirements"]["max_lora_rank"] == 16


def test_load_state_into_the_same_model_rewinds_its_step(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    train(trainer, 1)
    path = trainer.save_state("one").result().path
    train(trainer, 2)
    loaded = trainer.load_state(path).result()
    assert loaded.path == path and trainer._step == 1
    train(trainer, 1)
    assert sent(gw, "optim_step")[-1]["at_step"] == 1


def test_a_save_and_a_load_can_be_sent_back_to_back(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    train(trainer, 1)
    saved = trainer.save_state("now")  # not waited on
    trainer.load_state_with_optimizer(f"mc://{trainer.model_id}/states/now").result()
    assert trainer._step == 1
    assert saved.result().path.endswith("/states/now")


def test_load_state_refuses_while_gradients_wait_for_a_step(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    trainer.forward_backward([datum(4)], "importance_sampling")
    with pytest.raises(ValueError, match="call optim_step first"):
        trainer.load_state(f"mc://{trainer.model_id}/latest")
    assert sent(gw, "load_state") == []


def test_a_missing_state_is_an_error(gw, service):
    old = service.create_lora_training_client(base_model=MODEL).result()
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    with pytest.raises(post_training.NotFoundError, match="state not found"):
        trainer.load_state(f"mc://{old.model_id}/states/never")
    with pytest.raises(post_training.RequestFailedError, match="FileNotFoundError"):
        trainer.load_state(f"mc://{trainer.model_id}/states/never")


def test_a_state_of_another_base_model_is_refused(gw, service):
    old = service.create_lora_training_client(base_model="Qwen/Qwen3-8B").result()
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    with pytest.raises(
        post_training.ConflictError, match="the state is of Qwen/Qwen3-8B"
    ):
        trainer.load_state(f"mc://{old.model_id}/latest")


def test_async_forms(gw, service):
    async def main():
        old = await service.create_lora_training_client_async(base_model=MODEL)
        path = (await (await old.save_state_async("a"))).path
        trainer = await service.create_training_client_from_state_with_optimizer_async(
            path
        )
        loaded = await (await trainer.load_state_async(path))
        return trainer, loaded, path

    trainer, loaded, path = asyncio.run(main())
    assert loaded.path == path and trainer._step == 0
    assert trainer.model_id in gw.trainer


def open_sessions(gw):
    return {s for s, v in gw.sessions.items() if v["state"] == "open"}


def test_a_failed_resume_closes_the_session_it_opened(gw, service):
    source = service.create_lora_training_client(base_model=MODEL).result()
    before = open_sessions(gw)
    path = f"mc://{source.model_id}/states/missing"
    with pytest.raises(post_training.NotFoundError, match="states/missing"):
        service.create_training_client_from_state(path).result()
    assert open_sessions(gw) == before  # nothing left holding a GPU


@pytest.mark.parametrize(
    "path",
    [
        "mc://{m}/adapters/rollout-1",
        "mc://{m}/states/",
        "mc://{m}/state/a",
        "mc://{m}/states/.hidden",
        "mc://{m}/latest/",
        "{m}/latest",
        "mc://{m}",
    ],
)
def test_a_path_that_isnt_a_state_is_refused_before_anything_opens(gw, service, path):
    source = service.create_lora_training_client(base_model=MODEL).result()
    opened = len(gw.calls("POST", r"/v1/sessions"))
    with pytest.raises(ValueError, match="not a saved state's path"):
        service.create_training_client_from_state(path.format(m=source.model_id))
    with pytest.raises(ValueError, match="not a saved state's path"):
        source.load_state(path.format(m=source.model_id))
    assert len(gw.calls("POST", r"/v1/sessions")) == opened


def _flaky_load_poll(monkeypatch):
    """The first poll of a load_state job fails with a network error."""
    from macrocosmos.post_training.training_client import TrainingClient

    real_submit, real_wait = TrainingClient._submit, TrainingClient._wait
    state = {"last": None, "failed": False}

    def submit(self, op, body):
        state["last"] = op
        return real_submit(self, op, body)

    def wait(self, handle, timeout):
        if state["last"] == "load_state" and not state["failed"]:
            state["failed"] = True
            raise post_training.APIConnectionError("connection reset")
        return real_wait(self, handle, timeout)

    monkeypatch.setattr(TrainingClient, "_submit", submit)
    monkeypatch.setattr(TrainingClient, "_wait", wait)


def test_waiting_again_polls_the_same_load(gw, service, monkeypatch):
    source = service.create_lora_training_client(base_model=MODEL).result()
    train(source, 1)
    _flaky_load_poll(monkeypatch)
    future = service.create_training_client_from_state(f"mc://{source.model_id}/latest")
    with pytest.raises(post_training.APIConnectionError):
        future.result()
    train(source, 1)  # `latest` moves on meanwhile
    trainer = future.result()  # the same load, not a second one of the newer latest
    assert len(gw.calls("POST", r"/v1/models/[^/]+/load_state")) == 1
    assert trainer._step == 1


def test_an_async_resume_that_fails_closes_its_session(gw, service, monkeypatch):
    import time

    source = service.create_lora_training_client(base_model=MODEL).result()
    before = open_sessions(gw)
    _flaky_load_poll(monkeypatch)
    with pytest.raises(post_training.APIConnectionError):
        asyncio.run(
            service.create_training_client_from_state_async(
                f"mc://{source.model_id}/latest"
            )
        )
    deadline = time.monotonic() + 5
    while open_sessions(gw) != before and time.monotonic() < deadline:
        time.sleep(0.02)  # closed in the background
    assert open_sessions(gw) == before


def test_a_resume_honours_the_callers_timeout(gw, service):
    import time

    source = service.create_lora_training_client(base_model=MODEL).result()
    gw.hold.add("load_state")
    future = service.create_training_client_from_state(f"mc://{source.model_id}/latest")
    start = time.monotonic()
    with pytest.raises(post_training.APITimeoutError):
        future.result(timeout=0.2)
    assert time.monotonic() - start < 2
    gw.release()
    assert future.result(timeout=5).model_id
    assert len(gw.calls("POST", r"/v1/models/[^/]+/load_state")) == 1


def test_a_404_that_isnt_a_missing_state_keeps_its_reason(gw, service, monkeypatch):
    from macrocosmos.post_training.training_client import TrainingClient

    def gone(self, op, body):
        raise post_training.NotFoundError(
            "POST /v1/models/x/load_state: 404 model not found", status_code=404
        )

    trainer = service.create_lora_training_client(base_model=MODEL).result()
    monkeypatch.setattr(TrainingClient, "_submit", gone)
    with pytest.raises(post_training.NotFoundError) as e:
        trainer.load_state(f"mc://{trainer.model_id}/latest")
    assert "model not found" in str(e.value) and "no saved state" not in str(e.value)
    assert f"mc://{trainer.model_id}/latest" in str(e.value)
