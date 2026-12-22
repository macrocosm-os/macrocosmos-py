"""Saving the trainer's state and resuming from it, as on Tinker: `save_state`,
`load_state(_with_optimizer)` and `create_training_client_from_state(_with_optimizer)`.
A state is the LoRA's weights, AdamW's moments and the step; the trainer also
keeps one after every step and at close, `mc://{model_id}/latest`."""

import asyncio
import json
import warnings

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http, types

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
    with client(gw) as second, warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # a closed session: no warning
        trainer = second.create_training_client_from_state(
            f"mc://{old.model_id}/latest"
        ).result()
        assert gw.loads[-1]["optimizer"] is False
        train(trainer, 1)
        assert sent(gw, "optim_step")[-1]["at_step"] == 2


def test_resuming_from_a_session_still_open_warns(gw, service):
    old = service.create_lora_training_client(base_model=MODEL).result()
    train(old, 1)
    with pytest.warns(UserWarning, match=f"session {old.session_id} is still open"):
        trainer = service.create_training_client_from_state(
            f"mc://{old.model_id}/latest"
        )
    assert trainer.result().model_id != old.model_id  # a warning, not a refusal


def test_the_open_session_check_is_cheap_and_lets_a_cancel_through():
    from macrocosmos.post_training import service_client

    class Gateway:
        def __init__(self, error=None):
            self.error, self.calls = error, []

        def request(self, method, path, **kw):
            self.calls.append(kw)
            if self.error is not None:
                raise self.error
            return {"state": "closed"}

    cheap = Gateway()
    service_client._warn_if_still_open(cheap, "pts-abc-m0", "mc://pts-abc-m0/latest")
    assert cheap.calls == [{"retries": 1, "timeout": 5.0}]
    down = Gateway(_http.APIConnectionError("down"))
    service_client._warn_if_still_open(down, "pts-abc-m0", "mc://pts-abc-m0/latest")
    with pytest.raises(_http.Cancelled):  # best effort, but never past a cancel
        service_client._warn_if_still_open(
            Gateway(_http.Cancelled("gave up")), "pts-abc-m0", "mc://pts-abc-m0/latest"
        )


def test_from_state_opens_the_session_on_the_states_base_model_and_rank(gw, service):
    old = service.create_lora_training_client(
        base_model="Qwen/Qwen3.5-4B", rank=16
    ).result()
    service.create_training_client_from_state(f"mc://{old.model_id}/latest").result()
    opened = [json.loads(r.content) for r in gw.calls("POST", r"/v1/sessions")]
    assert opened[-1]["base_model"] == "Qwen/Qwen3.5-4B"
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
    old = service.create_lora_training_client(base_model="Qwen/Qwen3.5-4B").result()
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    with pytest.raises(
        post_training.ConflictError, match="the state is of Qwen/Qwen3.5-4B"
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

    def submit(self, op, body, *args):
        state["last"] = op
        return real_submit(self, op, body, *args)

    def wait(self, handle, timeout, op):
        if state["last"] == "load_state" and not state["failed"]:
            state["failed"] = True
            raise post_training.APIConnectionError("connection reset")
        return real_wait(self, handle, timeout, op)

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

    def gone(self, op, body, *args):
        raise post_training.NotFoundError(
            "POST /v1/models/x/load_state: 404 model not found", status_code=404
        )

    trainer = service.create_lora_training_client(base_model=MODEL).result()
    monkeypatch.setattr(TrainingClient, "_submit", gone)
    with pytest.raises(post_training.NotFoundError) as e:
        trainer.load_state(f"mc://{trainer.model_id}/latest")
    assert "model not found" in str(e.value) and "no saved state" not in str(e.value)
    assert f"mc://{trainer.model_id}/latest" in str(e.value)


def _until(check, seconds=5.0):
    import threading
    import time

    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        threading.Event().wait(0.02)  # real time: no_backoff stubs time.sleep
    return check()


def test_cancelling_while_the_session_opens_still_closes_it(gw, service, monkeypatch):
    import threading

    source = service.create_lora_training_client(base_model=MODEL).result()
    before = open_sessions(gw)
    real = service.create_lora_training_client

    def slow_setup(*args, **kw):
        created = real(*args, **kw)  # the session is open now
        threading.Event().wait(0.3)  # the model is still being asked for (real time:
        # no_backoff stubs time.sleep)
        return created

    monkeypatch.setattr(service, "create_lora_training_client", slow_setup)

    async def cancel_during_setup():
        task = asyncio.ensure_future(
            service.create_training_client_from_state_async(
                f"mc://{source.model_id}/latest"
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_during_setup())
    assert _until(lambda: open_sessions(gw) == before)


def test_cleanup_closes_the_session_even_if_the_model_never_answers(
    gw, service, monkeypatch
):
    from macrocosmos.post_training import service_client

    source = service.create_lora_training_client(base_model=MODEL).result()
    before = open_sessions(gw)

    def broken(*args, **kw):
        raise post_training.InternalServerError("gateway down", status_code=500)

    monkeypatch.setattr(service_client, "wait_for_job", broken)  # the model's poll
    with pytest.raises(post_training.InternalServerError):
        asyncio.run(
            service.create_training_client_from_state_async(
                f"mc://{source.model_id}/latest"
            )
        )
    assert _until(lambda: open_sessions(gw) == before)


def test_a_load_whose_replies_were_all_lost_is_the_same_load_later(
    gw, service, monkeypatch
):
    source = service.create_lora_training_client(base_model=MODEL).result()
    train(source, 1)
    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.0)  # the first lost reply is final
    gw.lose_reply_next.append(("POST", r"/v1/models/[^/]+/load_state"))
    future = service.create_training_client_from_state(f"mc://{source.model_id}/latest")
    with pytest.raises(post_training.APIConnectionError):
        future.result()
    train(source, 1)  # `latest` moves on meanwhile
    trainer = future.result()
    loads = [
        json.loads(r.content) for r in gw.calls("POST", r"/v1/models/[^/]+/load_state")
    ]
    assert len({b["seq_id"] for b in loads}) == 1  # one seq_id: one load
    assert trainer._step == 1
