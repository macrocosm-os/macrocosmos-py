"""Tinker 0.41's calling conventions, as the cookbook uses them, on our client."""

import asyncio
import json
import warnings

import httpx
import pytest

from macrocosmos import post_training as tinker
from macrocosmos.post_training import _http

from .helpers import MODEL

pytestmark = pytest.mark.usefixtures("no_backoff")

REAL_BACKOFF = _http._backoff  # taken before `no_backoff` patches it out


@pytest.fixture
def trainer(service):
    return service.create_lora_training_client(base_model=MODEL).result()


# --- samplers come back as futures of themselves ------------------------------------


def test_a_sampler_is_its_own_finished_future(service, trainer):
    saved = trainer.save_weights_for_sampler().result()
    for sampler in (
        service.create_sampling_client(base_model=MODEL),
        trainer.create_sampling_client(saved.path),
    ):
        assert sampler.result() is sampler
        assert sampler.done()
        assert asyncio.run(_awaited(sampler)) is sampler
        assert asyncio.run(sampler.coroutine()) is sampler
        assert sampler.future().result() is sampler


async def _awaited(future):
    return await future


def test_cookbook_style_sampling_with_result_and_await(service, trainer):
    sampler = service.create_sampling_client(base_model=MODEL).result()
    response = asyncio.run(_sample(sampler))
    assert len(response.sequences) == 2


async def _sample(sampler):
    return await sampler.sample([1, 2, 3], num_samples=2)


# --- APIFuture: coroutine() and future() --------------------------------------------


def test_coroutine_and_future_resolve_like_result(trainer):
    first = trainer.save_weights_for_sampler()
    assert asyncio.run(first.coroutine()).path == first.result().path
    second = trainer.save_weights_for_sampler()
    assert second.future().result(timeout=30).path == second.result().path


# --- using the future of a client as the client (deprecated on Tinker too) ----------


def test_the_future_of_a_client_can_be_used_as_the_client(service):
    future = service.create_lora_training_client(base_model=MODEL)
    with pytest.warns(DeprecationWarning, match="call .result"):
        model_id = future.model_id
    assert model_id == future.result().model_id
    sampler_future = future.result().save_weights_and_get_sampling_client()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert len(sampler_future.sample([1, 2], num_samples=1).result().sequences) == 1


# --- errors -------------------------------------------------------------------------


def test_api_error_catches_gateway_errors_but_not_unsupported_features(gw, service):
    gw.fail_next(422)
    with pytest.raises(tinker.APIError):
        service.create_lora_training_client(base_model=MODEL)
    # As on Tinker: a job that failed isn't an error talking to the gateway.
    assert not issubclass(tinker.RequestFailedError, tinker.APIError)
    assert issubclass(tinker.RequestFailedError, tinker.TinkerError)
    assert issubclass(tinker.APIConnectionError, tinker.APIError)
    assert not issubclass(tinker.NotSupportedError, tinker.APIError)


def test_get_server_capabilities_lists_the_base_models(gw, service):
    gw.retired_models = ["Qwen/Qwen2-7B"]
    caps = service.get_server_capabilities()
    models = {m.model_name: m for m in caps.supported_models}
    assert set(models) == {"Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B", "Qwen/Qwen2-7B"}
    assert models["Qwen/Qwen3.5-4B"].trainable and models["Qwen/Qwen3.5-4B"].sampleable
    assert not models["Qwen/Qwen2-7B"].trainable  # retired: no new sessions
    assert models["Qwen/Qwen3.5-4B"].max_context_length == 5120  # the samplers'
    rest = service.create_rest_client().get_server_capabilities().result()
    assert rest == caps
    assert asyncio.run(service.get_server_capabilities_async()) == caps


# --- optimizers other than Adam are refused, not ignored ----------------------------


class _Dimuon:
    type = "dimuon"
    learning_rate = 1e-3


class _AdamW:
    type = "adamw"


class _SGD:  # e.g. torch.optim.SGD(lr=0.1)
    def __init__(self):
        self.defaults = {"lr": 0.1}


@pytest.mark.parametrize(
    "optimizer",
    [_Dimuon(), tinker.DimuonOptimizerConfig(), {"type": "dimuon"}, _SGD()],
    ids=["dimuon-like", "DimuonOptimizerConfig", "dict", "sgd"],
)
def test_a_non_adam_optimizer_is_refused_before_a_session_opens(gw, service, optimizer):
    with pytest.raises(tinker.NotSupportedError, match="only Adam"):
        service.create_lora_training_client(base_model=MODEL, optimizer=optimizer)
    assert gw.calls("POST", r"/v1/sessions") == []


@pytest.mark.parametrize(
    "optimizer", [_AdamW(), tinker.AdamOptimizerConfig()], ids=["adamw-like", "config"]
)
def test_adam_is_accepted_as_the_optimizer(service, optimizer):
    trainer = service.create_lora_training_client(
        base_model=MODEL, optimizer=optimizer, user_metadata={"run": "x"}
    ).result()
    assert trainer.model_id


@pytest.mark.parametrize(
    "params",
    [_Dimuon(), _SGD(), {"lr": 0.1}, {"learning_rate": 1e-4, "momentum": 0.9}],
    ids=["dimuon-like", "sgd", "torch-style-dict", "unknown-field"],
)
def test_anything_but_adam_is_refused_by_optim_step(trainer, params):
    with pytest.raises(tinker.NotSupportedError):
        trainer.optim_step(params)


# --- the gateway turning a request away (429, 503) ----------------------------------


def test_a_turned_away_sampling_call_is_sent_again(gw, service):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(429, 503)
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    assert len(gw.calls("POST", r"/v1/sampling")) == 3


TURNED_AWAY = [429, 503] * (_http._RETRIES // 2 + 1)  # more than other calls retry


@pytest.mark.parametrize(
    "fail, posts",
    [(TURNED_AWAY, len(TURNED_AWAY) + 1), ([None, *TURNED_AWAY], 1)],
    ids=["the-send", "its-polls"],
)
def test_sampling_is_sent_again_past_the_usual_retries(gw, service, fail, posts):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(*fail)
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    assert len(gw.calls("POST", r"/v1/sampling")) == posts


def test_a_turned_away_session_open_is_sent_again_without_leaking(gw, service):
    gw.fail_next(429)
    service.create_lora_training_client(base_model=MODEL).result()
    assert len(gw.calls("POST", r"/v1/sessions")) == 2
    assert len(gw.sessions) == 1


def test_retry_after_is_honoured_capped_and_spread():
    request = httpx.Request("POST", "http://gw.test/v1/sampling")

    def waits(value):
        response = httpx.Response(429, headers={"retry-after": value}, request=request)
        return [_http._retry_after(response) for _ in range(200)]

    two = waits("2")
    assert all(2.0 <= w <= 3.0 for w in two)  # never sooner than asked
    assert len(set(two)) > 1  # spread out, not one wave
    assert all(30.0 <= w <= 45.0 for w in waits("999"))  # capped, then spread
    assert _http._retry_after(httpx.Response(429, request=request)) is None


def test_the_backoff_without_retry_after_is_spread_too():
    # REAL_BACKOFF: `no_backoff` replaces `_http._backoff` for this module's tests.
    first = [REAL_BACKOFF(0) for _ in range(200)]
    assert all(0.5 <= w <= 0.75 for w in first) and len(set(first)) > 1
    # Capped at 8 s, then spread.
    assert all(8.0 <= REAL_BACKOFF(30) <= 12.0 for _ in range(200))


# --- sampling a save by its path ----------------------------------------------------


def test_the_service_client_samples_a_save_of_its_own_session(gw, service, trainer):
    saved = trainer.save_weights_for_sampler().result()
    sampler = service.create_sampling_client(model_path=saved.path).result()
    sampler.sample([1, 2], num_samples=1).result()
    sent = json.loads(gw.calls("POST", r"/v1/sampling")[0].content)
    assert sent["session_id"] == trainer.session_id
    assert sent["adapter_version"] == int(saved.path.rsplit("rollout-", 1)[1])


def test_a_save_from_another_client_or_model_is_refused(service, trainer):
    saved = trainer.save_weights_for_sampler().result()
    with pytest.raises(ValueError, match="trained on"):
        service.create_sampling_client(
            model_path=saved.path, base_model="Qwen/Qwen3.5-4B"
        )
    with pytest.raises(tinker.NotSupportedError, match="open training sessions"):
        service.create_sampling_client(
            model_path="mc://someone-else-m0/adapters/rollout-3"
        )


def test_a_save_of_a_closed_session_is_refused(gw, service, trainer):
    saved = trainer.save_weights_for_sampler().result()
    service._close_session(trainer.session_id)
    with pytest.raises(tinker.NotSupportedError, match="open training sessions"):
        service.create_sampling_client(model_path=saved.path)


def test_capabilities_are_one_request_and_a_done_future(gw, service):
    future = service.create_rest_client().get_server_capabilities()
    assert future.done() and future.result(timeout=0).supported_models
    assert future.result().supported_models
    assert len(gw.calls("GET", r"/v1/base_models")) == 1


def test_a_rest_client_made_on_its_own_as_the_cookbook_does(gw, monkeypatch):
    # lr_calibration builds `tinker.RestClient()` itself, under compat.install().
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_API_KEY", "test-key")
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_BASE_URL", "http://gw.test")
    from macrocosmos.post_training import rest_client

    gateway = rest_client.Gateway  # the class RestClient builds
    real = gateway.__init__

    def on_the_fake(self, *args, **kw):
        real(self, *args, transport=gw.transport, **kw)

    monkeypatch.setattr(gateway, "__init__", on_the_fake)
    rest = tinker.RestClient()
    try:
        models = rest.get_server_capabilities().result().supported_models
    finally:
        rest.close()
    assert "Qwen/Qwen3.5-4B" in [m.model_name for m in models]
