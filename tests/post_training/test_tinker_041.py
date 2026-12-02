"""Tinker 0.41's calling conventions, as the cookbook uses them, on our client."""

import asyncio
import json
import time
import warnings

import httpx
import pytest

from macrocosmos import post_training as tinker
from macrocosmos.post_training import _http

from .fake_gateway import FakeGateway
from .test_post_training_client import datum

MODEL = "Qwen/Qwen3-4B"


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)


@pytest.fixture
def gw():
    return FakeGateway()


@pytest.fixture
def service(gw):
    with tinker.ServiceClient(
        api_key="test-key", base_url="http://gw.test", transport=gw.transport
    ) as client:
        yield client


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


def test_get_server_capabilities_says_it_is_not_supported(service):
    with pytest.raises(tinker.NotSupportedError, match="base_model="):
        service.get_server_capabilities()


# --- optimizers other than Adam are refused, not ignored ----------------------------


class _Dimuon:
    type = "dimuon"
    learning_rate = 1e-3


class _AdamW:
    type = "adamw"


def test_a_dimuon_optimizer_is_refused_before_a_session_opens(gw, service):
    with pytest.raises(tinker.NotSupportedError, match="only Adam"):
        service.create_lora_training_client(base_model=MODEL, optimizer=_Dimuon())
    assert gw.calls("POST", r"/v1/sessions") == []


def test_adam_is_accepted_as_the_optimizer(service):
    trainer = service.create_lora_training_client(
        base_model=MODEL, optimizer=_AdamW(), user_metadata={"run": "x"}
    ).result()
    assert trainer.model_id


def test_dimuon_params_are_refused_by_optim_step(trainer):
    with pytest.raises(tinker.NotSupportedError, match="only Adam"):
        trainer.optim_step(_Dimuon())


# --- the gateway turning a request away (429, 503) ----------------------------------


def test_a_turned_away_sampling_call_is_sent_again(gw, service):
    sampler = service.create_sampling_client(base_model=MODEL)
    service._gw.max_request_bytes  # noqa: B018 - read the limits before the failure
    gw.fail_next(429, 503)
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    assert len(gw.calls("POST", r"/v1/sampling")) == 3


def test_a_turned_away_session_open_is_sent_again_without_leaking(gw, service):
    gw.fail_next(429)
    service.create_lora_training_client(base_model=MODEL).result()
    assert len(gw.calls("POST", r"/v1/sessions")) == 2
    assert len(gw.sessions) == 1


def test_retry_after_is_honoured_and_capped():
    request = httpx.Request("POST", "http://gw.test/v1/sampling")
    assert (
        _http._retry_after(
            httpx.Response(429, headers={"retry-after": "2"}, request=request)
        )
        == 2.0
    )
    assert (
        _http._retry_after(
            httpx.Response(429, headers={"retry-after": "999"}, request=request)
        )
        == 30.0
    )
    assert _http._retry_after(httpx.Response(429, request=request)) is None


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
            model_path=saved.path, base_model="Qwen/Qwen3-8B"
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


def test_a_training_step_still_works_after_these_changes(trainer):
    trainer.forward_backward([datum(8)], "importance_sampling")
    assert trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result().step == 1
