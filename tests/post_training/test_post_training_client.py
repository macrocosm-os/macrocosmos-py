import asyncio
import json
import time

import httpx
import pytest

from macrocosmos import post_training
from macrocosmos.post_training import types
from macrocosmos.post_training.errors import NotSupportedError, PostTrainingError

from .helpers import MODEL, client, datum


@pytest.fixture
def service(gw):
    with client(gw, max_request_bytes=15 * 1024) as service:  # small: batches split
        yield service


def body(request):
    return json.loads(request.content)


def test_create_opens_a_session_then_builds_the_model(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL, rank=16).result()

    [opened] = gw.calls("POST", r"/v1/sessions")
    assert body(opened) == {
        "base_model": MODEL,
        "requirements": {"max_lora_rank": 16},
    }
    [created] = gw.calls("POST", r"/v1/sessions/.+/models")
    assert set(body(created)) == {"lora"}  # the session already has the base model
    assert body(created)["lora"]["rank"] == 16
    assert trainer.get_info().model_data.tokenizer_id == MODEL
    assert trainer.get_info().lora_rank == 16


def test_leaving_the_with_block_closes_every_session(gw):
    with post_training.PostTrainingClient(
        api_key="test-key", base_url="http://gw.test", transport=gw.transport
    ) as service:
        service.create_lora_training_client(base_model=MODEL).result()
        service.create_lora_training_client(base_model=MODEL).result()
    assert [s["state"] for s in gw.sessions.values()] == ["closed", "closed"]


def test_an_error_in_the_block_still_closes_and_propagates(gw):
    with pytest.raises(KeyboardInterrupt):
        with post_training.PostTrainingClient(
            api_key="test-key", base_url="http://gw.test", transport=gw.transport
        ) as service:
            service.create_lora_training_client(base_model=MODEL).result()
            raise KeyboardInterrupt
    assert all(s["state"] == "closed" for s in gw.sessions.values())


def test_seq_ids_count_up_from_one_and_never_repeat(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    trainer.forward_backward([datum(8)], loss_fn="importance_sampling")
    trainer.optim_step(types.AdamParams(learning_rate=1e-5))
    trainer.save_weights_for_sampler("final").result()
    ops = gw.calls(
        "POST",
        r"/v1/models/.+/(forward_backward|optim_step|save_weights_for_sampler)",
    )
    assert [body(r)["seq_id"] for r in ops] == [1, 2, 3]


def test_calls_can_be_queued_before_waiting(service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    fb = trainer.forward_backward([datum(8), datum(8)], loss_fn="importance_sampling")
    step = trainer.optim_step(types.AdamParams())
    assert step.result().metrics is not None and trainer._step == 1
    out = fb.result()
    assert len(out.loss_fn_outputs) == 2
    assert out.loss_fn_outputs[0]["logprobs"].tolist() == [-1.0] * 8


def test_a_big_batch_is_split_under_the_body_limit(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    data = [datum(300) for _ in range(12)]  # ~70 KB as JSON
    out = trainer.forward_backward(data, loss_fn="importance_sampling").result()

    sent = gw.calls("POST", r"/v1/models/.+/forward_backward")
    assert len(sent) > 1
    assert all(len(r.content) < 16 * 1024 for r in sent)
    assert len(out.loss_fn_outputs) == 12
    assert out.metrics["clip_frac:mean"] == pytest.approx(0.1)
    # optim_step reports every request as pending, so the trainer's count matches
    trainer.optim_step(types.AdamParams()).result()
    assert body(gw.calls("POST", r".+/optim_step")[0])["pending"] == len(sent)


def test_one_datum_over_the_limit_fails_before_sending(service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    with pytest.raises(post_training.PayloadTooLargeError) as e:
        trainer.forward_backward([datum(4000)], loss_fn="importance_sampling")
    assert "over the request limit of 15,360 bytes (max_request_bytes)" in str(e.value)
    assert "can't be split across requests" in str(e.value)


def test_optim_step_replays_the_step_after_a_trainer_restart(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    trainer.forward_backward([datum(8)], loss_fn="importance_sampling").result()
    gw.restart_trainer()
    result = trainer.optim_step(types.AdamParams()).result()

    assert result.metrics is not None
    assert gw.trainer[trainer.model_id]["step"] == 1
    assert len(gw.calls("POST", r".+/forward_backward")) == 2  # sent again
    assert len(gw.calls("POST", r".+/optim_step")) == 2


def test_sampling_returns_tokens_and_logprobs(service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = trainer.save_weights_and_get_sampling_client().result()
    assert sampler.model_path.startswith("mc://")
    params = types.SamplingParams(max_tokens=16, temperature=1.0, stop="\n")
    response = sampler.sample(
        types.ModelInput.from_ints([1, 2, 3]), num_samples=4, sampling_params=params
    ).result()
    assert len(response.sequences) == 4
    assert all(len(s.logprobs) == len(s.tokens) for s in response.sequences)


def test_max_context_length_is_sent_with_the_prompt(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = trainer.save_weights_and_get_sampling_client().result()
    params = types.SamplingParams(max_context_length=5)
    response = sampler.sample([1, 2, 3], num_samples=4, sampling_params=params).result()
    [call] = gw.calls("POST", r"/v1/sampling")
    [prompt] = json.loads(call.content)["prompts"]
    assert prompt["max_context_length"] == 5 and "max_tokens" not in prompt
    # The completion gets what the context leaves after the 3-token prompt.
    assert all(len(s.tokens) <= 2 for s in response.sequences)


@pytest.mark.parametrize("context", [2, 3])
def test_a_context_with_no_room_is_refused_before_it_is_sent(gw, service, context):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = trainer.save_weights_and_get_sampling_client().result()
    params = types.SamplingParams(max_context_length=context)
    with pytest.raises(ValueError, match="no room"):
        sampler.sample([1, 2, 3], sampling_params=params)
    assert gw.calls("POST", r"/v1/sampling") == []


def test_a_gateway_without_max_context_length_says_so(gw, service):
    gw.takes_context_length = False
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = trainer.save_weights_and_get_sampling_client().result()
    params = types.SamplingParams(max_context_length=8)
    with pytest.raises(NotSupportedError, match="max_context_length"):
        sampler.sample([1, 2, 3], sampling_params=params).result()
    # Without the field, the same gateway samples as before.
    sampler.sample(
        [1, 2, 3], sampling_params=types.SamplingParams(max_tokens=4)
    ).result()


def test_a_newer_gateways_context_refusal_is_not_read_as_an_older_gateway():
    from macrocosmos.post_training.errors import UnprocessableEntityError
    from macrocosmos.post_training.sampling_client import _unsupported_field

    detail = "prompts[0].max_context_length 40000 is longer than m serves: 32768"
    error = UnprocessableEntityError(detail, status_code=422, body={"detail": detail})
    assert _unsupported_field(error) is error


def test_the_fake_gateway_refuses_a_context_with_no_room(gw):
    prompt = {"prompt_tokens": [1, 2, 3], "max_context_length": 3}
    request = httpx.Request(
        "POST",
        "http://gw.test/v1/sampling",
        json={"session_id": "s", "prompts": [prompt]},
        headers={"x-api-key": gw.api_key},
    )
    response = gw.transport.handle_request(request)
    assert response.status_code == 422
    assert "no room" in response.json()["detail"]


@pytest.mark.parametrize("status", [204, 405])  # 405: a gateway without the route
def test_a_result_that_arrived_is_released_on_the_gateway(gw, service, status):
    gw.release_status = status
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    trainer.forward_backward([datum(8)], loss_fn="importance_sampling").result()
    sampler = trainer.save_weights_and_get_sampling_client().result()
    prompt = types.ModelInput.from_ints([1, 2, 3])
    params = types.SamplingParams(max_tokens=4)
    assert sampler.sample(prompt, num_samples=1, sampling_params=params).result()

    want = sorted(  # every result read, once each, whatever the gateway answers
        f"/v1/{'sampling' if 'results' in job else 'training'}/{handle}"
        for handle, job in gw.jobs.items()
    )
    deadline = time.monotonic() + 5  # they are sent in the background
    while len(gw.released) < len(want) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sorted(gw.released) == want


def test_futures_can_be_awaited(service):
    async def main():
        trainer = await service.create_lora_training_client(base_model=MODEL)
        out = await trainer.forward_backward([datum(4)], loss_fn="importance_sampling")
        return out

    assert len(asyncio.run(main()).loss_fn_outputs) == 1


def test_a_slow_job_times_out_and_can_be_waited_on_again(gw, service):
    gw.polls_until_done = 10**9
    future = service.create_lora_training_client(base_model=MODEL)
    with pytest.raises(post_training.APITimeoutError):
        future.result(timeout=0.5)
    gw.polls_until_done = 0
    assert future.result().model_id.endswith("-m0")


@pytest.mark.parametrize(
    "call, error",
    [
        (
            lambda s: s.create_lora_training_client(base_model="nope/nope"),
            post_training.UnprocessableEntityError,
        ),
        (
            lambda s: post_training.PostTrainingClient(
                api_key="wrong-key",
                base_url="http://gw.test",
                transport=s._gw._http._transport,
            ).create_lora_training_client(base_model=MODEL),
            post_training.AuthenticationError,
        ),
    ],
)
def test_gateway_errors_are_typed(service, call, error):
    with pytest.raises(error):
        call(service)


def test_a_closed_session_is_a_conflict(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    gw.sessions[trainer.session_id]["state"] = "closed"
    with pytest.raises(post_training.ConflictError, match="closed"):
        trainer.forward_backward([datum(4)], loss_fn="importance_sampling")


def test_no_api_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("MACROCOSMOS_POST_TRAINING_API_KEY", raising=False)
    with pytest.raises(
        post_training.AuthenticationError, match="MACROCOSMOS_POST_TRAINING_API_KEY"
    ):
        post_training.PostTrainingClient()


def test_the_top_level_name_and_tinkers_name_are_the_same_client():
    import macrocosmos as mc

    assert (
        mc.PostTrainingClient
        is post_training.PostTrainingClient
        is post_training.ServiceClient
    )
    assert mc.post_training is post_training


def test_sessions_carry_only_what_the_user_chooses(gw, service):
    service.create_lora_training_client(
        base_model=MODEL, rank=8, max_output_tokens=512
    ).result()
    [opened] = gw.calls("POST", r"/v1/sessions")
    assert body(opened)["requirements"] == {
        "max_lora_rank": 8,
        "max_output_tokens": 512,
    }


def test_the_route_prefix_comes_from_the_environment(monkeypatch):
    import importlib

    from macrocosmos.post_training import _http

    assert _http.url_path("/sessions") == "/v1/sessions"
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_API_PREFIX", "/v2/")
    try:
        importlib.reload(_http)
        assert _http.url_path("/sessions") == "/v2/sessions"
    finally:
        monkeypatch.undo()
        importlib.reload(_http)
    assert _http.url_path("/base-models") == "/v1/base-models"


@pytest.fixture
def loaded(monkeypatch):
    """What `AutoTokenizer.from_pretrained` was called with; nothing is downloaded."""
    import transformers

    from macrocosmos.post_training import tokenizer

    calls = []
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda name, **kw: calls.append((name, kw)) or f"<tokenizer {name}>",
    )
    tokenizer.load_tokenizer.cache_clear()
    yield calls
    tokenizer.load_tokenizer.cache_clear()


def test_get_tokenizer_is_transformers_tokenizer_for_the_models_tokenizer_id(
    service, loaded
):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    assert trainer.get_tokenizer() == f"<tokenizer {MODEL}>"
    # The gateway's tokenizer_id, never running a repository's own code.
    assert loaded == [(MODEL, {"revision": None, "trust_remote_code": False})]


COPY = "macrocosm-os/Qwen3-4B-tokenizer"
PINNED = (COPY, {"revision": "3f9a1c0", "trust_remote_code": False})


def test_a_trainer_and_its_samplers_load_the_repo_and_revision_model_info_names(
    gw, service, loaded
):
    gw.tokenizers[MODEL] = (COPY, "3f9a1c0")
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    data = trainer.get_info().model_data
    assert (data.tokenizer_id, data.tokenizer_revision) == (COPY, "3f9a1c0")
    # Staff change the row: this client keeps what its get_info() names.
    gw.tokenizers[MODEL] = (COPY, "other")
    sampler = trainer.save_weights_and_get_sampling_client().result()
    assert trainer.get_tokenizer() == sampler.get_tokenizer() == f"<tokenizer {COPY}>"
    assert loaded == [PINNED]  # once: the same repo and revision
    assert gw.calls("GET", r"/v1/base_models") == []


def test_a_base_models_sampler_asks_the_gateway_for_its_tokenizer_once(
    gw, service, loaded
):
    gw.tokenizers[MODEL] = (COPY, "3f9a1c0")
    sampler = service.create_sampling_client(base_model=MODEL)
    assert gw.calls("GET", r"/v1/base_models") == []  # not until it's needed
    assert sampler.get_tokenizer() == sampler.get_tokenizer() == f"<tokenizer {COPY}>"
    assert loaded == [PINNED]
    assert len(gw.calls("GET", r"/v1/base_models")) == 1


def test_a_tokenizer_the_gateway_doesnt_name_is_an_error_not_a_guess(
    gw, service, loaded
):
    gw.models.remove(MODEL)  # not in the list
    with pytest.raises(PostTrainingError, match=MODEL):
        service.create_sampling_client(base_model=MODEL).get_tokenizer()
    gw.models.append(MODEL)
    gw.tokenizers[MODEL] = (None, None)  # named, but empty
    with client(gw) as other:  # a new client: this one has read the list already
        with pytest.raises(PostTrainingError, match=MODEL):
            other.create_sampling_client(base_model=MODEL).get_tokenizer()
    assert loaded == []


def test_an_older_gateway_without_tokenizer_fields_loads_the_models_own_repo(
    gw, service, loaded
):
    """A gateway from before per-model tokenizers names none: the model's own
    repo, as before, so the SDK and the gateway can be released in either order."""
    gw.names_tokenizers = False
    assert service.create_sampling_client(base_model=MODEL).get_tokenizer() == (
        f"<tokenizer {MODEL}>"
    )
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    assert trainer.get_tokenizer() == f"<tokenizer {MODEL}>"
    assert loaded == [(MODEL, {"revision": None, "trust_remote_code": False})]


def test_samplers_of_one_client_read_the_base_models_once(gw, service, loaded):
    gw.tokenizers[MODEL] = (COPY, "3f9a1c0")
    for _ in range(3):  # a sampler per step
        assert service.create_sampling_client(base_model=MODEL).get_tokenizer() == (
            f"<tokenizer {COPY}>"
        )
    assert len(gw.calls("GET", r"/v1/base_models")) == 1


def test_the_url_defaults_to_the_macrocosmos_gateway(monkeypatch):
    monkeypatch.delenv("MACROCOSMOS_POST_TRAINING_BASE_URL", raising=False)
    client = post_training.PostTrainingClient(api_key="test-key")
    assert (
        client._gw.base_url == "https://iota-post-training-gateway.api.macrocosmos.ai"
    )
    client.close()
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_BASE_URL", "http://other.test/")
    client = post_training.PostTrainingClient(api_key="test-key")
    assert client._gw.base_url == "http://other.test"
    client.close()
