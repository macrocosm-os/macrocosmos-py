"""Failure paths: what happens when a request, the trainer or the caller misbehaves."""

import asyncio
import gc
import json
import math
import time

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import types
from macrocosmos.post_training import service_client as service_module
from macrocosmos.post_training.futures import APIFuture

from .helpers import MODEL

pytestmark = pytest.mark.usefixtures("no_backoff")


def client(gw):
    return post_training.PostTrainingClient(
        api_key="test-key",
        base_url="http://gw.test",
        transport=gw.transport,
        max_request_bytes=15 * 1024,
    )


def datum(n=8):
    tokens = list(range(1, n + 1))
    return types.Datum(
        types.ModelInput.from_ints(tokens),
        {"target_tokens": tokens, "logprobs": [-0.5] * n, "advantages": [0.5] * n},
    )


def test_sessions_close_at_exit_even_if_only_the_training_client_was_kept(gw):
    trainer = client(gw).create_lora_training_client(base_model=MODEL).result()
    gc.collect()  # the ServiceClient itself is gone
    service_module._close_open_clients()  # what atexit runs
    assert gw.sessions[trainer.session_id]["state"] == "closed"


def test_an_optim_step_that_fails_to_send_can_be_sent_again(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        trainer.forward_backward([datum()], "importance_sampling").result()
        gw.fail_next(500)
        with pytest.raises(post_training.InternalServerError):
            trainer.optim_step(types.AdamParams())
        trainer.optim_step(types.AdamParams()).result()
        assert gw.trainer[trainer.model_id]["step"] == 1
        sent = [json.loads(r.content) for r in gw.calls("POST", r".+/optim_step")]
        assert [(b["at_step"], b["pending"]) for b in sent] == [(0, 1), (0, 1)]


def test_a_split_batch_that_fails_halfway_is_reconciled_by_the_next_step(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        big = [datum(300) for _ in range(6)]  # two requests
        gw.fail_next(None, 500)  # the first request lands, the second doesn't
        with pytest.raises(post_training.InternalServerError):
            trainer.forward_backward(big, "importance_sampling")
        # The call failed, so none of it is part of the step, as on Tinker. The
        # trainer holds its first request: the step's count makes it drop that.
        trainer.optim_step(types.AdamParams()).result()
        assert gw.trainer[trainer.model_id]["step"] == 1
        assert len(gw.calls("POST", r".+/forward_backward")) == 2  # nothing resent


def test_a_replay_interrupted_by_a_timeout_resumes_without_resending_twice(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        trainer.forward_backward([datum()], "importance_sampling").result()
        gw.restart_trainer()
        gw.hold.add("forward_backward")  # the resent data is slow
        step = trainer.optim_step(types.AdamParams())
        with pytest.raises(post_training.APITimeoutError):
            step.result(timeout=0.3)
        gw.release()
        step.result()
        assert gw.trainer[trainer.model_id]["step"] == 1
        assert (
            len(gw.calls("POST", r".+/forward_backward")) == 2
        )  # original + one resend
        assert len(gw.calls("POST", r".+/optim_step")) == 2


def test_ctrl_c_while_waiting_is_not_remembered_by_the_future():
    calls = []

    def resolve(_timeout):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return "ok"

    future = APIFuture(resolve)
    with pytest.raises(KeyboardInterrupt):
        future.result()
    assert not future.done() and future.result() == "ok"


def test_a_failed_create_job_releases_its_session(gw):
    with client(gw) as service:
        future = service.create_lora_training_client(base_model=MODEL)
        [(handle, job)] = [(h, j) for h, j in gw.jobs.items() if h.endswith(".0")]
        job.update(state="failed", error="no trainer could load the model")
        with pytest.raises(
            post_training.RequestFailedError, match="could not load|no trainer"
        ):
            future.result()
        [session] = gw.sessions.values()
        assert session["state"] == "closed"


def test_a_sampler_from_a_save_asks_for_that_adapter_version(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        old = trainer.save_weights_and_get_sampling_client().result()
        trainer.forward_backward([datum()], "importance_sampling")
        trainer.optim_step(types.AdamParams()).result()
        response = old.sample([1, 2], num_samples=2).result()
    save_number = int(old.model_path.rsplit("rollout-", 1)[1])
    sent = json.loads(gw.calls("POST", r"/v1/sampling")[0].content)
    assert sent["adapter_version"] == save_number
    assert response.policy_version == save_number


def test_a_sampler_saves_unnamed_so_samplers_can_find_it(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        sampler = trainer.save_weights_and_get_sampling_client(name="final").result()
        assert "/adapters/rollout-" in sampler.model_path
        named = trainer.save_weights_for_sampler("final").result()
        # As the cookbook's periodic checkpoints do: sampled through an unnamed
        # save of the same weights.
        from_named = trainer.create_sampling_client(named.path)
        assert "/adapters/rollout-" in from_named.model_path
        trainer.forward_backward([datum()], "importance_sampling")
        trainer.optim_step(types.AdamParams()).result()
        with pytest.raises(
            post_training.NotSupportedError, match="weights have changed"
        ):
            trainer.create_sampling_client(named.path)


def test_a_sampler_never_returns_samples_from_another_save(gw, monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    gw.pin_adapters = False  # the fake answers with the session's newest save
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        old = trainer.save_weights_and_get_sampling_client().result()
        for _ in range(3):
            trainer.forward_backward([datum()], "importance_sampling")
            trainer.optim_step(types.AdamParams()).result()
        trainer.save_weights_for_sampler().result()
        with pytest.raises(post_training.RequestFailedError, match="answered"):
            old.sample([1, 2], num_samples=2).result()
        # Not sent again: the newer save would answer again.
        assert len(gw.calls("POST", r".+/sampling")) == 1


def test_prompt_logprobs_come_back_one_per_prompt_token(gw):
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        for call in (
            lambda: sampler.sample(
                [1, 2, 3], num_samples=1, include_prompt_logprobs=True
            ),
            lambda: sampler.sample(
                [1, 2, 3], 1, types.SamplingParams(), True
            ),  # positional
        ):
            assert call().result().prompt_logprobs == [None, -0.25, -0.25]
        assert all(
            body["prompts"][0]["prompt_logprobs"] is True
            for body in (
                json.loads(r.content) for r in gw.calls("POST", r".+/sampling")
            )
        )
        assert sampler.sample([1, 2], num_samples=1).result().prompt_logprobs is None


def test_the_other_prompt_logprob_options_are_refused_rather_than_silently_dropped(gw):
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        with pytest.raises(
            post_training.NotSupportedError, match="topk_prompt_logprobs"
        ):
            sampler.sample([1, 2], num_samples=1, topk_prompt_logprobs=5)


def test_compute_logprobs_scores_the_prompt_with_one_sampled_token(gw):
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        assert sampler.compute_logprobs([5, 6, 7, 8]).result() == [
            None,
            -0.25,
            -0.25,
            -0.25,
        ]
        assert asyncio.run(sampler.compute_logprobs_async([5, 6])) == [None, -0.25]
        sent = json.loads(gw.calls("POST", r".+/sampling")[-1].content)["prompts"][0]
        assert (sent["max_tokens"], sent["prompt_logprobs"]) == (1, True)


def test_a_gateway_without_prompt_logprobs_says_it_isnt_supported(gw, monkeypatch):
    from . import fake_gateway

    # A gateway before iota-post-training#285 refuses the field with a 422.
    monkeypatch.setattr(
        fake_gateway,
        "SAMPLE_PROMPT_FIELDS",
        fake_gateway.SAMPLE_PROMPT_FIELDS - {"prompt_logprobs"},
    )
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        with pytest.raises(post_training.NotSupportedError, match="newer gateway"):
            sampler.compute_logprobs([5, 6, 7]).result()
        with pytest.raises(post_training.NotSupportedError, match="newer gateway"):
            sampler.sample([1, 2], 1, include_prompt_logprobs=True).result()
        assert sampler.sample([1, 2], num_samples=1).result().prompt_logprobs is None


def test_a_newer_gateways_own_prompt_logprobs_refusal_is_not_a_missing_feature():
    """iota-post-training#335 refuses prompt_logprobs for a prompt with images: a
    gateway that knows the field, so its 422 passes through as it is."""
    from macrocosmos.post_training.errors import error_for_status
    from macrocosmos.post_training.sampling_client import _unsupported_field

    msg = "Value error, prompt_logprobs are not served for a prompt with images"
    body = {
        "detail": [{"type": "value_error", "loc": ["body", "prompts", 0], "msg": msg}]
    }
    refused = error_for_status(422, f"POST /v1/sampling: 422 {body['detail']}", body)
    assert _unsupported_field(refused) is refused
    assert "not served for a prompt with images" in str(refused)


def test_compute_logprobs_keeps_only_the_last_n_as_tinker_does(gw):
    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        last_two = sampler.compute_logprobs([5, 6, 7, 8], prompt_logprobs_last_n=2)
        assert last_two.result() == [None, None, -0.25, -0.25]
        assert asyncio.run(
            sampler.compute_logprobs_async([5, 6, 7], prompt_logprobs_last_n=1)
        ) == [None, None, -0.25]
        sent = len(gw.calls("POST", r".+/sampling"))
        for bad in (0, 4):  # 1 to len(prompt) - 1, as on Tinker
            with pytest.raises(ValueError, match="prompt_logprobs_last_n"):
                sampler.compute_logprobs([5, 6, 7, 8], prompt_logprobs_last_n=bad)
        assert len(gw.calls("POST", r".+/sampling")) == sent  # refused before sending


def test_awaiting_compute_logprobs_waits_like_a_sample(gw):
    from macrocosmos.post_training import sampling_client

    with client(gw) as service:
        sampler = service.create_sampling_client(base_model=MODEL)
        future = sampler.compute_logprobs([5, 6, 7])
        assert isinstance(future, sampling_client._SampleFuture)

        async def wait():
            return await future

        assert asyncio.run(wait()) == [None, -0.25, -0.25]


def test_create_sampling_client_takes_tinkers_argument_order(gw):
    with client(gw) as service:
        sampler = service.create_sampling_client(None, MODEL)
        assert sampler.base_model == MODEL


def test_a_closed_client_says_so(gw):
    service = client(gw)
    service.create_sampling_client(base_model=MODEL)
    service.close()
    with pytest.raises(post_training.PostTrainingError, match="closed"):
        service.create_sampling_client(base_model=MODEL)


def test_nan_is_refused_before_it_becomes_invalid_json(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        bad = types.Datum(
            types.ModelInput.from_ints([1, 2]),
            {"target_tokens": [2, 3], "advantages": [math.nan, 0.0]},
        )
        with pytest.raises(ValueError, match="NaN"):
            trainer.forward_backward([bad], "importance_sampling")


def test_dict_datums_with_numpy_like_values_are_converted():
    class Arr:  # stands in for a numpy array: has tolist()
        def __init__(self, v):
            self.v = v

        def tolist(self):
            return self.v

    wire = types.datum_to_wire(
        {
            "tokens": Arr([1, 2]),
            "inputs": {"target_tokens": Arr([2, 3]), "mask": [1, 1]},
        }
    )
    assert wire == {"tokens": [1, 2], "inputs": {"target_tokens": [2, 3]}}


def test_a_future_recovers_after_transient_gateway_errors(gw):
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward([datum()], "importance_sampling")
        gw.fail_next(*[503] * 12)  # every retry of the first polls fails
        # The job was taken: the wait reads it again through the failed polls.
        assert len(future.result().loss_fn_outputs) == 1


def test_finished_steps_are_freed(gw):
    import weakref

    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        trainer.forward_backward([datum()], "importance_sampling")
        first = weakref.ref(trainer.optim_step(types.AdamParams()))
        for _ in range(3):
            trainer.forward_backward([datum()], "importance_sampling")
            trainer.optim_step(types.AdamParams()).result()
        gc.collect()
        assert first() is None  # nothing keeps the first step (or its data) alive


def test_a_tokenizers_batch_encoding_is_read_as_its_ids():
    # transformers 5: apply_chat_template(tokenize=True) returns a BatchEncoding, not a
    # list. A UserDict, like BatchEncoding: ids, an attention mask, maybe a batch of one.
    from collections import UserDict

    flat = UserDict(input_ids=[5, 6, 7], attention_mask=[1, 1, 1])
    batched = UserDict(input_ids=[[5, 6, 7]], attention_mask=[[1, 1, 1]])
    for encoding in (flat, batched):
        assert types.ModelInput.from_ints(encoding).to_ints() == [5, 6, 7]
        assert types.to_ints(encoding) == [5, 6, 7]


def test_a_numpy_batch_encoding_is_one_prompt_or_refused():
    # apply_chat_template(..., return_tensors="np"): ids are an array, one row per chat.
    from collections import UserDict

    import numpy as np

    one = UserDict(input_ids=np.array([[5, 6, 7]]), attention_mask=np.ones((1, 3)))
    assert types.ModelInput.from_ints(one).to_ints() == [5, 6, 7]
    assert types.to_ints(one) == [5, 6, 7]
    two = UserDict(input_ids=np.array([[5, 6, 7], [8, 9, 10]]))
    for read in (types.ModelInput.from_ints, types.to_ints):
        with pytest.raises(ValueError, match="batch of 2 prompts"):
            read(two)
    with pytest.raises(ValueError, match="batch of 2 prompts"):
        types.to_ints(np.array([[5, 6], [7, 8]]))  # never run together as one


def test_a_batch_of_two_chats_is_refused_before_sampling(gw, service):
    from collections import UserDict

    import numpy as np

    sampler = service.create_sampling_client(base_model=MODEL)

    two = UserDict(input_ids=np.array([[5, 6, 7], [8, 9, 10]]))
    sent = len(gw.calls("POST", r"/v1/sampling"))
    with pytest.raises(ValueError, match="batch of 2 prompts"):
        sampler.sample(two, num_samples=1)
    assert len(gw.calls("POST", r"/v1/sampling")) == sent
