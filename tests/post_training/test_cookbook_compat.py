"""What the Tinker cookbook reads from responses and types, on our client."""

import dataclasses
import json
import math
import threading
import time

import pytest

from macrocosmos import post_training as tinker
from macrocosmos.post_training import types
from macrocosmos.post_training.sampling_client import SAMPLE_BUSY_RETRIES

from .helpers import MODEL, client, datum

pytestmark = pytest.mark.usefixtures("no_backoff")


@pytest.fixture
def trainer(gw):
    with tinker.ServiceClient(
        api_key="test-key", base_url="http://gw.test", transport=gw.transport
    ) as service:
        yield service.create_lora_training_client(base_model=MODEL).result()


def test_a_text_chunk_keeps_its_tokens_when_the_caller_reuses_the_list():
    # The cookbook's rl/data_processing builds a chunk, then clears its buffer.
    buffer = [1, 2, 3]
    chunk = types.EncodedTextChunk(tokens=buffer)
    buffer.clear()
    assert chunk.tokens == [1, 2, 3]
    assert types.ModelInput(chunks=[chunk]).length == 3


def test_image_chunks_exist_by_name_and_say_they_are_not_supported():
    assert tinker.types.ImageChunk is tinker.ImageChunk
    for cls in (types.ImageChunk, types.ImageAssetPointerChunk):
        with pytest.raises(tinker.NotSupportedError, match="text inputs only"):
            cls(data=b"", format="png")


def test_a_sample_reports_its_prompt_cache_hits(gw, trainer):
    gw.cached_tokens = 2
    sampler = trainer.save_weights_and_get_sampling_client().result()
    response = sampler.sample([1, 2, 3], num_samples=2).result()
    assert response.prompt_cache_hit_tokens == 2
    assert response.prompt_logprobs is None


def sft_datum(n_tokens: int) -> types.Datum:
    tokens = list(range(1, n_tokens + 1))
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": types.TensorData(tokens, "int64"),
            "weights": types.TensorData([0.0] + [1.0] * (n_tokens - 2) + [0.5]),
        },
    )


def test_cross_entropy_outputs_as_on_tinker(trainer):
    data = [sft_datum(6), sft_datum(4)]
    out = trainer.forward_backward(data, "cross_entropy").result()
    assert out.loss_fn_output_type == "CrossEntropyLossReturn"
    for d, o in zip(data, out.loss_fn_outputs):
        weights = d.loss_fn_inputs["weights"].tolist()
        expected = [-lp * w for lp, w in zip(o["logprobs"].tolist(), weights)]
        assert o["elementwise_loss"].tolist() == pytest.approx(expected)


def test_rl_losses_have_tinkers_output_type_and_no_elementwise_loss(trainer):
    out = trainer.forward_backward([datum(5)], "importance_sampling").result()
    assert out.loss_fn_output_type == "TorchLossReturn"
    assert "elementwise_loss" not in out.loss_fn_outputs[0]


def test_optim_step_reports_the_grad_norm_under_tinkers_name_too(trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    metrics = trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result().metrics
    assert metrics["unclipped_grad_l2:mean"] == metrics["grad_norm:mean"] == 0.42


BAD = 999  # a token the fake trainer turns down


def bad_datum(n_tokens: int) -> types.Datum:
    return types.Datum(
        model_input=types.ModelInput.from_ints([BAD] * n_tokens),
        loss_fn_inputs=sft_datum(n_tokens).loss_fn_inputs,
    )


@pytest.fixture
def picky(gw):
    """The fake trainer turns down any request holding the BAD token."""
    gw.reject = lambda body: any(BAD in d["tokens"] for d in body["data"])
    return gw


@pytest.mark.parametrize("loss", ["dro", "gspo", "stable_reinforce", "nonsense"])
def test_a_loss_the_trainer_lacks_is_refused_before_anything_is_sent(gw, trainer, loss):
    with pytest.raises(tinker.NotSupportedError, match="not supported yet"):
        trainer.forward_backward([datum(5)], loss)
    assert gw.calls("POST", r".*/forward_backward") == []


def test_a_step_still_applies_after_the_trainer_turns_a_call_down(picky, trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy").result()
    with pytest.raises(tinker.RequestFailedError, match="turned this request down"):
        trainer.forward_backward([bad_datum(5)], "cross_entropy").result()
    trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert trainer._step == 1
    sent = json.loads(picky.calls("POST", r".*/optim_step")[-1].content)
    assert sent["pending"] == 1  # the turned-down call isn't counted


def test_a_turned_down_call_nobody_waited_for_is_left_out_of_a_replay(picky, trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    trainer.forward_backward([bad_datum(5)], "cross_entropy")  # its future isn't read
    trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert trainer._step == 1
    sent = [json.loads(r.content) for r in picky.calls("POST", r".*/forward_backward")]
    # Only the good one is resent.
    assert [BAD in r["data"][0]["tokens"] for r in sent] == [False, True, False]


def test_a_long_wait_for_samples_is_mentioned_once(gw, trainer, monkeypatch, caplog):
    from macrocosmos.post_training import sampling_client

    monkeypatch.setattr(sampling_client, "SLOW_SAMPLE_NOTICE_S", 0.0)
    gw.polls_until_done = 3
    sampler = trainer.save_weights_and_get_sampling_client().result()
    with caplog.at_level("WARNING", logger="macrocosmos.post_training.sampling_client"):
        sampler.sample([1, 2, 3], num_samples=1).result()
        sampler.sample([1, 2, 3], num_samples=1).result()
    notices = [r for r in caplog.records if "sampler GPU" in r.getMessage()]
    assert len(notices) == 1


def test_a_quick_sample_says_nothing(gw, trainer, caplog):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    with caplog.at_level("WARNING"):
        sampler.sample([1, 2, 3], num_samples=1).result()
    assert not [r for r in caplog.records if "sampler GPU" in r.getMessage()]


def test_a_split_call_with_a_rejected_part_leaves_none_of_it_in_the_step(gw):
    # Room for one of the two datums per request.
    with client(gw, max_request_bytes=850) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        gw.reject = lambda body: any(BAD in d["tokens"] for d in body["data"])
        with pytest.raises(tinker.RequestFailedError):
            trainer.forward_backward(
                [sft_datum(40), bad_datum(40)], "cross_entropy"
            ).result()
        sent = gw.calls("POST", r".*/forward_backward")
        assert len(sent) == 2  # split in two, and the trainer took the first part
        trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
        assert gw.trainer[trainer.model_id]["step"] == 1
        # Part of the failed call may be on the trainer (here: its first request),
        # so the step's count is one it can't hold (0 live + 2 + 1): the trainer
        # drops the step's data, and nothing of the failed call is resent.
        steps = [json.loads(r.content) for r in gw.calls("POST", r".*/optim_step")]
        assert [s["pending"] for s in steps] == [3, 0]
        assert len(gw.calls("POST", r".*/forward_backward")) == 2


def test_a_wait_too_short_for_a_sample_retry_times_out_and_can_carry_on(
    gw, trainer, monkeypatch
):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]
    future = sampler.sample([1, 2, 3], num_samples=1)
    with pytest.raises(tinker.APITimeoutError, match="wait again"):
        future.result(timeout=0.5)  # less than the 1 s before the retry
    assert len(future.result().sequences) == 1  # the retry still happens


def test_split_means_are_weighted_by_trained_tokens():
    from macrocosmos.post_training import training_client

    out = training_client._merge(
        [
            {"metrics": {"logprob:mean": -1.0, "weight:sum": 30.0}},
            {"metrics": {"logprob:mean": -4.0, "weight:sum": 10.0}},
        ],
        batches=[[{}], [{}, {}, {}]],
        loss_fn="importance_sampling",
    )
    assert out.metrics["logprob:mean"] == pytest.approx(-1.75)  # (30*-1 + 10*-4)/40
    assert out.metrics["weight:sum"] == 40.0


def test_a_step_nobody_waits_on_still_settles_and_lets_go_of_its_data(trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    step = trainer.optim_step(tinker.AdamParams(learning_rate=1e-4))
    deadline = time.monotonic() + 5
    while not step.done() and time.monotonic() < deadline:
        threading.Event().wait(0.01)  # real time: no_backoff stubs time.sleep
    assert step.done() and step._resolve is None  # settled, its closure released


def test_futures_nobody_kept_keep_no_results(gw):
    import gc

    # Room for one request at a time: each new one waits for the one before.
    with client(gw, max_inflight_bytes=1) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        for _ in range(5):
            trainer.forward_backward([sft_datum(5)], "cross_entropy")  # not kept
        gc.collect()
        # The step still holds the calls, but no result is kept for them.
        assert all(slot.result is None for slot in trainer._slots.values())


def test_inflight_samplers_and_encrypted_exports_are_refused(trainer):
    with pytest.raises(tinker.NotSupportedError, match="kind='inflight'"):
        trainer.save_weights_and_get_sampling_client(kind="inflight")
    with pytest.raises(tinker.NotSupportedError, match="encrypted"):
        trainer.save_weights_external("x", age_encryption_recipients=["age1..."])


def test_a_download_without_a_checksum_writes_nothing(
    gw, trainer, tmp_path, monkeypatch
):
    from macrocosmos.post_training import download, rest_client

    saved = trainer.save_weights_for_sampler().result()
    real = rest_client.RestClient.get_external_weights_urls

    def without_sha256(self, tinker_path):
        response = real(self, tinker_path).result()
        return tinker.APIFuture.completed(dataclasses.replace(response, sha256={}))

    monkeypatch.setattr(
        rest_client.RestClient, "get_external_weights_urls", without_sha256
    )
    with client(gw) as service:
        with pytest.raises(tinker.PostTrainingError, match="no sha256"):
            download(saved.path, str(tmp_path / "out"), client=service)
    assert not (tmp_path / "out").exists()


def test_close_and_future_as_on_tinker(gw, trainer):
    saved = trainer.save_weights_for_sampler()
    assert saved.future() is saved.future()
    rest_path = saved.result().path
    with client(gw) as service:
        urls = service.create_rest_client().get_external_weights_urls(
            tinker_path=rest_path
        )
        assert urls.result().urls
        assert service.close("success", detail="done").result() is None


def test_optim_step_takes_exactly_one_of_its_two_params(trainer):
    # As on Tinker 0.41: both is a ValueError, neither a TypeError.
    with pytest.raises(ValueError, match="not both"):
        trainer.optim_step(
            tinker.DimuonParams(), adam_params=tinker.AdamParams(learning_rate=1e-4)
        )
    with pytest.raises(TypeError, match="needs"):
        trainer.optim_step()


def test_stop_empty_is_refused_rather_than_read_as_no_stop(trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    with pytest.raises(tinker.NotSupportedError, match="stop=\\[\\]"):
        sampler.sample([1, 2], 1, tinker.SamplingParams(max_tokens=4, stop=[]))


def test_a_retry_whose_sending_fails_ends_the_sample_without_paying_twice(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]
    # The send and the poll answer; the resend's POST is lost.
    gw.fail_next(None, None, 502)
    future = sampler.sample([1, 2, 3], num_samples=1)
    with pytest.raises(tinker.RequestFailedError, match="sending it again failed"):
        future.result()
    sent = len(gw.calls("POST", r".*/sampling"))
    with pytest.raises(tinker.RequestFailedError):
        future.result()  # waiting again doesn't send it again
    assert len(gw.calls("POST", r".*/sampling")) == sent


def test_402_is_a_billing_error(gw):
    with client(gw) as service:
        gw.fail_next(402)
        with pytest.raises(tinker.BillingError):
            service.create_lora_training_client(base_model=MODEL)


def test_a_null_metric_merges_as_nan():
    from macrocosmos.post_training import training_client

    out = training_client._merge(
        [
            {"metrics": {"loss:sum": None, "x:mean": 1.0}},
            {"metrics": {"loss:sum": 2.0}},
        ],
        batches=[[{}], [{}]],
        loss_fn="cross_entropy",
    )
    assert math.isnan(out.metrics["loss:sum"])


def test_a_call_turned_down_when_resent_doesnt_stop_the_step(
    picky, trainer, monkeypatch
):
    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    trainer.forward_backward([bad_datum(5)], "cross_entropy")  # not read
    monkeypatch.setattr(trainer, "_job_failed", lambda h: False)  # an inconclusive look
    picky.restart_trainer()  # the step is replayed, and the bad call resent
    trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert trainer._step == 1


def test_a_model_that_cant_be_read_releases_its_session(gw, monkeypatch):
    from macrocosmos.post_training import service_client

    def missing(_gw, _model_id):
        raise tinker.NotFoundError("model not found", status_code=404)

    monkeypatch.setattr(service_client, "fetch_model_info", missing)
    with client(gw) as service:
        with pytest.raises(tinker.NotFoundError):
            service.create_lora_training_client(base_model=MODEL).result()
        [session] = gw.sessions.values()
        assert session["state"] == "closed"


def test_signed_urls_are_kept_out_of_httpx_logs():
    import logging

    from macrocosmos.post_training import _http

    record = logging.LogRecord(
        "httpx",
        logging.INFO,
        "",
        0,
        'HTTP Request: %s %s "%s"',
        ("GET", "https://store.test/a?X-Amz-Signature=secret&x=1", "200 OK"),
        None,
    )
    _http._RedactSignedURLs().filter(record)
    assert "secret" not in record.getMessage()


def test_a_call_turned_down_when_resent_says_so_to_its_future(
    picky, trainer, monkeypatch
):
    good = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    flaky = trainer.forward_backward([sft_datum(6)], "cross_entropy")  # accepted once
    monkeypatch.setattr(trainer, "_job_failed", lambda h: False)
    picky.restart_trainer()
    # When the step resends it, the trainer turns it down.
    picky.reject = lambda body: len(body["data"][0]["tokens"]) == 6
    trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert trainer._step == 1
    assert good.result().loss_fn_outputs
    with pytest.raises(tinker.RequestFailedError):
        flaky.result()  # its gradients were dropped: no false success


def test_a_null_optimizer_metric_is_nan_and_nan_wins_min_and_max(trainer):
    from macrocosmos.post_training import training_client

    assert math.isnan(
        training_client._optim_metrics({"grad_norm:mean": None})["grad_norm:mean"]
    )
    for order in ([None, 3.0], [3.0, None]):
        out = training_client._merge(
            [{"metrics": {"x:max": v, "x:min": v}} for v in order],
            batches=[[{}], [{}]],
            loss_fn="cross_entropy",
        )
        assert math.isnan(out.metrics["x:max"]) and math.isnan(out.metrics["x:min"])


def test_future_ends_on_the_operations_own_timeout_but_rides_out_hiccups():
    calls = {"n": 0}

    def resolve(_timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise tinker.APIConnectionError("blip")  # a hiccup: asked again
        raise tinker.APITimeoutError("not finished after 1800s")  # its own timeout

    future = tinker.APIFuture(resolve)
    with pytest.raises(tinker.APITimeoutError):
        future.future().result(timeout=10)
    assert calls["n"] == 2


def test_a_client_whose_first_open_fails_isnt_kept_for_exit(gw):
    from macrocosmos.post_training import service_client

    service = tinker.ServiceClient(
        api_key="wrong", base_url="http://gw.test", transport=gw.transport
    )
    with pytest.raises(tinker.AuthenticationError):
        service.create_lora_training_client(base_model=MODEL)
    assert service not in service_client._OPEN_CLIENTS


def test_a_402_on_a_resent_sample_past_the_pause_stays_a_billing_error(gw, service):
    gw.client_config["billing_pause_max_s"] = 0  # the gateway turns the pause off
    # Opening reads the gateway's config: the limit is set before.
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]
    future = sampler.sample([1, 2, 3], num_samples=1)
    gw.fail_next(None, 402)
    with pytest.raises(tinker.BillingError):
        future.result()
    with pytest.raises(tinker.BillingError):
        future.result()  # stays ended: nothing sent again


def test_a_replay_that_turns_a_call_down_while_its_result_is_read_wins(
    trainer, monkeypatch
):
    future = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    call = trainer._unstepped[-1]
    real = trainer._with_logprobs

    def slow_download(result):  # the replay rejects it while this runs
        call.fail(partial=False, error=tinker.RequestFailedError("turned down"))
        return real(result)

    monkeypatch.setattr(trainer, "_with_logprobs", slow_download)
    with pytest.raises(tinker.RequestFailedError, match="turned down"):
        future.result()


def test_a_resent_sample_refused_with_429_ends_for_good(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]
    # The send and the poll answer; the resend is refused past its retries.
    gw.fail_next(None, None, *([429] * (SAMPLE_BUSY_RETRIES + 1)))
    future = sampler.sample([1, 2, 3], num_samples=1)
    with pytest.raises(tinker.RequestFailedError, match="sending it again failed"):
        future.result()
    sent = len(gw.calls("POST", r".*/sampling"))
    with pytest.raises(tinker.RequestFailedError):
        future.future().result(timeout=10)  # ends; doesn't loop or send again
    assert len(gw.calls("POST", r".*/sampling")) == sent


def test_future_stops_asking_again_after_its_patience(monkeypatch):
    from macrocosmos.post_training import futures

    monkeypatch.setattr(futures, "HICCUP_PATIENCE_S", 0.0)

    def resolve(_timeout):
        raise tinker.InternalServerError("busy", status_code=500)

    with pytest.raises(tinker.InternalServerError):
        tinker.APIFuture(resolve).future().result(timeout=10)


def test_an_api_key_with_a_line_break_is_refused_without_printing_it():
    secret = "sk-test-0123456789\n"
    with pytest.raises(tinker.PostTrainingError) as e:
        tinker.ServiceClient(
            api_key="sk-test-01234" + "\n56789", base_url="http://gw.test"
        )
    assert "sk-test" not in str(e.value) and secret.strip() not in str(e.value)


def test_signed_urls_are_kept_out_of_httpcore_debug_logs_and_reprs():
    import logging

    from macrocosmos.post_training import _http

    signed = "https://store.test/a?X-Amz-Credential=abc&X-Amz-Signature=secret"
    record = logging.LogRecord(
        "httpcore.http11",
        logging.DEBUG,
        "",
        0,
        f"receive_response_headers.complete return_value=[(b'Location', b'{signed}')]",
        (),
        None,
    )
    _http._RedactSignedURLs().filter(record)
    assert "secret" not in record.getMessage() and "abc" not in record.getMessage()
    assert any(
        _http._RedactSignedURLs.__name__ == type(f).__name__
        for f in logging.getLogger("httpcore.http11").filters
    )
    response = tinker.types.ExternalWeightsUrlsResponse(urls={"a.bin": signed})
    assert "secret" not in repr(response) and response.urls["a.bin"] == signed


def test_after_a_replay_a_calls_future_waits_on_the_resent_jobs(gw, trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    call = trainer._unstepped[-1]
    lost = list(call.handles)
    gw.restart_trainer()
    trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert call.handles and call.handles != lost  # the resent jobs, not the lost ones


def test_optim_step_takes_adam_as_a_dict_or_tinkers_config(gw, trainer):
    for params in (
        {"learning_rate": 1e-4, "type": "adam"},
        tinker.AdamOptimizerConfig(learning_rate=1e-4),
    ):
        trainer.forward_backward([sft_datum(5)], "cross_entropy")
        trainer.optim_step(params).result()
        sent = json.loads(gw.calls("POST", r".+/optim_step")[-1].content)["adam_params"]
        assert sent["learning_rate"] == 1e-4 and "type" not in sent


def test_short_waits_still_get_a_sample_retried(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]
    future = sampler.sample([1, 2, 3], num_samples=1)
    for _ in range(60):
        try:
            assert len(future.result(timeout=0.2).sequences) == 1
            break
        except tinker.APITimeoutError:
            threading.Event().wait(0.05)  # real time: the fixture stubs time.sleep
    else:
        pytest.fail("the retry never went out")
    assert len(gw.calls("POST", r".*/sampling")) == 2


def test_odd_replies_are_handled():
    import httpx

    import sys

    from macrocosmos.post_training import _http, rest_client, utils

    download = sys.modules["macrocosmos.post_training.download"]  # the module

    request = httpx.Request("GET", "http://gw.test/v1/x")
    assert (
        _http._retry_after(
            httpx.Response(429, headers={"retry-after": "nan"}, request=request)
        )
        is None
    )
    with pytest.raises(tinker.PostTrainingError, match="isn't JSON"):
        _http._decode(httpx.Response(200, text="<html>hi</html>", request=request))
    naive, aware = (
        rest_client._when("2026-12-02T10:00:00"),
        rest_client._when("2026-12-02T11:00:00Z"),
    )
    assert max(naive, aware) == aware  # comparable
    assert download._SAFE_NAME.fullmatch("adapter.bin\n") is None
    no_logprobs = tinker.SampleResponse(
        sequences=[tinker.SampledSequence(stop_reason="stop", tokens=[5])]
    )
    with pytest.raises(ValueError, match="logprobs"):
        utils.score(tinker.ModelInput.from_ints([1, 2]), no_logprobs, lambda _seq: 1.0)


def test_a_replay_replaces_a_result_cached_before_it(gw):
    # Room for one request at a time: sending the second fetches the first's result.
    with client(gw, max_inflight_bytes=1) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
        call = trainer._unstepped[-1]
        trainer.forward_backward([sft_datum(6)], "cross_entropy")
        assert call.slots[0].result is not None  # cached from the original job
        gw.restart_trainer()
        trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
        resent = gw.jobs[call.handles[0]]["result"]["metrics"]["loss:sum"]
        assert (
            first.result().metrics["loss:sum"] == resent
        )  # the replay's, not the lost one's


def test_a_replay_finishes_even_when_warnings_are_errors(picky, trainer, monkeypatch):
    import warnings

    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    flaky = trainer.forward_backward([sft_datum(6)], "cross_entropy")
    flaky.result()  # already reported
    monkeypatch.setattr(trainer, "_job_failed", lambda h: False)
    picky.restart_trainer()
    picky.reject = lambda body: len(body["data"][0]["tokens"]) == 6
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
        assert trainer._step == 1


def test_adam_params_are_numbers_only_whatever_their_form():
    from macrocosmos.post_training import training_client

    class AdamOptimizerConfig:  # pydantic-like, as installed Tinker's
        def model_dump(self, exclude_none=False):
            return {"type": "adamw"}

    params = training_client.adam_settings(AdamOptimizerConfig(), "optim_step")
    assert (
        "type" not in params
        and params["learning_rate"] == tinker.AdamParams().learning_rate
    )


def test_a_submit_reply_without_a_handle_is_an_sdk_error():
    from macrocosmos.post_training import training_client

    for reply in (None, {}, {"handle": 5}):
        with pytest.raises(tinker.PostTrainingError, match="no job handle"):
            training_client._handle_of(reply, "forward_backward")


def test_a_replay_during_a_logprobs_download_isnt_published(gw, trainer, monkeypatch):
    first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    call = trainer._unstepped[-1]
    real = trainer._with_logprobs
    replayed = {"done": False}

    def download_while_a_replay_runs(result):
        if not replayed["done"]:
            replayed["done"] = True
            gw.restart_trainer()
            trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
        return real(result)

    monkeypatch.setattr(trainer, "_with_logprobs", download_while_a_replay_runs)
    loss = first.result().metrics["loss:sum"]
    applied = gw.jobs[call.handles[0]]["result"]["metrics"]["loss:sum"]
    assert loss == applied  # the replayed job's, re-read after the download


def test_a_dropped_future_lets_go_of_its_cached_result(gw):
    import gc

    with client(gw, max_inflight_bytes=1) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
        call = trainer._unstepped[-1]
        trainer.forward_backward(
            [sft_datum(6)], "cross_entropy"
        )  # caches first's result
        assert call.slots[0].result is not None
        del first
        gc.collect()
        assert call.slots[0].result is None


def test_a_create_reply_without_a_job_releases_the_session(gw, monkeypatch):
    with client(gw) as service:
        real = service._gw.request

        def empty_create(method, path, *a, **k):
            if path.endswith("/models") and method == "POST":
                return {}
            return real(method, path, *a, **k)

        monkeypatch.setattr(service._gw, "request", empty_create)
        with pytest.raises(tinker.PostTrainingError, match="no job handle"):
            service.create_lora_training_client(base_model=MODEL)
        [session] = gw.sessions.values()
        assert session["state"] == "closed"


def test_a_short_wait_on_a_pending_call_polls_a_few_times_not_hundreds(gw, trainer):
    gw.hold.add("forward_backward")
    future = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    before = len(gw.calls("GET", r".*/training/.*"))
    with pytest.raises(tinker.APITimeoutError):
        future.result(timeout=0.1)
    assert len(gw.calls("GET", r".*/training/.*")) - before < 10
    gw.release()
    assert future.result().loss_fn_outputs


def test_a_retired_jobs_failure_is_retried_on_the_replayed_job(
    gw, trainer, monkeypatch
):
    first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    call = trainer._unstepped[-1]
    real = trainer._with_logprobs
    state = {"replayed": False}

    def lost_logprobs(
        result,
    ):  # the old job's logprobs are gone; a replay ran meanwhile
        if not state["replayed"]:
            state["replayed"] = True
            gw.restart_trainer()
            trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
            raise tinker.NotFoundError("logprobs not found", status_code=404)
        return real(result)

    monkeypatch.setattr(trainer, "_with_logprobs", lost_logprobs)
    loss = first.result().metrics["loss:sum"]  # not the 404
    assert loss == gw.jobs[call.handles[0]]["result"]["metrics"]["loss:sum"]


def test_a_create_job_that_vanishes_releases_the_session(gw):
    with client(gw) as service:
        future = service.create_lora_training_client(base_model=MODEL)
        [handle] = [h for h in gw.jobs if h.endswith(".0")]
        del gw.jobs[handle]  # polling it now answers 404
        with pytest.raises(tinker.NotFoundError):
            future.result()
        [session] = gw.sessions.values()
        assert session["state"] == "closed"


def test_a_404_on_a_retired_jobs_status_is_retried_on_the_replayed_job(
    gw, trainer, monkeypatch
):
    from macrocosmos.post_training import training_client

    first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    call = trainer._unstepped[-1]
    lost = call.handles[0]
    real = training_client.fetch_job
    replaying = {"now": False}

    def status(gateway, handle):
        if handle == lost and not replaying["now"]:  # the old job: replayed, gone
            if call.handles[0] == lost:
                replaying["now"] = True  # the replay itself looks at the job too
                gw.restart_trainer()
                trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
                replaying["now"] = False
            raise tinker.NotFoundError("job not found", status_code=404)
        return real(gateway, handle)

    monkeypatch.setattr(training_client, "fetch_job", status)
    loss = first.result().metrics["loss:sum"]  # not the 404
    assert loss == gw.jobs[call.handles[0]]["result"]["metrics"]["loss:sum"]


def test_a_call_being_replayed_doesnt_report_its_lost_jobs_result(
    gw, trainer, monkeypatch
):
    first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
    call = trainer._unstepped[-1]
    real = trainer._submit_data
    early = []

    def resend(body, size, owner):  # the replay has read the lost job, not swapped yet
        try:
            early.append(first.result(timeout=0.1))
        except tinker.APITimeoutError:
            early.append(None)  # still waiting: the resent job isn't there yet
        return real(body, size, owner)

    monkeypatch.setattr(trainer, "_submit_data", resend)
    gw.restart_trainer()
    trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result()
    assert early == [None]
    resent = gw.jobs[call.handles[0]]["result"]["metrics"]["loss:sum"]
    assert first.result().metrics["loss:sum"] == resent


def test_a_replay_that_cant_resend_a_call_whole_fails_it_and_the_rest(gw, monkeypatch):
    from macrocosmos.post_training import training_client

    # Only the step's own .result() resolves it, so the test sees the error.
    monkeypatch.setattr(training_client, "_settle", lambda future: None)
    # Room for one of the two datums per request.
    with client(gw, max_request_bytes=850) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        good = trainer.forward_backward([sft_datum(5)], "cross_entropy")
        good_call = trainer._unstepped[-1]
        split = trainer.forward_backward(
            [sft_datum(40), sft_datum(40)], "cross_entropy"
        )
        later = trainer.forward_backward([sft_datum(6)], "cross_entropy")
        real = trainer._submit_data
        sends = []

        def down_partway(body, size, owner):  # the split call's second part fails
            sends.append(body)
            if len(sends) == 3:
                raise tinker.InternalServerError("gateway down", status_code=503)
            return real(body, size, owner)

        monkeypatch.setattr(trainer, "_submit_data", down_partway)
        gw.restart_trainer()
        step = trainer.optim_step(tinker.AdamParams(learning_rate=1e-4))
        step.result()  # it went on without them
        assert gw.trainer[trainer.model_id]["step"] == 1
        # Neither call was resent whole: their futures fail for good, not with a
        # network error they'd keep raising unsettled, nor with a lost result.
        for future in (split, later):
            with pytest.raises(tinker.RequestFailedError, match="not resent") as e:
                future.result()
            assert future.done() and e.value.retryable
            assert isinstance(e.value.__cause__, tinker.InternalServerError)
        # Part of the split call reached the trainer, so the step's count was one
        # it couldn't hold: it dropped the step's data, and only `good` was resent.
        steps = [json.loads(r.content) for r in gw.calls("POST", r".*/optim_step")]
        assert [s["pending"] for s in steps] == [4, 4, 1]
        assert len(gw.calls("POST", r".*/forward_backward")) == 4 + 2 + 1
        resent = gw.jobs[good_call.handles[0]]["result"]["metrics"]["loss:sum"]
        assert good.result().metrics["loss:sum"] == resent


@pytest.mark.parametrize("where", ["checking", "resending"])
def test_a_replay_cut_short_by_ctrl_c_fails_the_calls_it_didnt_resend(
    gw, monkeypatch, where
):
    from macrocosmos.post_training import training_client

    monkeypatch.setattr(training_client, "_settle", lambda future: None)
    with client(gw) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        first = trainer.forward_backward([sft_datum(5)], "cross_entropy")
        later = trainer.forward_backward([sft_datum(6)], "cross_entropy")

        def interrupt(*_):
            raise KeyboardInterrupt

        # While it checks which old jobs were turned down, or on its first resend.
        target = "_job_failed" if where == "checking" else "_submit_data"
        monkeypatch.setattr(trainer, target, interrupt)
        gw.restart_trainer()
        step = trainer.optim_step(tinker.AdamParams(learning_rate=1e-4))
        with pytest.raises(KeyboardInterrupt):
            step.result()
        # Their futures raise at once, not wait on jobs the trainer lost.
        for future in (first, later):
            with pytest.raises(tinker.RequestFailedError, match="not resent") as e:
                future.result(timeout=2)
            assert not e.value.retryable
            assert isinstance(e.value.__cause__, KeyboardInterrupt)
