"""What the Tinker cookbook reads from responses and types, on our client."""

import json
import time

import pytest

from macrocosmos import post_training as tinker
from macrocosmos.post_training import types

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


def test_a_step_still_applies_after_the_trainer_turns_a_call_down(gw, trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy").result()
    with pytest.raises(tinker.RequestFailedError, match="unknown loss"):
        trainer.forward_backward([datum(5)], "dro").result()
    assert trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result().step == 1
    sent = json.loads(gw.calls("POST", r".*/optim_step")[-1].content)
    assert sent["pending"] == 1  # the turned-down call isn't counted


def test_a_turned_down_call_nobody_waited_for_is_left_out_of_a_replay(gw, trainer):
    trainer.forward_backward([sft_datum(5)], "cross_entropy")
    trainer.forward_backward([datum(5)], "gspo")  # fails; its future is never read
    assert trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result().step == 1
    losses = [
        json.loads(r.content)["loss_fn"]
        for r in gw.calls("POST", r".*/forward_backward")
    ]
    assert losses == [
        "cross_entropy",
        "gspo",
        "cross_entropy",
    ]  # only the good one resent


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
    with tinker.ServiceClient(
        api_key="test-key",
        base_url="http://gw.test",
        transport=gw.transport,
        max_request_bytes=850,  # room for one of the two datums per request
    ) as service:
        trainer = service.create_lora_training_client(base_model=MODEL).result()
        gw.reject = lambda body: any(999 in d["tokens"] for d in body["data"])
        bad = sft_datum(20)
        bad = types.Datum(
            model_input=types.ModelInput.from_ints([999] * 20),
            loss_fn_inputs=bad.loss_fn_inputs,
        )
        with pytest.raises(tinker.RequestFailedError):
            trainer.forward_backward([sft_datum(20), bad], "cross_entropy").result()
        sent = gw.calls("POST", r".*/forward_backward")
        assert len(sent) == 2  # split in two, and the trainer took the first part
        assert (
            trainer.optim_step(tinker.AdamParams(learning_rate=1e-4)).result().step == 1
        )
        # The client counted none of the failed call; the trainer had its first
        # part, so it asked for a replay, and the client resent nothing of it.
        steps = [json.loads(r.content) for r in gw.calls("POST", r".*/optim_step")]
        assert [s["pending"] for s in steps] == [0, 0]
        assert len(gw.calls("POST", r".*/forward_backward")) == 2
