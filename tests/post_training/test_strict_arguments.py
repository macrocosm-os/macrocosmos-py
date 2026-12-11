"""A misspelt argument is a TypeError, as on Tinker, never quietly ignored; a
LoRA create that waits long says so."""

import logging

import pytest

from macrocosmos.post_training import service_client

from .helpers import MODEL, client


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.create_lora_training_client(MODEL, train_unembd=False),
        lambda s: s.create_lora_training_client(MODEL)
        .result()
        .save_weights_and_get_sampling_client()
        .result()
        .sample([1, 2], num_samples=1, sampling_param=None),
    ],
)
def test_a_misspelt_argument_is_a_type_error(service, call):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        call(service)


def test_a_misspelt_client_option_is_a_type_error(gw):
    with pytest.raises(TypeError, match="'projct_id'"):
        client(gw, projct_id="prj-1")


def test_tinkers_own_options_are_still_accepted(gw):
    with client(
        gw, user_metadata={"run": "a"}, display_name="run a", max_retries=3
    ) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        sampler = trainer.save_weights_and_get_sampling_client().result()
        sampler.sample([1, 2], num_samples=1, record_stability_info=False).result()


def test_a_long_create_says_it_is_waiting(gw, service, monkeypatch, caplog):
    monkeypatch.setattr(service_client, "CREATE_NOTICE_AFTER_S", 0.0)
    gw.polls_until_done = 3
    with caplog.at_level(logging.WARNING, logger=service_client.__name__):
        service.create_lora_training_client(MODEL).result()
    told = [r for r in caplog.records if "has waited" in r.getMessage()]
    assert len(told) == 1  # once, not every poll
    assert "trainer GPU" in told[0].getMessage()


def test_an_extra_positional_argument_to_sample_is_refused_before_sending(service, gw):
    sampler = (
        service.create_lora_training_client(MODEL)
        .result()
        .save_weights_and_get_sampling_client()
        .result()
    )
    sent = len(gw.calls("POST", r"/v1/sampling"))
    with pytest.raises(TypeError):
        sampler.sample([1, 2], 1, None, False, 0, 0, None, 0, None, True)
    assert len(gw.calls("POST", r"/v1/sampling")) == sent
