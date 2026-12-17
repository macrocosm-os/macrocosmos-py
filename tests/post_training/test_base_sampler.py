"""A base-model sampler shares this client's training session on that base model
(`adapter_version` -1), so distillation's teacher reserves no GPUs of its own."""

import json

import pytest

from .helpers import MODEL


@pytest.fixture
def takes_base(gw):
    gw.client_config["sample_base_version"] = True
    return gw


def test_a_base_sampler_shares_the_training_session_on_its_model(takes_base, service):
    gw = takes_base
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    trainer.save_weights_for_sampler().result()
    teacher = service.create_sampling_client(base_model=MODEL)
    assert teacher.session_id == trainer.session_id
    assert len(gw.sessions) == 1
    response = teacher.sample([1, 2, 3], num_samples=2).result()
    # The base model answered, not the session's saved adapter.
    assert response.policy_version == -1
    [request] = gw.calls("POST", r"/v1/sampling")
    assert json.loads(request.content)["adapter_version"] == -1


def test_another_base_models_trainer_isnt_shared(takes_base, service):
    other = next(m for m in takes_base.models if m != MODEL)
    trainer = service.create_lora_training_client(base_model=other).result()
    sampler = service.create_sampling_client(base_model=MODEL)
    assert sampler.session_id != trainer.session_id and sampler.version is None


def test_a_gateway_that_doesnt_sample_a_sessions_base_model_opens_a_session(
    gw, service
):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = service.create_sampling_client(base_model=MODEL)
    assert sampler.session_id != trainer.session_id and sampler.version is None
