"""A base-model sampler shares this client's training session (`adapter_version` -1,
with `base_model`), so distillation's teacher, on the student's model or another,
needs no session of its own."""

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


def test_a_teacher_on_another_model_shares_the_training_session(takes_base, service):
    gw = takes_base
    student = next(m for m in gw.models if m != MODEL)
    trainer = service.create_lora_training_client(base_model=student).result()
    teacher = service.create_sampling_client(base_model=MODEL)
    assert teacher.session_id == trainer.session_id and teacher.version == -1
    assert len(gw.sessions) == 1
    teacher.sample([1, 2, 3]).result()
    [request] = gw.calls("POST", r"/v1/sampling")
    body = json.loads(request.content)
    assert (body["adapter_version"], body["base_model"]) == (-1, MODEL)


def test_the_teacher_prefers_a_training_session_on_its_own_model(takes_base, service):
    student = next(m for m in takes_base.models if m != MODEL)
    same = service.create_lora_training_client(base_model=MODEL).result()
    service.create_lora_training_client(base_model=student).result()
    teacher = service.create_sampling_client(base_model=MODEL)
    assert teacher.session_id == same.session_id


def test_a_closed_training_session_isnt_shared(takes_base, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    service._close_session(trainer.session_id)  # the gateway closed it (idle, say)
    sampler = service.create_sampling_client(base_model=MODEL)
    assert sampler.session_id != trainer.session_id and sampler.version is None


def test_a_gateway_that_doesnt_sample_a_sessions_base_model_opens_a_session(
    gw, service
):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    sampler = service.create_sampling_client(base_model=MODEL)
    assert sampler.session_id != trainer.session_id and sampler.version is None
