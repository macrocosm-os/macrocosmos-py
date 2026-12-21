"""A sampler for any of the caller's saves (`model_path`, Tinker's
`load_checkpoint_path`): a teacher from another run, open or closed."""

import json

import pytest

from macrocosmos.post_training.errors import NotFoundError, NotSupportedError

from .helpers import MODEL


@pytest.fixture
def takes_saved(gw):
    gw.client_config["sample_base_version"] = True
    gw.client_config["sample_saved_adapter"] = True
    return gw


def _closed_run_with_save(service):
    run1 = service.create_lora_training_client(base_model=MODEL).result()
    path = run1.save_weights_for_sampler("final").result().path
    service._close_session(run1.session_id)
    return path


def test_a_save_of_a_closed_run_is_a_teacher_on_the_open_training_session(
    takes_saved, service
):
    gw = takes_saved
    path = _closed_run_with_save(service)
    run2 = service.create_lora_training_client(base_model=MODEL).result()
    before = len(gw.calls("GET", r".+/checkpoints/.+"))
    teacher = service.create_sampling_client(model_path=path)
    assert teacher.session_id == run2.session_id
    # Not the save's own route: the save poll, which keeps its session active.
    assert len(gw.calls("GET", r".+/checkpoints/.+")) == before
    teacher.sample([1, 2, 3]).result()
    [request] = gw.calls("POST", r"/v1/sampling")
    body = json.loads(request.content)
    assert body["model_path"] == path and "adapter_version" not in body


def test_without_a_training_session_the_teacher_opens_a_sampling_session_on_its_model(
    takes_saved, service
):
    gw = takes_saved
    path = _closed_run_with_save(service)
    teacher = service.create_sampling_client(model_path=path)
    assert gw.sessions[teacher.session_id]["base_model"] == MODEL
    assert teacher.sample([1, 2, 3]).result().sequences


def test_a_save_on_another_model_opens_a_session_on_its_own(takes_saved, service):
    # On the training session of another model, the save would wait for a
    # sampler of its model; and be billed to that session.
    gw = takes_saved
    path = _closed_run_with_save(service)
    other = next(m for m in gw.models if m != MODEL)
    run2 = service.create_lora_training_client(base_model=other).result()
    teacher = service.create_sampling_client(model_path=path)
    assert teacher.session_id != run2.session_id
    assert gw.sessions[teacher.session_id]["base_model"] == MODEL


def test_a_teacher_keeps_its_saves_tokenizer(takes_saved, service):
    path = _closed_run_with_save(service)
    [sid] = takes_saved.sessions  # the closed run's own record
    takes_saved.sessions[sid]["tokenizer_id"] = "the-saves-tokenizer"
    teacher = service.create_sampling_client(model_path=path)
    assert teacher._tokenizer_id == "the-saves-tokenizer"


@pytest.mark.parametrize("name", ["states/a", "latest"])
def test_a_state_is_not_a_teacher(takes_saved, service, name):
    run = service.create_lora_training_client(base_model=MODEL).result()
    before = len(takes_saved.requests)
    with pytest.raises(ValueError, match="create_training_client_from_state"):
        service.create_sampling_client(model_path=f"mc://{run.model_id}/{name}")
    assert len(takes_saved.requests) == before  # refused before any network call


def test_a_save_that_isnt_yours_or_is_gone_fails_when_the_teacher_is_made(
    takes_saved, service
):
    gw = takes_saved
    gw.adapters["mc://someone-elses-m0/adapters/named/x"] = {"f": b"x"}
    with pytest.raises(NotFoundError, match="not one of your runs"):
        service.create_sampling_client(
            model_path="mc://someone-elses-m0/adapters/named/x"
        )
    path = _closed_run_with_save(service)
    with pytest.raises(NotFoundError, match="kept 7 days"):
        service.create_sampling_client(model_path=path.replace("final", "gone"))


def test_a_base_model_that_isnt_the_saves_is_refused(takes_saved, service):
    path = _closed_run_with_save(service)
    other = next(m for m in takes_saved.models if m != MODEL)
    with pytest.raises(ValueError, match="was trained on"):
        service.create_sampling_client(model_path=path, base_model=other)


def test_an_older_gateway_still_refuses_another_runs_save(gw, service):
    path = _closed_run_with_save(service)
    with pytest.raises(NotSupportedError):
        service.create_sampling_client(model_path=path)
