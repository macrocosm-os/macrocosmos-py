"""Sessions open in a project chosen by id (as on Tinker) or by name, else the
organization's Default. The gateway checks the project with Liquid Compute."""

import json

import pytest

from macrocosmos import post_training

from .helpers import MODEL, client

PROJECTS = {"brians-fancy-project": "prj-2b6997ab26214b9489ee8788"}


@pytest.fixture
def projects(gw):
    gw.projects = dict(PROJECTS)
    return gw


@pytest.fixture(autouse=True)
def no_project_env(monkeypatch):
    monkeypatch.delenv("MACROCOSMOS_POST_TRAINING_PROJECT_ID", raising=False)
    monkeypatch.delenv("MACROCOSMOS_POST_TRAINING_PROJECT_NAME", raising=False)


def opens(gw):
    return [json.loads(r.content) for r in gw.calls("POST", r"/v1/sessions")]


def opened_in(gw):
    return [s["project_id"] for s in gw.sessions.values()]


@pytest.mark.parametrize(
    "option",
    [
        {"project_id": "prj-2b6997ab26214b9489ee8788"},
        {"project_name": "brians-fancy-project"},
    ],
)
def test_a_session_opens_in_the_project_chosen_by_id_or_name(projects, option):
    with client(projects, **option) as service:
        service.create_lora_training_client(MODEL).result()
        service.create_sampling_client(base_model=MODEL)  # a sampler's session too
    assert [{k: o[k] for k in option} for o in opens(projects)] == [option] * 2
    assert opened_in(projects) == ["prj-2b6997ab26214b9489ee8788"] * 2


def test_without_a_project_nothing_is_sent(gw):
    # So a gateway from before projects opens it in the Default, as before.
    with client(gw) as service:
        service.create_lora_training_client(MODEL).result()
    [body] = opens(gw)
    assert "project_id" not in body and "project_name" not in body


def test_the_environment_chooses_one_and_an_argument_wins(projects, monkeypatch):
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_PROJECT_NAME", "brians-fancy-project")
    with client(projects) as service:
        service.create_lora_training_client(MODEL).result()
    with client(projects, project_id="prj-2b6997ab26214b9489ee8788") as service:
        service.create_lora_training_client(MODEL).result()
    first, second = opens(projects)
    assert first["project_name"] == "brians-fancy-project" and "project_id" not in first
    assert second["project_id"] == "prj-2b6997ab26214b9489ee8788"
    assert "project_name" not in second


def test_an_id_and_a_name_together_are_refused(gw, monkeypatch):
    with pytest.raises(ValueError, match="by id or by name"):
        client(gw, project_id="prj-1", project_name="mine")
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_PROJECT_ID", "prj-1")
    monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_PROJECT_NAME", "mine")
    with pytest.raises(ValueError, match="PROJECT_ID and .*PROJECT_NAME"):
        client(gw)


def test_a_project_the_organization_doesnt_have_is_the_gateways_error(projects):
    with client(projects, project_name="someone-elses") as service:
        with pytest.raises(post_training.UnprocessableEntityError, match="not found"):
            service.create_lora_training_client(MODEL)


def test_a_gateway_without_projects_says_so(gw):
    # gw.projects is None: a gateway from before projects refuses the field.
    with client(gw, project_name="brians-fancy-project") as service:
        with pytest.raises(post_training.NotSupportedError, match="Default project"):
            service.create_lora_training_client(MODEL)
    assert gw.sessions == {}  # nothing opened


def test_a_lost_reply_is_resent_in_the_same_project(projects):
    # With client-chosen session ids (#55), the resend names the same project.
    projects.client_config["client_session_id"] = True
    projects.lose_reply_next.append(("POST", r"/v1/sessions"))
    with client(projects, project_name="brians-fancy-project") as service:
        service.create_lora_training_client(MODEL).result()
    first, again = opens(projects)
    assert first == again and first["project_name"] == "brians-fancy-project"
    assert opened_in(projects) == ["prj-2b6997ab26214b9489ee8788"]  # one session


@pytest.mark.parametrize("name", ["feature-extraction", "session_id-tests"])
def test_a_missing_project_is_never_read_as_an_older_gateway(projects, name):
    # The gateway names the project in its 422; only its structured
    # extra_forbidden refusal means a build without the field.
    projects.client_config["client_session_id"] = True
    with client(projects, project_name=name) as service:
        with pytest.raises(post_training.UnprocessableEntityError, match=name):
            service.create_lora_training_client(MODEL)
        assert service._gw.supports("client_session_id")  # still on
    [body] = opens(projects)
    assert body["project_name"] == name and "session_id" in body


def test_a_resend_refused_after_a_lost_reply_closes_what_the_first_opened(
    projects, monkeypatch
):
    projects.client_config["client_session_id"] = True
    projects.lose_reply_next.append(("POST", r"/v1/sessions"))
    real = projects._open

    def lookup_fails_on_the_resend(body):
        reply = real(body)
        projects.projects.clear()  # the project is gone (renamed, hidden) by the resend
        return reply

    monkeypatch.setattr(projects, "_open", lookup_fails_on_the_resend)
    with client(projects, project_name="brians-fancy-project") as service:
        with pytest.raises(post_training.UnprocessableEntityError):
            service.create_lora_training_client(MODEL)
    [sid] = projects.sessions
    assert projects.sessions[sid]["state"] == "closed"  # not left holding GPUs
