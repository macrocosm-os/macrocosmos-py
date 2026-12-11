"""RestClient: sessions and training runs, from the gateway's session and model routes."""

import pytest

from macrocosmos import post_training as tinker

from .helpers import MODEL


def test_list_sessions_lists_open_and_closed_newest_first(gw, service):
    first = service.create_lora_training_client(base_model=MODEL).result()
    second = service.create_lora_training_client(base_model=MODEL).result()
    service._close_session(first.session_id)
    rest = service.create_rest_client()
    assert rest.list_sessions().result().sessions == [
        second.session_id,
        first.session_id,
    ]
    assert rest.list_sessions(limit=1, offset=1).result().sessions == [first.session_id]
    assert "state=all" in str(gw.calls("GET", r"/v1/sessions")[-1].url)


def test_get_session_names_its_training_run(service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    session = service.create_rest_client().get_session(trainer.session_id).result()
    assert session.training_run_ids == [trainer.model_id]
    assert session.sampler_ids == []
    assert (session.state, session.base_model) == ("open", MODEL)
    assert session.opened_at is not None and session.closed_at is None


def test_a_sampling_only_session_has_no_training_run(service):
    sampler = service.create_sampling_client(base_model=MODEL)
    session = service.create_rest_client().get_session(sampler.session_id).result()
    assert session.training_run_ids == []


def test_get_training_run_has_its_newest_save(service):
    trainer = service.create_lora_training_client(base_model=MODEL, rank=16).result()
    rest = service.create_rest_client()
    assert (
        rest.get_training_run(trainer.model_id).result().last_sampler_checkpoint is None
    )
    trainer.save_weights_for_sampler(name="one").result()
    saved = trainer.save_weights_for_sampler(name="two").result()
    run = rest.get_training_run(trainer.model_id).result()
    assert (run.training_run_id, run.base_model, run.lora_rank) == (
        trainer.model_id,
        MODEL,
        16,
    )
    assert run.last_sampler_checkpoint.tinker_path == saved.path
    assert run.model_owner == "org-test" and run.state == "open"
    assert run.last_request_time is not None
    assert rest.get_training_run_by_tinker_path(saved.path).result() == run


def test_an_unknown_training_run_is_a_not_found_error(service):
    with pytest.raises(tinker.NotFoundError):
        service.create_rest_client().get_training_run("rls-nope-m0").result()


def _three_sessions(gw, service):
    """Two training runs (the second in a project) and a sampler's session."""
    first = service.create_lora_training_client(MODEL).result()
    second = service.create_lora_training_client(MODEL).result()
    service.create_sampling_client(base_model=MODEL)  # a session, not a run
    gw.sessions[second.session_id]["project_id"] = "prj-research"
    return first, second


def test_list_training_runs_lists_runs_newest_first(gw, service):
    first, second = _three_sessions(gw, service)
    page = service.create_rest_client().list_training_runs().result()
    assert [r.training_run_id for r in page.training_runs] == [
        second.model_id,
        first.model_id,
    ]
    assert page.cursor.total_count == 2
    run = page.training_runs[0]
    assert (run.session_id, run.state, run.base_model) == (
        second.session_id,
        "open",
        MODEL,
    )


def test_list_training_runs_pages_and_filters_by_project(gw, service):
    first, second = _three_sessions(gw, service)
    rest = service.create_rest_client()
    page = rest.list_training_runs(limit=1, offset=1).result()
    assert [r.training_run_id for r in page.training_runs] == [first.model_id]
    assert (page.cursor.offset, page.cursor.limit, page.cursor.total_count) == (1, 1, 2)
    mine = rest.list_training_runs(project_id="prj-research").result()
    assert [r.training_run_id for r in mine.training_runs] == [second.model_id]
    assert mine.cursor.total_count == 1


def test_list_training_runs_async(gw, service):
    import asyncio

    _three_sessions(gw, service)
    page = asyncio.run(service.create_rest_client().list_training_runs_async(limit=5))
    assert page.cursor.total_count == 2
    # Positionally, as Tinker takes them: limit, offset, access_scope, project_id.
    rest = service.create_rest_client()
    mine = asyncio.run(rest.list_training_runs_async(20, 0, "owned", "prj-research"))
    assert mine.cursor.total_count == 1
