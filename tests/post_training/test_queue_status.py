"""A LoRA create waiting for a trainer says where it is in the queue (IOTA-545): the
gateway's `phase` and `ahead` on a pending job, in the notice and in a timeout."""

import logging

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import service_client
from macrocosmos.post_training.futures import job_phase

from .helpers import MODEL

WAITING = "waiting_for_capacity"


def _notices(caplog):
    return [r.getMessage() for r in caplog.records if "has waited" in r.getMessage()]


def test_a_waiting_create_says_how_many_sessions_are_ahead(
    gw, service, monkeypatch, caplog
):
    monkeypatch.setattr(service_client, "CREATE_NOTICE_AFTER_S", 0.0)
    gw.polls_until_done = 3
    gw.pending_job = {"phase": WAITING, "ahead": 2}
    with caplog.at_level(logging.WARNING, logger=service_client.__name__):
        service.create_lora_training_client(MODEL).result()
    told = _notices(caplog)
    assert len(told) == 1  # once, not every poll
    assert "waiting for a free trainer GPU, 2 sessions ahead" in told[0]


def test_a_new_place_in_the_queue_is_said_without_waiting_five_minutes(
    gw, service, monkeypatch, caplog
):
    monkeypatch.setattr(service_client, "CREATE_NOTICE_AFTER_S", 0.0)
    gw.polls_until_done = 5
    places = iter([2, 2, 1, 1])
    answer = gw._job

    def job(body, handle):
        gw.pending_job = {"phase": WAITING, "ahead": next(places, 0)}
        return answer(body, handle)

    monkeypatch.setattr(gw, "_job", job)
    with caplog.at_level(logging.WARNING, logger=service_client.__name__):
        service.create_lora_training_client(MODEL).result()
    told = _notices(caplog)
    assert [m.rsplit(": ", 1)[1] for m in told] == [
        "waiting for a free trainer GPU, 2 sessions ahead.",
        "waiting for a free trainer GPU, 1 session ahead.",
    ]


def test_a_create_that_times_out_says_where_it_was(gw, service):
    gw.polls_until_done = 10**6
    gw.pending_job = {"phase": WAITING, "ahead": 3}
    with pytest.raises(post_training.APITimeoutError, match="3 sessions ahead"):
        service.create_lora_training_client(MODEL).result(timeout=0.5)


@pytest.mark.parametrize(
    ("job", "said"),
    [
        (
            {"phase": WAITING, "ahead": 0},
            "waiting for a free trainer GPU, 0 sessions ahead",
        ),
        ({"phase": WAITING, "ahead": None}, "waiting for a free trainer GPU"),
        ({"phase": WAITING, "ahead": True}, "waiting for a free trainer GPU"),
        ({"phase": "queued"}, "queued for its trainer"),
        ({"phase": "running"}, "running on a trainer"),
        ({"state": "pending"}, None),  # a gateway from before IOTA-545
        ({"phase": "new-phase"}, None),
        (None, None),
    ],
)
def test_a_jobs_phase_in_words(job, said):
    assert job_phase(job) == said
