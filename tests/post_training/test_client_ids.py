"""Calls that create something name it themselves when the gateway takes that, so a
call whose reply was lost (the connection dropped after the gateway took it) is
sent again and finds what the first one made, instead of failing the run or
paying twice."""

import json

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http

from .helpers import MODEL

pytestmark = pytest.mark.usefixtures("no_backoff")


def _bodies(gw, pattern):
    return [json.loads(r.content) for r in gw.calls("POST", pattern)]


@pytest.fixture
def takes_ids(gw):
    gw.client_config.update(client_batch_id=True, client_session_id=True)
    return gw


def test_a_sample_whose_reply_was_lost_is_sent_again_and_sampled_once(
    takes_ids, service
):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.lose_reply_next.append(("POST", r"/v1/sampling"))
    response = sampler.sample([1, 2, 3], num_samples=2).result()
    assert len(response.sequences) == 2
    first, again = _bodies(gw, r"/v1/sampling")
    assert first == again and len(first["batch_id"]) == 32
    # The resend found the batch the first one made: one sampling job.
    assert [h for h in gw.jobs if first["batch_id"] in h] == [
        f"{first['session_id']}.{first['batch_id']}.1"
    ]


def test_a_resend_after_a_failed_result_names_a_new_batch(takes_ids, service):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next_samples = [("sampler restarted", True)]
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    first, resent = _bodies(gw, r"/v1/sampling")
    # The failed batch's keys hold its failure: the resend's results need their own.
    assert first["batch_id"] != resent["batch_id"]
    assert {k: v for k, v in first.items() if k != "batch_id"} == {
        k: v for k, v in resent.items() if k != "batch_id"
    }


def test_a_named_sample_that_may_have_been_taken_is_resent_only_a_few_times(
    takes_ids, service
):
    # A resend after a 502 is deduplicated only by the replica that took the
    # batch, so it gets the usual few retries, not the 30 a busy gateway gets.
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(*([502] * (_http._RETRIES + 1)))
    with pytest.raises(post_training.InternalServerError):
        sampler.sample([1, 2, 3], num_samples=2).result()
    bodies = _bodies(gw, r"/v1/sampling")
    assert len(bodies) == _http._RETRIES + 1
    assert len({b["batch_id"] for b in bodies}) == 1


def test_a_sample_whose_results_were_released_unread_is_sampled_again(
    takes_ids, service
):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.results_gone_next = 1  # the first answer was lost, and the gateway let it go
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    first, again = _bodies(gw, r"/v1/sampling")
    # A new batch: the released one's keys can't hold results again.
    assert first["batch_id"] != again["batch_id"]
    assert {k: v for k, v in first.items() if k != "batch_id"} == {
        k: v for k, v in again.items() if k != "batch_id"
    }


def test_without_the_gateways_say_so_a_sample_is_neither_named_nor_sent_twice(
    gw, service
):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.lose_reply_next.append(("POST", r"/v1/sampling"))
    with pytest.raises(post_training.APIConnectionError):
        sampler.sample([1, 2, 3], num_samples=2).result()
    [body] = _bodies(gw, r"/v1/sampling")
    assert "batch_id" not in body


def test_an_open_whose_reply_was_lost_gets_the_session_the_first_one_opened(
    takes_ids, service
):
    gw = takes_ids
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    first, again = _bodies(gw, r"/v1/sessions")
    assert first == again and first["session_id"].startswith("pts-")
    assert list(gw.sessions) == [first["session_id"]]
    assert trainer.model_id.startswith(first["session_id"])


def test_without_the_gateways_say_so_an_open_is_neither_named_nor_sent_twice(
    gw, service
):
    gw.lose_reply_next.append(("POST", r"/v1/sessions"))
    with pytest.raises(post_training.APIConnectionError):
        service.create_lora_training_client(base_model=MODEL)
    [body] = _bodies(gw, r"/v1/sessions")
    assert "session_id" not in body


def test_an_unreadable_config_means_no_ids_rather_than_no_session(gw, service):
    gw.config_status = 500
    service.create_lora_training_client(base_model=MODEL).result()
    [body] = _bodies(gw, r"/v1/sessions")
    assert "session_id" not in body


def test_a_replica_that_drops_the_batch_id_turns_naming_off(takes_ids, service):
    gw = takes_ids
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.old_build = True  # the config came from a newer replica than this one
    sampler.sample([1, 2, 3], num_samples=2).result()
    gw.old_build = False
    gw.lose_reply_next.append(("POST", r"/v1/sampling"))
    with pytest.raises(post_training.APIConnectionError):  # not sent again blindly
        sampler.sample([1, 2, 3], num_samples=2).result()
    named, unnamed = _bodies(gw, r"/v1/sampling")
    assert "batch_id" in named and "batch_id" not in unnamed


def test_a_replica_that_refuses_the_session_id_still_opens(takes_ids, service):
    gw = takes_ids
    gw.old_build = True
    service.create_lora_training_client(base_model=MODEL).result()
    gw.old_build = False
    service.create_lora_training_client(base_model=MODEL).result()
    named, plain, later = _bodies(gw, r"/v1/sessions")
    assert "session_id" in named and "session_id" not in plain
    assert "session_id" not in later  # off for the rest of this client
    assert len(gw.sessions) == 2


def test_a_config_that_cant_be_read_isnt_asked_for_on_every_open(gw, service):
    gw.config_status = 503
    service.create_lora_training_client(base_model=MODEL).result()
    reads = len(gw.calls("GET", r"/v1/client/config"))
    service.create_lora_training_client(base_model=MODEL).result()
    assert len(gw.calls("GET", r"/v1/client/config")) == reads
