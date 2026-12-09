"""Training data size limits: per request and in flight, as on Tinker."""

import threading
import time

import pytest

from macrocosmos import post_training

from .fake_gateway import FakeGateway
from .helpers import MODEL, client, datum

REQUEST_ENV = "MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES"
INFLIGHT_ENV = "MACROCOSMOS_POST_TRAINING_MAX_INFLIGHT_BYTES"


@pytest.fixture(autouse=True)
def no_limit_env(monkeypatch):
    monkeypatch.delenv(REQUEST_ENV, raising=False)
    monkeypatch.delenv(INFLIGHT_ENV, raising=False)


def test_limits_come_from_the_gateway_read_once():
    gw = FakeGateway()
    gw.client_config = {"max_request_bytes": 1_000_000, "max_inflight_bytes": 7_000_000}
    with client(gw) as c:
        assert c._gw.max_request_bytes == 1_000_000
        assert c._gw.max_inflight_bytes == 7_000_000
        assert c._gw.max_request_bytes == 1_000_000
    assert len(gw.calls("GET", r"/v1/client/config")) == 1


def test_the_config_is_read_once_on_the_first_open():
    # Opening a session asks whether the gateway takes the client's session id; the
    # limits come back in the same reply, so nothing reads it again.
    gw = FakeGateway()
    with client(gw) as c:
        c.create_lora_training_client(base_model=MODEL).result()
        c.create_lora_training_client(base_model=MODEL).result()
        assert c._gw.max_request_bytes == 5 << 20
    assert len(gw.calls("GET", r"/v1/client/config")) == 1


def test_options_and_the_environment_override_the_gateway(monkeypatch):
    monkeypatch.setenv(REQUEST_ENV, "50_000_000")
    monkeypatch.setenv(INFLIGHT_ENV, "0")
    gw = FakeGateway()
    with client(gw) as c:
        assert c._gw.max_request_bytes == 50_000_000
        assert c._gw.max_inflight_bytes == 0
    with client(gw, max_request_bytes=45_000) as c:
        assert c._gw.max_request_bytes == 45_000
    assert gw.calls("GET", r"/v1/client/config") == []  # every limit was set


def test_a_gateway_without_the_limits_is_an_error():
    gw = FakeGateway()
    gw.client_config = {"max_request_bytes": 5 << 20}
    with client(gw) as c:
        with pytest.raises(post_training.PostTrainingError, match="max_inflight_bytes"):
            _ = c._gw.max_inflight_bytes
    gw.client_config = {"max_request_bytes": "5MB", "max_inflight_bytes": 0}
    with client(gw) as c:
        with pytest.raises(ValueError, match="gateway's max_request_bytes"):
            _ = c._gw.max_request_bytes


def test_bad_limits_fail_early(monkeypatch):
    with pytest.raises(ValueError, match="over 512 bytes"):
        client(FakeGateway(), max_request_bytes=100)
    with pytest.raises(ValueError, match=">= 0"):
        client(FakeGateway(), max_inflight_bytes=-1)
    monkeypatch.setenv(REQUEST_ENV, "5MB")
    with pytest.raises(ValueError, match="whole number of bytes"):
        client(FakeGateway())


def test_a_big_batch_fits_one_request_under_the_gateways_limit():
    gw = FakeGateway(max_body=5 << 20)
    with client(gw) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        out = trainer.forward_backward(
            [datum(300) for _ in range(64)], loss_fn="importance_sampling"
        ).result()
    assert len(gw.calls("POST", r".+/forward_backward")) == 1
    assert len(out.loss_fn_outputs) == 64


def test_a_gateway_that_takes_less_says_how_to_lower_the_limit():
    gw = FakeGateway()  # 16 KB, like the old ingress
    with client(gw) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        with pytest.raises(post_training.PayloadTooLargeError, match=REQUEST_ENV):
            trainer.forward_backward([datum(2000)], loss_fn="importance_sampling")


def test_sending_waits_while_the_in_flight_limit_is_full():
    gw = FakeGateway(max_body=20_000)
    gw.hold.add("forward_backward")
    # Each request carries one ~11 KB datum; three fit under the in-flight limit.
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=35_000) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        outcome = {}

        def train():
            future = trainer.forward_backward(
                [datum(600) for _ in range(6)], loss_fn="importance_sampling"
            )
            outcome["out"] = future.result()

        worker = threading.Thread(target=train)
        worker.start()
        sent = lambda: len(gw.calls("POST", r".+/forward_backward"))  # noqa: E731
        deadline = time.monotonic() + 10
        while sent() < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.2)  # time for a fourth to go out, if it wrongly would
        assert sent() == 3  # the rest wait for room

        gw.release()
        worker.join(timeout=30)
        assert not worker.is_alive()
        assert len(gw.calls("POST", r".+/forward_backward")) == 6
        assert len(outcome["out"].loss_fn_outputs) == 6
        assert trainer._inflight == {}


def test_a_call_bigger_than_the_in_flight_limit_keeps_the_results_it_waited_for():
    # The gateway removes a finished job soon after reading it, so a result read
    # while making room for the call's next request must be kept for its future.
    gw = FakeGateway(max_body=20_000)
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=35_000) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward(
            [datum(600) for _ in range(6)], loss_fn="importance_sampling"
        )
        assert len(future.result().loss_fn_outputs) == 6
        assert trainer._inflight == {}


def test_a_failure_read_while_making_room_is_the_calls_error():
    gw = FakeGateway(max_body=20_000)
    gw.reject = lambda body: len(body["data"][0]["tokens"]) == 601
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=1) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward(
            [datum(601), datum(600), datum(600)], loss_fn="importance_sampling"
        )
        with pytest.raises(post_training.RequestFailedError, match="turned this"):
            future.result()


def test_a_split_call_stops_sending_once_a_part_is_turned_down():
    import json

    gw = FakeGateway(max_body=20_000)
    gw.reject = lambda body: len(body["data"][0]["tokens"]) == 601
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=1) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward(
            [datum(601), datum(600), datum(600)], loss_fn="importance_sampling"
        )
        # Making room for the second part read the first: turned down, so the
        # rest isn't sent.
        assert len(gw.calls("POST", r".*/forward_backward")) == 1
        with pytest.raises(post_training.RequestFailedError, match="turned this"):
            future.result()
        step = trainer.optim_step(post_training.AdamParams(learning_rate=1e-4))
        step.result()
        assert trainer._step == 1
        # Nothing of the call reached the trainer, so the step holds nothing.
        sent = [json.loads(r.content) for r in gw.calls("POST", r".*/optim_step")]
        assert [s["pending"] for s in sent] == [0]


def test_a_resent_call_bigger_than_the_in_flight_limit_keeps_the_results_it_waited_for():
    gw = FakeGateway(max_body=20_000)
    # Room for one request at a time: resending each part waits for the one before.
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=1) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward(
            [datum(600) for _ in range(3)], loss_fn="importance_sampling"
        )
        call = trainer._unstepped[-1]
        first = list(call.handles)
        gw.restart_trainer()
        trainer.optim_step(post_training.AdamParams(learning_rate=1e-4)).result()
        assert call.handles != first  # resent
        assert len(future.result().loss_fn_outputs) == 3


def test_a_job_two_threads_wait_for_is_read_once():
    gw = FakeGateway(max_body=20_000)
    slow = threading.Event()
    job = gw._job

    def slow_read(body, handle):  # the first read of a finished job takes a while
        reply = job(body, handle)
        if handle in gw.read_jobs and not slow.is_set():
            slow.set()
            time.sleep(0.3)
        return reply

    gw._job = slow_read
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=1) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        slow.set()  # not the create job's read
        first = trainer.forward_backward([datum(600)], loss_fn="importance_sampling")
        slow.clear()
        # Sending the second waits for the first's job, and reads it slowly...
        second = threading.Thread(
            target=trainer.forward_backward,
            args=([datum(600)],),
            kwargs={"loss_fn": "importance_sampling"},
        )
        second.start()
        assert slow.wait(5)
        # ...while the first's future reads it too: from the slot, not again.
        assert len(first.result().loss_fn_outputs) == 1
        second.join(5)


def test_a_lost_job_in_the_way_doesnt_fail_the_next_call():
    gw = FakeGateway(max_body=20_000)
    gw.hold.add("forward_backward")
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=1) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        lost = trainer.forward_backward([datum(600)], loss_fn="importance_sampling")
        del gw.jobs[trainer._unstepped[-1].handles[0]]  # gone with its trainer: 404
        gw.release()
        later = trainer.forward_backward([datum(600)], loss_fn="importance_sampling")
        assert len(later.result().loss_fn_outputs) == 1
        with pytest.raises(post_training.NotFoundError):
            lost.result()


def test_log_probs_read_while_making_room_are_fetched_then():
    # Their signed link lasts an hour; the future may read them later than that.
    gw = FakeGateway(max_body=20_000, inline_logprobs_bytes=1_000)
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=1) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward(
            [datum(600), datum(600)], loss_fn="importance_sampling"
        )
        assert len(gw.storage_requests) == 1  # the first part's, while sending
        assert len(future.result().loss_fn_outputs) == 2


def test_no_in_flight_limit_sends_everything_at_once():
    gw = FakeGateway(max_body=20_000)
    gw.hold.add("forward_backward")
    with client(gw, max_request_bytes=20_000, max_inflight_bytes=0) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward(
            [datum(600) for _ in range(6)], loss_fn="importance_sampling"
        )
        assert len(gw.calls("POST", r".+/forward_backward")) == 6
        gw.release()
        assert len(future.result().loss_fn_outputs) == 6


def test_big_log_probs_are_fetched_from_their_signed_url():
    gw = FakeGateway(max_body=5_000_000, inline_logprobs_bytes=1_000)
    with client(gw) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        out = trainer.forward_backward(
            [datum(300) for _ in range(4)], loss_fn="importance_sampling"
        ).result()
    assert [len(o["logprobs"].tolist()) for o in out.loss_fn_outputs] == [300] * 4
    [fetched] = gw.storage_requests
    assert "x-api-key" not in fetched.headers  # signed links never get the API key


def test_log_probs_fetched_after_the_future_reported_arent_kept():
    # The future reports (and drops its results) while the early fetch downloads.
    gw = FakeGateway(max_body=20_000, inline_logprobs_bytes=1_000)
    with client(gw, max_request_bytes=20_000) as c:
        trainer = c.create_lora_training_client(base_model=MODEL).result()
        future = trainer.forward_backward([datum(600)], loss_fn="importance_sampling")
        [slot] = trainer._unstepped[-1].slots
        future.result()
        slot.result = {"logprobs_url": "https://storage.test/lp"}  # read before it

        def report_meanwhile(result):
            slot.result = None  # what the future does once it has its output
            return {**result, "logprobs": [-0.5]}

        trainer._with_logprobs = report_meanwhile
        trainer._fetch_logprobs(slot)
        assert slot.result is None
