"""Retries, failures and the parts of Tinker we don't support yet."""

import asyncio
import json

import httpx
import pytest

from macrocosmos import post_training
from macrocosmos.post_training import _http, sampling_client, types

from .helpers import MODEL

pytestmark = pytest.mark.usefixtures("no_backoff")


def test_reads_and_idempotent_writes_are_retried_on_503(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    gw.fail_next(503, 502)
    listed = service.create_rest_client().list_checkpoints(trainer.model_id).result()
    assert listed.checkpoints == []
    assert len(gw.calls("GET", r"/v1/models/.+/checkpoints")) == 3


def test_opening_a_session_is_not_retried_after_a_502_so_no_second_session_leaks(
    gw, service
):
    # A 502 may come after the gateway opened the session: don't open another.
    gw.fail_next(502)
    with pytest.raises(post_training.InternalServerError):
        service.create_lora_training_client(base_model=MODEL)
    assert len(gw.calls("POST", r"/v1/sessions")) == 1
    assert gw.sessions == {}


def test_submitting_samples_is_not_retried_after_a_502_so_nothing_is_paid_for_twice(
    gw, service
):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(502)
    future = sampler.sample([1, 2, 3], num_samples=2)  # returns at once, as on Tinker
    with pytest.raises(post_training.InternalServerError):
        future.result()
    with pytest.raises(post_training.InternalServerError):
        future.result()  # waiting again doesn't send it again
    assert len(gw.calls("POST", r"/v1/sampling")) == 1


def test_a_failed_model_create_releases_its_session_at_once(gw, service):
    gw.fail_next(None, 409)  # the session opens, creating its model fails
    with pytest.raises(post_training.ConflictError):
        service.create_lora_training_client(base_model=MODEL)
    [session] = gw.sessions.values()
    assert session["state"] == "closed"


def test_a_model_create_waited_on_again_doesnt_read_its_job_again(
    gw, service, monkeypatch
):
    # The create job is read, then the model's info fails for longer than the
    # outage window (none here), so the wait raises.
    future = service.create_lora_training_client(base_model=MODEL)
    monkeypatch.setattr(_http, "RIDE_OUT_S", 0.0)
    gw.fail_next(None, 503)
    with pytest.raises(post_training.InternalServerError):
        future.result()
    trainer = future.result()  # the job's answer was kept: it's gone once read
    assert trainer.model_id


def test_a_failed_job_raises_with_the_trainers_reason(gw, service):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    future = trainer.save_weights_for_sampler("x")
    handle = next(iter(k for k in gw.jobs if k.endswith(".1")))
    gw.jobs[handle].update(
        state="failed", error="TrainerRestarted: the trainer is at step 3"
    )
    with pytest.raises(post_training.RequestFailedError, match="TrainerRestarted"):
        future.result()
    with pytest.raises(
        post_training.RequestFailedError
    ):  # the error sticks to the future
        future.result()


def test_stop_token_ids_and_stop_strings_are_told_apart(gw, service):
    sampler = service.create_sampling_client(base_model=MODEL)
    sampler.sample(
        [1], sampling_params=types.SamplingParams(stop=[151645, 151643])
    ).result()
    sampler.sample([1], sampling_params=types.SamplingParams(stop="\n\n")).result()
    first, second = (
        json.loads(r.content)["prompts"][0] for r in gw.calls("POST", r"/v1/sampling")
    )
    assert first["stop_token_ids"] == [151645, 151643] and "stop" not in first
    assert second["stop"] == ["\n\n"]


def test_async_variants_follow_tinkers_shapes(service):
    async def main():
        trainer = await service.create_lora_training_client_async(MODEL, rank=32)
        datum = types.Datum(
            types.ModelInput.from_ints([1, 2, 3]),
            {
                "target_tokens": [2, 3, 4],
                "logprobs": [0.0] * 3,
                "advantages": [1.0] * 3,
            },
        )
        fb = await trainer.forward_backward_async(
            [datum], "importance_sampling"
        )  # submit
        step = await trainer.optim_step_async(types.AdamParams())
        sampler = await trainer.save_weights_and_get_sampling_client_async()
        response = await sampler.sample_async([1, 2], num_samples=3)
        return (await fb), (await step), response  # results

    fb, step, response = asyncio.run(main())
    assert (
        len(fb.loss_fn_outputs) == 1
        and step.metrics is not None
        and len(response.sequences) == 3
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda s, t: t.forward([], "cross_entropy"),
        lambda s, t: t.forward_backward_custom([], None),
        lambda s, t: t.create_sampling_client().compute_logprobs([1]),
        lambda s, t: s.create_rest_client().list_user_checkpoints(),
        lambda s, t: s.create_rest_client().delete_checkpoint_from_tinker_path(
            "mc://x/y"
        ),
        lambda s, t: s.create_rest_client().publish_checkpoint_from_tinker_path(
            "mc://x/y"
        ),
    ],
)
def test_unsupported_features_say_so(service, call):
    trainer = service.create_lora_training_client(base_model=MODEL).result()
    with pytest.raises(post_training.NotSupportedError):
        call(service, trainer)


def test_closing_twice_and_the_repr_are_harmless(gw):
    client = post_training.PostTrainingClient(
        api_key="test-key", base_url="http://gw.test", transport=gw.transport
    )
    client.create_sampling_client(base_model=MODEL)
    assert "sessions=['pts-" in repr(client)
    client.close()
    client.close()
    assert len(gw.calls("POST", r"/v1/sessions/.+/close")) == 1


def test_a_retryable_sampling_failure_is_sent_again(gw, service):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next_samples = [("sampler restarted", True)]
    response = sampler.sample([1, 2, 3], num_samples=2).result()
    assert len(response.sequences) == 2
    sent = gw.calls("POST", r"/v1/sampling")
    assert len(sent) == 2 and sent[0].content == sent[1].content


def test_retries_stop_after_three_and_say_the_error_was_retryable(
    gw, service, no_backoff, monkeypatch
):
    # The resends wait 1, 2 and 4 s by deadline, not with time.sleep.
    monkeypatch.setattr(sampling_client, "_RETRY_BACKOFF_S", 0.0)
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next_samples = [("sampler restarted", True)] * 5
    with pytest.raises(post_training.RequestFailedError, match="after 4 tries") as e:
        sampler.sample([1, 2, 3], num_samples=2).result()
    assert e.value.retryable is True
    assert len(gw.calls("POST", r"/v1/sampling")) == 4  # the first try + 3 retries


def test_a_failure_that_is_not_retryable_is_not_sent_again(gw, service):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next_samples = [("prompt too long for the model", False)]
    with pytest.raises(post_training.RequestFailedError) as e:
        sampler.sample([1, 2, 3], num_samples=2).result()
    assert e.value.retryable is False
    assert len(gw.calls("POST", r"/v1/sampling")) == 1


def test_a_submission_that_got_no_connection_from_the_pool_is_sent_again(gw, service):
    # PoolTimeout: no connection of the client's own pool came free in time, so the
    # request never left (it used to end a run as "APIConnectionError: POST /sampling: ").
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.raise_next.append(httpx.PoolTimeout("no connection came free"))
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    # The gateway saw it once: paid once.
    assert len(gw.calls("POST", r"/v1/sampling")) == 1


def test_a_submission_whose_answer_timed_out_is_still_not_sent_again(gw, service):
    # A read timeout comes after the request went out: the gateway may have taken it.
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.raise_next.append(httpx.ReadTimeout("no answer"))
    with pytest.raises(post_training.APIConnectionError):
        sampler.sample([1, 2, 3], num_samples=2).result()
    assert gw.calls("POST", r"/v1/sampling") == []  # no second try reached the gateway


def test_opening_a_session_after_a_pool_timeout_opens_one_session(gw, service):
    gw.raise_next.append(httpx.PoolTimeout("no connection came free"))
    service.create_lora_training_client(base_model=MODEL).result()
    assert len(gw.calls("POST", r"/v1/sessions")) == 1
    assert len(gw.sessions) == 1


def test_async_sends_never_outnumber_the_pools_connections(monkeypatch):
    # With thousands of requests queued in it, httpcore's pool stalled the loop long
    # enough for them to time out waiting: the SDK hands it no more than it can send.
    monkeypatch.setattr(_http, "MAX_CONNECTIONS", 3)
    now = most = 0

    async def handler(request):
        nonlocal now, most
        now += 1
        most = max(most, now)
        await asyncio.sleep(0.01)
        now -= 1
        return httpx.Response(200, json={"handle": "h"})

    gw = _http.Gateway(
        api_key="test-key",
        base_url="http://gw.test",
        transport=httpx.MockTransport(handler),
    )

    async def submit_all():
        await asyncio.gather(
            *(
                gw.arequest("POST", "/sampling", {"i": i}, idempotent=False)
                for i in range(20)
            )
        )

    asyncio.run(submit_all())
    assert most == 3
    assert gw._async_args["limits"].max_keepalive_connections == 3


def test_without_the_flag_a_connection_reset_counts_as_retryable(
    gw, service, no_backoff
):
    # A failure without the gateway's `retryable` flag, from the sampler's own setup.
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next_samples = [
        ("vllm load_lora_adapter failed: Connection reset by peer", None)
    ]
    assert len(sampler.sample([1, 2, 3], num_samples=2).result().sequences) == 2
    assert len(gw.calls("POST", r"/v1/sampling")) == 2


class _Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _hiccuping_future(monkeypatch, *, replies):
    """A future whose every wait fails with a 503 after 100 s; `replies`: the
    gateway answered during each wait. Gives up for good after 100 waits."""
    from macrocosmos.post_training import _http, futures
    from macrocosmos.post_training.errors import InternalServerError, RequestFailedError

    clock = _Clock()
    monkeypatch.setattr(futures.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(futures.time, "sleep", clock.sleep)
    waits = []

    def resolve(_timeout):
        waits.append(clock.now)
        clock.now += 100.0  # a slow failure: polls or retries for 100 s
        # This waiting thread's last reply: during this wait, or long ago.
        _http._replies.at = clock.now - 1.0 if replies else float("-inf")
        if len(waits) > 100:
            raise RequestFailedError("gave up")
        raise InternalServerError("busy", status_code=503)

    return futures.APIFuture(resolve, label="job"), waits


def test_future_gives_up_on_failures_with_no_reply_in_between(monkeypatch):
    from macrocosmos.post_training.errors import InternalServerError

    future, waits = _hiccuping_future(monkeypatch, replies=False)
    with pytest.raises(InternalServerError):
        future.future().result(timeout=10)
    assert len(waits) <= 19  # 30 minutes of 100 s failures


def test_future_keeps_going_while_the_gateway_answers(monkeypatch):
    from macrocosmos.post_training.errors import RequestFailedError

    future, waits = _hiccuping_future(monkeypatch, replies=True)
    with pytest.raises(RequestFailedError, match="gave up"):
        future.future().result(timeout=10)
    assert len(waits) == 101  # well past 30 minutes: each wait had replies


def test_a_sampling_result_poll_rides_out_500s(gw, service):
    # A gateway that is down answers 500: the result's GET is asked again.
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(None, 500, 500, 500)  # the submit lands, three polls fail
    response = sampler.sample([1, 2, 3], num_samples=1).result()
    assert response.sequences
    assert len(gw.calls("POST", r"/v1/sampling$")) == 1  # never sampled twice


def test_a_sampling_result_poll_gives_up_after_its_retries(gw, service):
    sampler = service.create_sampling_client(base_model=MODEL)
    gw.fail_next(None, *[500] * 40)  # more than the poll's 30 retries
    with pytest.raises(post_training.InternalServerError):
        sampler.sample([1, 2, 3], num_samples=1).result()
    gw._fail_next.clear()  # the rest were for polls never made
    assert len(gw.calls("POST", r"/v1/sampling$")) == 1


def test_a_busy_gateway_at_startup_is_ridden_out_not_fatal(gw, service):
    # 503s on opening the session, creating the LoRA and reading its info (the
    # calls that ended runs during a gateway restart) are waited out, as a
    # training call's are, instead of 4 quick retries.
    gw.fail_next(*[503] * 6, None, *[503] * 6)  # the session's open, the LoRA's create
    trainer = service.create_lora_training_client(base_model=MODEL)
    assert len(gw.calls("POST", r"/v1/sessions$")) == 7  # 6 refused, then opened
    assert len(gw.calls("POST", r"/v1/sessions/[^/]+/models$")) == 7
    gw.fail_next(None, *[503] * 6)  # the create job is read; then its info
    assert trainer.result().model_id
    assert len(gw.calls("GET", r"/v1/models/[^/]+$")) == 7  # 6 refused, then read


def test_a_create_keeps_to_the_callers_timeout_while_the_gateway_is_busy(gw, service):
    import time

    future = service.create_lora_training_client(base_model=MODEL)
    gw.fail_next(None, *[503] * 200_000)  # the job is read; its info is refused on
    started = time.monotonic()
    with pytest.raises(post_training.APITimeoutError, match="creating the LoRA"):
        future.result(timeout=0.3)
    assert time.monotonic() - started < 5  # not the 5-minute window
    gw._fail_next.clear()
    assert future.result().model_id  # the job's answer was kept


def test_a_cancelled_async_create_stops_resending_the_lora_create(gw, service):
    gw.fail_next(None, *[503] * 200_000)  # the session opens; the create is refused on

    async def go():
        task = asyncio.ensure_future(service.create_lora_training_client_async(MODEL))
        await asyncio.sleep(0.2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    [sid] = gw.sessions
    gw._fail_next.clear()  # the gateway is back: a create still being resent lands
    import time

    time.sleep(0.5)
    assert gw.sessions[sid]["model"] is None  # no LoRA made after the cancel
    service.close()  # its close was refused too: closed now, not left holding GPUs
    assert gw.sessions[sid]["state"] == "closed"
