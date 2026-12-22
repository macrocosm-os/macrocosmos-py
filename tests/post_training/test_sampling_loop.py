"""Sampling runs on the SDK's own event loop, as on Tinker: `sample()` returns at
once, and awaiting it holds no thread."""

import asyncio
import gc
import threading
import time
import weakref

import pytest

from macrocosmos import post_training
from macrocosmos.post_training import sampling_client

from .helpers import MODEL


@pytest.fixture
def sampler(service):
    trainer = service.create_lora_training_client(MODEL).result()
    return trainer.save_weights_and_get_sampling_client().result()


def posts(gw):
    return len(gw.calls("POST", r"/v1/sampling"))


def run(coro, timeout=20.0):
    """asyncio.run in a daemon thread: a regression fails the test, not hangs it."""
    out = {}

    def go():
        try:
            out["value"] = asyncio.run(coro)
        except BaseException as e:  # noqa: BLE001 - reported to the test
            out["error"] = e

    thread = threading.Thread(target=go, daemon=True)
    thread.start()
    thread.join(timeout)
    assert not thread.is_alive(), f"still running after {timeout} s"
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_sample_returns_before_anything_is_sent(gw, sampler):
    gw.sampling_delay_s = 0.5
    start = time.monotonic()
    future = sampler.sample([1, 2, 3], num_samples=1)
    assert time.monotonic() - start < 0.1
    assert future.result().sequences
    assert posts(gw) == 1


def test_awaited_samples_dont_block_the_callers_event_loop(gw, sampler):
    gw.sampling_delay_s = 0.05  # 20 sends one after another would take 1 s

    async def go():
        lags = []

        async def tick():
            for _ in range(20):
                start = time.monotonic()
                await asyncio.sleep(0.01)
                lags.append(time.monotonic() - start)

        results = await asyncio.gather(
            tick(), *[sampler.sample([i], num_samples=1) for i in range(20)]
        )
        return results[1:], max(lags)

    results, lag = run(go())
    assert len(results) == 20 and all(r.sequences for r in results)
    assert lag < 0.15


def test_hundreds_in_flight_without_a_thread_each(gw, sampler):
    gw.polls_until_done = 10**9  # nothing finishes until the test says so
    threads_before = threading.active_count()

    async def go():
        tasks = [
            asyncio.ensure_future(sampler.sample([1], num_samples=1))
            for _ in range(300)
        ]
        while posts(gw) < 300:  # all sent, none finished: more than 128 in flight
            await asyncio.sleep(0.01)
        threads = threading.active_count()
        gw.polls_until_done = 1
        return await asyncio.gather(*tasks), threads

    results, threads = run(go())
    assert len(results) == 300
    assert threads - threads_before < 10


def test_a_sampler_has_at_most_its_limit_in_flight(gw, sampler, monkeypatch):
    monkeypatch.setattr(sampling_client, "SAMPLE_MAX_IN_FLIGHT", 5)
    fresh = sampling_client.SamplingClient(
        sampler._gw, sampler.session_id, base_model=MODEL, version=sampler.version
    )
    gw.polls_until_done = 10**9

    async def go():
        tasks = [
            asyncio.ensure_future(fresh.sample([1], num_samples=1)) for _ in range(12)
        ]
        await asyncio.sleep(0.5)
        sent = posts(gw)
        gw.polls_until_done = 1
        await asyncio.gather(*tasks)
        return sent

    before = posts(gw)
    assert run(go()) - before == 5
    assert posts(gw) - before == 12


def test_sample_async_is_await_sample(gw, sampler):
    response = run(sampler.sample_async([1, 2], num_samples=2))
    assert len(response.sequences) == 2


def test_cancelling_an_awaited_sample_stops_it(gw, sampler):
    gw.polls_until_done = 10**9

    async def go():
        task = asyncio.ensure_future(sampler.sample([1], num_samples=1))
        await asyncio.sleep(0)  # the task's first step: it is awaiting the sample
        while posts(gw) < 1:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        polled = len(gw.calls("GET", r"/v1/sampling/.+"))
        await asyncio.sleep(0.5)
        return polled

    polled = run(go())
    assert len(gw.calls("GET", r"/v1/sampling/.+")) <= polled + 1  # it stopped polling


def test_cancelling_a_sample_task_before_it_awaits_stops_it(gw, sampler):
    gw.polls_until_done = 10**9

    async def go():
        task = asyncio.ensure_future(sampler.sample([1], num_samples=1))
        while posts(gw) < 1:
            time.sleep(0.01)  # blocks the loop: the task hasn't started awaiting
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            return True
        return False

    # The sample's own code never ran, so it stops once nothing holds its future:
    # here when `go` (whose cancelled task's traceback holds it) is finished.
    assert run(go())
    time.sleep(0.1)
    polled = len(gw.calls("GET", r"/v1/sampling/.+"))
    time.sleep(0.5)
    assert len(gw.calls("GET", r"/v1/sampling/.+")) <= polled + 1  # it stopped polling


def test_a_dropped_sample_stops_polling(gw, sampler):
    gw.polls_until_done = 10**9
    future = sampler.sample([1], num_samples=1)
    while not gw.calls("GET", r"/v1/sampling/.+"):
        time.sleep(0.01)
    del future  # its result can't be read any more
    time.sleep(0.1)
    polled = len(gw.calls("GET", r"/v1/sampling/.+"))
    time.sleep(0.5)
    assert len(gw.calls("GET", r"/v1/sampling/.+")) <= polled + 1


def sampled_prompts(gw):
    import json

    return [
        json.loads(r.content)["prompts"][0]["prompt_tokens"]
        for r in gw.calls("POST", r"/v1/sampling")
    ]


def sample_polls(gw):
    return {r.url.path for r in gw.calls("GET", r"/v1/sampling/.+")}


def test_recovering_from_a_failed_poll_doesnt_block_the_callers_loop(
    gw, sampler, monkeypatch
):
    from macrocosmos import post_training as tinker
    from macrocosmos.post_training import _http

    # Only the HTTP retry backoff: `no_backoff` would also skip the slow send below.
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.0)

    # The sample is taken; its poll fails for good.
    gw.fail_next(None, *([502] * (sampling_client.SAMPLE_BUSY_RETRIES + 1)))
    # A slow send, so the first wait has begun when the run fails (the path where
    # result_async used to start polling again and wait for it on the caller's loop).
    gw.sampling_delay_s = 0.3
    future = sampler.sample([1], num_samples=1)

    async def go():
        with pytest.raises(tinker.InternalServerError):
            await future.result_async(timeout=5)
        gate = threading.Event()
        gw.poll_gate = gate  # the recovery poll stays open
        lags = []

        async def tick():
            for _ in range(15):
                start = time.monotonic()
                await asyncio.sleep(0.01)
                lags.append(time.monotonic() - start)

        ticking = asyncio.ensure_future(tick())
        with pytest.raises(tinker.APITimeoutError):
            await future.result_async(timeout=0.15)
        await ticking
        gw.poll_gate = None
        gate.set()
        return await future.result_async(timeout=5), max(lags)

    result, lag = run(go())
    assert result.sequences and lag < 0.1
    assert posts(gw) == 1  # recovered by polling the same sample, not sending it again
    assert len(sample_polls(gw)) == 1


def test_the_polls_own_timeout_can_be_waited_past(gw, sampler):
    from macrocosmos import post_training as tinker

    sampler._gw.sample_timeout_s = 0.3
    gw.polls_until_done = 10**9
    future = sampler.sample([1], num_samples=1)
    with pytest.raises(tinker.APITimeoutError, match="no sample from this sampler"):
        future.result()  # no timeout of its own: the poll's
    gw.polls_until_done = 1
    assert future.result().sequences  # not a cached error
    assert posts(gw) == 1 and len(sample_polls(gw)) == 1


def test_a_sync_only_custom_transport_still_samples(gw):
    import httpx

    from macrocosmos import post_training as tinker

    class SyncOnly(httpx.BaseTransport):
        def handle_request(self, request):
            return gw.transport.handle_request(request)

    with tinker.ServiceClient(
        api_key="test-key", base_url="http://gw.test", transport=SyncOnly()
    ) as service:
        trainer = service.create_lora_training_client(MODEL).result()
        sampler = trainer.save_weights_and_get_sampling_client().result()
        assert sampler.sample([1, 2], num_samples=2).result().sequences
        assert run(sampler.sample_async([1], num_samples=1)).sequences


def test_a_sample_finishing_at_the_deadline_is_a_timeout_then_its_result(
    gw, sampler, caplog
):
    from macrocosmos import post_training as tinker

    async def go():
        gw.poll_gate = threading.Event()
        future = sampler.sample([1], num_samples=1)
        loop = asyncio.get_running_loop()

        def finish():  # the run finishes as the 0 s wait ends, before its wrapper hears
            gw.poll_gate.set()
            future._task.result(2)

        loop.call_soon(loop.call_soon, finish)
        with pytest.raises(tinker.APITimeoutError):
            await future.result_async(timeout=0)
        gw.poll_gate = None
        return await future

    assert run(go()).sequences
    assert posts(gw) == 1
    assert "never retrieved" not in caplog.text


# --- the sample timeout: Tinker's no-progress rule ---------------------------------------


HELD = [7, 7, 7]  # the prompt of the request a test holds


def waiting(future, timeout=10.0):
    """One wait on `future`, attached now, in a thread: (thread, outcome)."""
    out = {}

    def wait():
        try:
            out["value"] = future.result(timeout=timeout)
        except BaseException as e:  # noqa: BLE001 - reported to the test
            out["error"] = e
        out["at"] = time.monotonic()

    thread = threading.Thread(target=wait, daemon=True)
    thread.start()
    return thread, out


def siblings_for(sampler, seconds, *, every=0.05):
    """Sample, one after another, for `seconds`; how many finished and failed."""
    done = failed = 0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            sampler.sample([2], num_samples=1).result(timeout=5)
            done += 1
        except Exception:  # noqa: BLE001 - a failed sibling, as the test intends
            failed += 1
        time.sleep(every)
    return done, failed


def test_a_queued_sample_keeps_waiting_while_the_sampler_finishes_others(gw, sampler):
    sampler._gw.sample_timeout_s = 0.5
    gw.hold_prompts.add(tuple(HELD))
    queued = sampler.sample(HELD, num_samples=1)  # the back of a long queue
    thread, out = waiting(queued)  # attached before any sibling finishes
    done, _ = siblings_for(sampler, 1.5)  # three timeouts' worth, the queue moving
    assert done > 5 and thread.is_alive()  # still waiting, not timed out
    gw.release_samples()
    thread.join(10)
    assert "error" not in out and out["value"].sequences  # that same wait succeeded
    assert sum(1 for p in sampled_prompts(gw) if p == HELD) == 1


def test_failed_samples_dont_count_as_progress(gw, sampler):
    from macrocosmos import post_training as tinker

    sampler._gw.sample_timeout_s = 0.4
    gw.hold_prompts.add(tuple(HELD))
    queued = sampler.sample(HELD, num_samples=1)
    thread, out = waiting(queued)
    start = time.monotonic()
    gw.fail_next_samples = [("bad input", False)] * 1000  # every sibling fails
    _, failed = siblings_for(sampler, 1.2)
    thread.join(5)
    assert failed > 5
    assert isinstance(out.get("error"), tinker.APITimeoutError)
    # At the limit, while siblings were still failing: their failures didn't
    # count as progress (if they had, it would end only after they stopped).
    assert out["at"] - start < 1.0


def test_a_stalled_poll_ends_at_the_limit_and_a_later_wait_carries_on(
    gw, sampler, monkeypatch
):
    import asyncio

    from macrocosmos import post_training as tinker

    sampler._gw.sample_timeout_s = 0.3
    real = sampler._gw.arequest

    async def stalled(method, path, *args, **kw):
        if method == "GET" and path.startswith("/sampling/"):
            await asyncio.sleep(5)  # a poll that hangs (or its retries' backoff)
        return await real(method, path, *args, **kw)

    monkeypatch.setattr(sampler._gw, "arequest", stalled)
    future = sampler.sample([1], num_samples=1)
    start = time.monotonic()
    with pytest.raises(tinker.APITimeoutError, match="no sample from this sampler"):
        future.result(timeout=5)
    assert time.monotonic() - start < 2  # the limit, not the 5 s GET
    monkeypatch.setattr(sampler._gw, "arequest", real)
    assert future.result(timeout=5).sequences  # the same sample: not sent twice
    assert posts(gw) == 1


def test_future_follows_the_sample_not_a_fixed_deadline(gw, sampler, monkeypatch):
    from macrocosmos.post_training import futures

    monkeypatch.setattr(futures, "HICCUP_PATIENCE_S", 0.3)  # the old cap, shortened
    sampler._gw.sample_timeout_s = None  # no limit
    gw.hold_prompts.add(tuple(HELD))
    concurrent_future = sampler.sample(HELD, num_samples=1).future()
    time.sleep(1.0)  # past the old cap
    assert not concurrent_future.done()
    gw.release_samples()
    assert concurrent_future.result(timeout=10).sequences


def test_a_sample_turned_away_past_its_retries_ends(gw, sampler, monkeypatch):
    from macrocosmos import post_training as tinker
    from macrocosmos.post_training import _http

    monkeypatch.setattr(_http, "_MIN_RETRY_WAIT_S", 0.0)  # count the retries fast
    gw.refuse_prompts[(7,)] = [0] * 1000  # 429 with Retry-After: 0, every time
    future = sampler.sample([7], num_samples=1)
    with pytest.raises(tinker.RateLimitError):
        future.result(timeout=10)
    assert posts(gw) == sampling_client.SAMPLE_BUSY_RETRIES + 1
    with pytest.raises(tinker.RateLimitError):
        future.result(timeout=5)  # ends for good: nothing more is sent
    assert posts(gw) == sampling_client.SAMPLE_BUSY_RETRIES + 1


def test_a_sampler_that_finishes_nothing_times_out_then_carries_on(gw, sampler):
    from macrocosmos import post_training as tinker

    sampler._gw.sample_timeout_s = 0.3
    gw.hold_next_sample = True
    stuck = sampler.sample([1], num_samples=1)
    with pytest.raises(tinker.APITimeoutError) as e:
        stuck.result(timeout=5)  # the sampler's own 0.3 s limit ends it first
    message = str(e.value)
    assert "no sample from this sampler has finished" in message
    assert "No GPU worker" not in message and "sample_timeout=" in message
    gw.release_samples()
    assert stuck.result().sequences  # waiting again carries on: not sent twice
    assert posts(gw) == 1


@pytest.mark.parametrize(
    "option,env,expected",
    [
        (None, None, 7200.0),  # Tinker's 2 hours
        (None, "1800", 1800.0),
        (60, "1800", 60.0),  # the option wins
        (0, None, None),  # no limit
        (None, "0", None),
    ],
)
def test_the_sample_timeout_is_settable(monkeypatch, option, env, expected):
    from macrocosmos.post_training import PostTrainingClient

    if env is None:
        monkeypatch.delenv("MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S", env)
    client = PostTrainingClient(
        api_key="k", base_url="http://gw.test", sample_timeout=option
    )
    assert client._gw.sample_timeout_s == expected


@pytest.mark.parametrize(
    "option,env", [(-1, None), (None, "soon"), (float("inf"), None)]
)
def test_a_bad_sample_timeout_is_refused(monkeypatch, option, env):
    from macrocosmos.post_training import PostTrainingClient

    if env is not None:
        monkeypatch.setenv("MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S", env)
    with pytest.raises(ValueError, match="(?i)sample"):
        PostTrainingClient(
            api_key="k", base_url="http://gw.test", sample_timeout=option
        )


def test_cancelling_as_a_retryable_failure_arrives_sends_nothing_more(
    gw, sampler, monkeypatch
):
    monkeypatch.setattr(sampling_client, "_RETRY_BACKOFF_S", 0.05)
    gw.fail_next_samples = [("connection reset", True)]
    real = sampler._gw.arequest

    async def cancelled_as_it_lands(method, path, *args, **kw):
        reply = await real(method, path, *args, **kw)
        if method == "GET" and reply.get("results") is not None:
            # The caller gives up in the same instant the failure arrives.
            for task in asyncio.all_tasks():
                if task.get_coro().__qualname__.endswith("._run"):
                    task.cancel()
        return reply

    monkeypatch.setattr(sampler._gw, "arequest", cancelled_as_it_lands)
    future = sampler.sample([1], num_samples=1)
    with pytest.raises(Exception, match="cancelled"):
        future.result(timeout=5)
    time.sleep(0.5)  # ten backoffs: a resend would have gone out
    assert posts(gw) == 1


def test_a_siblings_progress_doesnt_restart_a_slow_poll(gw, sampler, monkeypatch):
    sampler._gw.sample_timeout_s = 0.3
    real = sampler._gw.arequest
    slow = {"handle": None, "gets": 0}

    async def slow_poll(method, path, *args, **kw):
        if method == "GET" and path == f"/sampling/{slow['handle']}":
            slow["gets"] += 1
            await asyncio.sleep(0.6)  # twice the limit; siblings keep it alive
        reply = await real(method, path, *args, **kw)
        if method == "POST" and slow["handle"] is None:
            slow["handle"] = reply["handle"]
        return reply

    monkeypatch.setattr(sampler._gw, "arequest", slow_poll)
    target = sampler.sample([1], num_samples=1)
    thread, out = waiting(target)
    done, _ = siblings_for(sampler, 1.2)
    thread.join(5)
    assert done > 5
    assert "error" not in out and out["value"].sequences
    assert slow["gets"] == 1  # one GET, never cancelled and sent again


def test_no_resend_after_the_limit(gw, sampler, monkeypatch):
    from macrocosmos import post_training as tinker

    sampler._gw.sample_timeout_s = 0.25
    gw.fail_next_samples = [("connection reset", True)]  # retried after 1 s
    future = sampler.sample([1], num_samples=1)
    start = time.monotonic()
    with pytest.raises(tinker.APITimeoutError, match="due to be sent again"):
        future.result(timeout=5)
    assert time.monotonic() - start < 0.8  # the limit, not the 1 s backoff
    assert posts(gw) == 1  # nothing sent past the limit
    sampler._gw.sample_timeout_s = None
    assert future.result(timeout=5).sequences  # waiting again sends it
    assert posts(gw) == 2


def sample_posts_of(gw, prompt):
    """When each sampling POST for `prompt` was answered (monotonic)."""
    return [t for t, p in gw.sample_post_times if p == tuple(prompt)]


def failing_then_refused(gw, monkeypatch, retry_after):
    """HELD's first result fails (retryable); its resend is turned away once."""
    monkeypatch.setattr(sampling_client, "_RETRY_BACKOFF_S", 0.05)
    real = gw._infer

    def infer(body):
        first = tuple(body["prompts"][0]["prompt_tokens"])
        gw.sample_post_times.append((time.monotonic(), first))
        if first == tuple(HELD):
            tries = len(sample_posts_of(gw, HELD))
            if tries == 1:  # its own, not a sibling's
                gw.fail_next_samples = [("connection reset", True)]
            elif tries == 2:
                gw.refuse_prompts[first] = [retry_after]  # the resend
        return real(body)

    gw.sample_post_times = []
    monkeypatch.setattr(gw, "_infer", infer)


def test_a_turned_away_resend_isnt_sent_past_the_limit(gw, sampler, monkeypatch):
    from macrocosmos import post_training as tinker

    failing_then_refused(gw, monkeypatch, retry_after=1)
    sampler._gw.sample_timeout_s = 0.5
    future = sampler.sample(HELD, num_samples=1)
    with pytest.raises(tinker.APITimeoutError, match="due to be sent again"):
        future.result(timeout=5)
    time.sleep(1.0)
    assert len(sample_posts_of(gw, HELD)) == 2  # the original and the refused one
    refused_at = sample_posts_of(gw, HELD)[1]
    sampler._gw.sample_timeout_s = None
    assert future.result(timeout=5).sequences  # waiting again sends it...
    sent = sample_posts_of(gw, HELD)
    assert len(sent) == 3 and sent[2] - refused_at >= 0.95  # ...after Retry-After


def test_an_explicit_wait_keeps_the_gateways_retry_after(gw, sampler, monkeypatch):
    from macrocosmos import post_training as tinker

    failing_then_refused(gw, monkeypatch, retry_after=2)
    sampler._gw.sample_timeout_s = 0.4
    future = sampler.sample(HELD, num_samples=1)
    with pytest.raises(tinker.APITimeoutError):
        future.result(timeout=5)
    refused_at = sample_posts_of(gw, HELD)[1]
    sampler._gw.sample_timeout_s = None
    assert future.result(timeout=5).sequences  # at once, it would be 1 ms later
    assert sample_posts_of(gw, HELD)[2] - refused_at >= 1.95


def test_a_turned_away_resend_waits_while_the_queue_moves(gw, sampler, monkeypatch):
    failing_then_refused(gw, monkeypatch, retry_after=1)
    sampler._gw.sample_timeout_s = 0.5
    future = sampler.sample(HELD, num_samples=1)
    thread, out = waiting(future)
    done, _ = siblings_for(sampler, 1.6)  # finishing every ~50 ms
    thread.join(5)
    assert done > 10
    assert "error" not in out and out["value"].sequences  # no early timeout
    assert len(sample_posts_of(gw, HELD)) == 3


def test_future_ends_when_nothing_finishes_despite_network_errors(gw, sampler):
    from macrocosmos import post_training as tinker

    sampler._gw.sample_timeout_s = 0.45
    gw.hold_prompts.add(tuple(HELD))
    gw.fail_next(None, *([500, None] * 50))  # pending replies between 500s
    concurrent_future = sampler.sample(HELD, num_samples=1).future()
    with pytest.raises(tinker.APITimeoutError):
        concurrent_future.result(timeout=8)  # the same clock across recoveries


def test_a_resend_waiting_for_a_send_slot_isnt_sent_past_the_limit(
    gw, sampler, monkeypatch
):
    from macrocosmos import post_training as tinker
    from macrocosmos.post_training import _loop

    monkeypatch.setattr(sampling_client, "_RETRY_BACKOFF_S", 0.05)
    sampler._gw.sample_timeout_s = 0.5

    async def one_slot():
        return asyncio.Semaphore(1)  # made on the SDK's loop

    slots = _loop.submit(one_slot()).result(5)
    sampler._gw._asends = slots
    gw.fail_next_samples = [("connection reset", True)]
    real = sampler._gw.arequest

    async def busy_when_it_failed(method, path, *args, **kw):
        reply = await real(method, path, *args, **kw)
        if method == "GET" and reply.get("results") is not None:
            # Another request takes the only slot until past the limit.
            await slots.acquire()
            asyncio.get_running_loop().call_later(1.0, slots.release)
        return reply

    monkeypatch.setattr(sampler._gw, "arequest", busy_when_it_failed)
    future = sampler.sample([1], num_samples=1)
    with pytest.raises(tinker.APITimeoutError, match="due to be sent again"):
        future.result(timeout=5)
    assert posts(gw) == 1  # the slot came free after the limit: nothing sent
    monkeypatch.setattr(sampler._gw, "arequest", real)
    sampler._gw.sample_timeout_s = None
    assert future.result(timeout=5).sequences  # waiting again sends it
    assert posts(gw) == 2


def test_a_named_resend_stopped_at_the_limit_keeps_its_batch_id(
    gw, service, monkeypatch
):
    import json

    from macrocosmos import post_training as tinker
    from macrocosmos.post_training import _http

    from .helpers import MODEL

    gw.client_config["client_batch_id"] = True  # the gateway takes batch_id
    monkeypatch.setattr(sampling_client, "_RETRY_BACKOFF_S", 0.05)
    monkeypatch.setattr(_http, "_backoff", lambda attempt: 1.0)
    sampler = service.create_sampling_client(base_model=MODEL)
    sampler._gw.sample_timeout_s = 0.4
    gw.fail_next_samples = [("connection reset", True)]
    real = sampler._gw.arequest

    async def lose_the_resends_reply(method, path, *args, **kw):
        reply = await real(method, path, *args, **kw)
        if method == "GET" and reply.get("results") is not None:
            gw.lose_reply_next.append(("POST", r"/v1/sampling"))
        return reply

    monkeypatch.setattr(sampler._gw, "arequest", lose_the_resends_reply)
    future = sampler.sample([1], num_samples=1)
    with pytest.raises(tinker.APITimeoutError):
        future.result(timeout=5)  # the gateway took the resend; its reply was lost
    monkeypatch.setattr(sampler._gw, "arequest", real)
    sampler._gw.sample_timeout_s = None
    assert future.result(timeout=5).sequences  # waiting again sends it again...
    first, resent, again = [
        json.loads(r.content)["batch_id"] for r in gw.calls("POST", r"/v1/sampling")
    ]
    assert resent == again != first  # ...under the same id: one batch, paid once
    assert len([h for h in gw.jobs if resent in h]) == 1


@pytest.mark.parametrize("wait", ["result", "await"])
def test_a_handled_sample_failure_can_be_collected(gw, sampler, wait):
    gw.fail_next_samples = [("bad prompt", False)] * 10
    refs = []
    for _ in range(10):
        future = sampler.sample([1], num_samples=1)
        refs.append(weakref.ref(future))
        with pytest.raises(post_training.PostTrainingError):
            if wait == "result":
                future.result()
            else:
                run(future.result_async())
        del future
    gc.collect()
    assert [r for r in refs if r() is not None] == []


def test_a_result_too_big_for_the_gateway_is_downloaded_from_its_link(
    gw, sampler, monkeypatch
):
    gw.store_results = True
    out = sampler.sample([1, 2, 3], num_samples=2).result()
    assert len(out.sequences) == 2 and all(seq.tokens for seq in out.sequences)
    [fetched] = gw.storage_requests
    assert "x-api-key" not in fetched.headers  # signed links never get the API key

    stored, good = gw._stored, {}

    def tampered(result):  # serves bytes that aren't what its sha256 says
        link = stored(result)
        key = link["result_url"].split("storage.test/")[1].split("?")[0]
        good[key] = gw.task_data[key]
        gw.task_data[key] = bytes([good[key][0] ^ 1]) + good[key][1:]
        return link

    gw._stored = tampered
    future = sampler.sample([1, 2, 3], num_samples=1)
    with pytest.raises(post_training.APIConnectionError, match="sha256"):
        future.result()  # a bad transfer: not final
    gw.task_data.update(good)
    assert len(future.result().sequences) == 1  # polled again, downloaded again

    gw._stored = stored
    monkeypatch.setattr(sampling_client, "MAX_STORED_RESULT_JSON_BYTES", 10)
    with pytest.raises(post_training.PostTrainingError, match="unpacks to"):
        sampler.sample([1, 2, 3], num_samples=1).result()
