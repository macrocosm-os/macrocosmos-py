"""Sampling runs on the SDK's own event loop, as on Tinker: `sample()` returns at
once, and awaiting it holds no thread."""

import asyncio
import threading
import time

import pytest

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


def sample_polls(gw):
    return {r.url.path for r in gw.calls("GET", r"/v1/sampling/.+")}


def test_recovering_from_a_failed_poll_doesnt_block_the_callers_loop(
    gw, sampler, monkeypatch
):
    from macrocosmos import post_training as tinker
    from macrocosmos.post_training import _http

    # Only the HTTP retry backoff: `no_backoff` would also skip the slow send below.
    monkeypatch.setattr(_http, "_backoff", lambda _attempt: 0.0)

    gw.fail_next(None, *([502] * 5))  # the sample is taken; its poll fails for good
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


def test_a_queued_sample_keeps_waiting_while_the_sampler_finishes_others(gw, sampler):
    sampler._gw.sample_timeout_s = 0.5
    gw.hold_next_sample = True
    queued = sampler.sample([1], num_samples=1)  # the back of a long queue
    start = time.monotonic()
    while time.monotonic() - start < 1.5:  # three timeouts' worth, the queue moving
        assert sampler.sample([2], num_samples=1).result(timeout=5).sequences
        time.sleep(0.1)
    gw.release_samples()
    assert queued.result(timeout=10).sequences  # never timed out
    assert time.monotonic() - start > 1.5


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
