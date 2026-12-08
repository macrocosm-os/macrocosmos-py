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
