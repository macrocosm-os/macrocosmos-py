"""Out of credit (402): work pauses until credit is added, as on Tinker."""

import asyncio
import json
import logging
import threading
import time

import pytest

from macrocosmos import post_training as tinker
from macrocosmos.post_training import _http
from macrocosmos.post_training.sampling_client import SAMPLE_BUSY_RETRIES

from .helpers import MODEL, client, datum

LOGGER = _http.__name__
ADAM = tinker.types.AdamParams(learning_rate=1e-4)


@pytest.fixture(autouse=True)
def quick_retries(monkeypatch):
    monkeypatch.setattr(_http, "BILLING_RETRY_S", 0.01)


@pytest.fixture
def trainer(service):
    return service.create_lora_training_client(MODEL).result()


def wait_until(check, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not check():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def in_thread(fn):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:  # noqa: BLE001 - reported to the test
            out["error"] = e

    # A daemon: if a regression makes it wait forever, the test fails, not hangs.
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, out


def within(fn, timeout=5.0):
    """fn()'s result, or its exception; fails the test if it takes over `timeout`."""
    thread, out = in_thread(fn)
    thread.join(timeout)
    assert not thread.is_alive(), f"still waiting after {timeout} s"
    if "error" in out:
        raise out["error"]
    return out["value"]


def lines(caplog, text):
    return [r for r in caplog.records if text in r.getMessage()]


def test_training_pauses_until_credit_is_added(gw, trainer, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    gw.out_of_credit = True
    thread, out = in_thread(
        lambda: trainer.forward_backward([datum(4)], "importance_sampling").result()
    )
    wait_until(lambda: len(gw.calls("POST", r".*/forward_backward")) >= 3)
    assert thread.is_alive()  # still paused, not failed

    gw.out_of_credit = False  # a top-up
    thread.join(5)
    assert "error" not in out and out["value"].metrics
    trainer.optim_step(ADAM).result()
    [step] = [json.loads(r.content) for r in gw.calls("POST", r".*/optim_step")]
    assert step["pending"] == 1  # the refused sends never reached the trainer
    [paused] = lines(caplog, "paused: this org is out of credit")
    assert "up to 60 min" in paused.getMessage()
    assert len(lines(caplog, "credit is back")) == 1


def test_parallel_samples_share_one_pause_and_one_log_line(gw, trainer, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.out_of_credit = True
    threads = [
        in_thread(lambda: sampler.sample([1, 2, 3], num_samples=1).result())
        for _ in range(5)
    ]
    wait_until(lambda: len(gw.calls("POST", r"/v1/sampling")) >= 10)

    gw.out_of_credit = False
    for thread, out in threads:
        thread.join(5)
        assert "error" not in out and out["value"].sequences
    assert len(lines(caplog, "paused:")) == 1
    assert len(lines(caplog, "credit is back")) == 1


def test_the_pause_ends_at_the_gateways_limit(gw, service, caplog):
    gw.client_config["billing_pause_max_s"] = 0.2
    # Opening reads the gateway's config: the limit is set before.
    trainer = service.create_lora_training_client(MODEL).result()
    gw.out_of_credit = True
    start = time.monotonic()
    with pytest.raises(tinker.BillingError, match="out of credit"):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    assert 0.2 <= time.monotonic() - start < 3
    assert len(lines(caplog, "giving up")) == 1

    # The same pause, still out of credit: no new hour, the next call fails at once.
    start = time.monotonic()
    with pytest.raises(tinker.BillingError):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    assert time.monotonic() - start < 0.1


def test_a_later_refusal_starts_a_new_pause(gw, service, monkeypatch):
    monkeypatch.setattr(_http, "BILLING_QUIET_S", 0.05)
    gw.client_config["billing_pause_max_s"] = 0.1
    # Opening reads the gateway's config: the limit is set before.
    trainer = service.create_lora_training_client(MODEL).result()
    gw.out_of_credit = True
    with pytest.raises(tinker.BillingError):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    time.sleep(0.1)  # quiet for longer than BILLING_QUIET_S
    start = time.monotonic()
    with pytest.raises(tinker.BillingError):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    assert time.monotonic() - start >= 0.1


def test_a_limit_of_zero_fails_at_once(gw, service):
    gw.client_config["billing_pause_max_s"] = 0
    # Opening reads the gateway's config: the limit is set before.
    trainer = service.create_lora_training_client(MODEL).result()
    gw.out_of_credit = True
    with pytest.raises(tinker.BillingError):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    assert len(gw.calls("POST", r".*/forward_backward")) == 1


def test_opening_a_session_without_credit_fails_at_once(gw, service):
    gw.out_of_credit = True
    with pytest.raises(tinker.BillingError, match="out of credit"):
        within(lambda: service.create_lora_training_client(MODEL))
    assert len(gw.calls("POST", r"/v1/sessions")) == 1


def test_creating_the_model_without_credit_fails_at_once_and_frees_the_session(
    gw, service
):
    gw.fail_next(None, 402)  # the session opens; its model is refused
    with pytest.raises(tinker.BillingError):
        within(lambda: service.create_lora_training_client(MODEL))
    assert len(gw.calls("POST", r"/v1/sessions/[^/]+/models")) == 1
    [session] = gw.sessions.values()
    assert session["state"] == "closed"


@pytest.mark.parametrize(
    "sent,limit",
    [(None, 3600.0), (120, 120.0), (0, 0.0), ("soon", 3600.0), (-1, 3600.0)],
)
def test_the_limit_comes_from_the_gateway_else_an_hour(gw, sent, limit):
    if sent is not None:
        gw.client_config["billing_pause_max_s"] = sent
    with client(gw) as service:
        assert service._gw._billing_pause_max_s() == limit


def test_a_cancelled_async_sample_is_never_sent_after_a_top_up(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.out_of_credit = True

    async def run():
        task = asyncio.ensure_future(sampler.sample_async([1, 2, 3], num_samples=1))
        while len(gw.calls("POST", r"/v1/sampling")) < 2:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    within(lambda: asyncio.run(run()))
    refused = len(gw.calls("POST", r"/v1/sampling"))
    gw.out_of_credit = False
    time.sleep(0.2)
    assert len(gw.calls("POST", r"/v1/sampling")) == refused  # nothing sent after


def test_paused_async_samples_dont_hold_up_another_clients_calls(
    gw, trainer, monkeypatch
):
    from .fake_gateway import FakeGateway

    # 200 samples retrying every 10 ms would be 20,000 requests a second to the
    # in-process gateway, on the SDK's one loop; production retries every 10 s.
    monkeypatch.setattr(_http, "BILLING_RETRY_S", 0.2)

    sampler = trainer.save_weights_and_get_sampling_client().result()
    funded_gw = FakeGateway()
    with client(funded_gw) as funded:
        funded_sampler = (
            funded.create_lora_training_client(MODEL)
            .result()
            .save_weights_and_get_sampling_client()
            .result()
        )
        gw.out_of_credit = True

        async def run():
            paused = [
                asyncio.ensure_future(sampler.sample_async([1], num_samples=1))
                for _ in range(200)  # more than the shared pool's 128 threads
            ]
            await asyncio.sleep(0.2)
            done = await funded_sampler.sample_async([1], num_samples=1)
            for task in paused:
                task.cancel()
            await asyncio.gather(*paused, return_exceptions=True)
            return done

        assert within(lambda: asyncio.run(run()), timeout=15).sequences


def test_a_short_wait_on_a_paused_resend_times_out_and_a_later_one_carries_on(
    gw, trainer
):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]
    future = sampler.sample([1, 2, 3], num_samples=1)
    gw.out_of_credit = True  # the resend will be refused
    start = time.monotonic()
    with pytest.raises(tinker.APITimeoutError, match="wait again"):
        within(lambda: future.result(timeout=2.5))
    assert time.monotonic() - start < 4  # the wait's own timeout, not the pause's
    gw.out_of_credit = False
    assert within(lambda: future.result()).sequences  # not a cached BillingError


def test_any_accepted_write_ends_the_pause(gw, service, monkeypatch):
    monkeypatch.setattr(_http, "BILLING_QUIET_S", 60.0)
    gw.client_config["billing_pause_max_s"] = 0.2
    # Opening reads the gateway's config: the limit is set before.
    trainer = service.create_lora_training_client(MODEL).result()
    gw.out_of_credit = True
    with pytest.raises(tinker.BillingError):  # the pause runs out
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    gw.out_of_credit = False
    trainer.forward_backward([datum(4)], "importance_sampling").result()  # funded
    gw.out_of_credit = True  # runs out again, well inside BILLING_QUIET_S
    start = time.monotonic()
    with pytest.raises(tinker.BillingError):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    assert time.monotonic() - start >= 0.2  # a new pause, not the spent one


def test_a_billing_hold_raises_at_once(gw, trainer):
    gw.credit_detail = "this org's billing is on hold pending review; contact support"
    gw.out_of_credit = True
    with pytest.raises(tinker.BillingError, match="contact support"):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))
    assert len(gw.calls("POST", r".*/forward_backward")) == 1


def test_a_402_on_the_client_config_raises_instead_of_hanging(gw, service):
    gw.config_status = 402  # a custom gateway; ours never refuses this route
    trainer = service.create_lora_training_client(MODEL).result()
    with pytest.raises(tinker.BillingError):
        within(lambda: trainer.forward_backward([datum(4)], "importance_sampling"))


def sampled_prompts(gw):
    return [
        json.loads(r.content)["prompts"][0]["prompt_tokens"]
        for r in gw.calls("POST", r"/v1/sampling")
    ]


def test_a_cancelled_async_sample_paused_on_a_resend_sends_nothing_more(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]

    async def run():
        task = asyncio.ensure_future(sampler.sample_async([1, 2, 3], num_samples=1))
        while len(gw.calls("POST", r"/v1/sampling")) < 1:
            await asyncio.sleep(0.01)
        gw.out_of_credit = True  # the resend, after the failure, is refused
        while len(gw.calls("POST", r"/v1/sampling")) < 3:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    within(lambda: asyncio.run(run()))
    sent = len(gw.calls("POST", r"/v1/sampling"))
    gw.out_of_credit = False
    time.sleep(0.3)
    assert len(gw.calls("POST", r"/v1/sampling")) == sent


def test_samples_paused_on_a_resend_dont_hold_up_another_client(
    gw, trainer, monkeypatch
):
    from .fake_gateway import FakeGateway

    # As in the test above: 150 samples retrying every 10 ms swamp the one
    # loop on a slow CI runner; production retries every 10 s.
    monkeypatch.setattr(_http, "BILLING_RETRY_S", 0.2)
    sampler = trainer.save_weights_and_get_sampling_client().result()
    n = 150  # more than the shared pool's 128 threads
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)] * n
    funded_gw = FakeGateway()
    with client(funded_gw) as funded:
        funded_sampler = (
            funded.create_lora_training_client(MODEL)
            .result()
            .save_weights_and_get_sampling_client()
            .result()
        )

        async def run():
            paused = [
                asyncio.ensure_future(sampler.sample_async([1], num_samples=1))
                for _ in range(n)
            ]
            while len(gw.calls("POST", r"/v1/sampling")) < n:
                await asyncio.sleep(0.01)
            gw.out_of_credit = True
            while len(gw.calls("POST", r"/v1/sampling")) < 3 * n:  # resends refused
                await asyncio.sleep(0.01)
            start = time.monotonic()
            done = await funded_sampler.sample_async([1], num_samples=1)
            took = time.monotonic() - start
            for task in paused:
                task.cancel()
            await asyncio.gather(*paused, return_exceptions=True)
            return done, took

        done, took = within(lambda: asyncio.run(run()), timeout=15)
        # Not held up: well under the 15 s the paused samples could take.
        assert done.sequences and took < 5


def test_a_pause_resends_the_prompt_as_it_was_first_sent(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.out_of_credit = True
    prompt = [11, 22, 33]
    tokens = iter([5, 6, 7])

    async def run():
        reused = asyncio.ensure_future(sampler.sample_async(prompt, num_samples=1))
        consumed = asyncio.ensure_future(sampler.sample_async(tokens, num_samples=1))
        while len(gw.calls("POST", r"/v1/sampling")) < 4:
            await asyncio.sleep(0.01)
        prompt[:] = [99]  # the caller reuses its list during the pause
        gw.out_of_credit = False
        return await reused, await consumed

    within(lambda: asyncio.run(run()))
    sent = sampled_prompts(gw)
    assert {tuple(p) for p in sent} == {(11, 22, 33), (5, 6, 7)}


def test_a_pause_reads_the_config_off_the_event_loop(gw, service):
    gw.config_delay_s = 0.3
    with client(gw, max_request_bytes=1 << 20, max_inflight_bytes=0) as overridden:
        trainer = overridden.create_lora_training_client(MODEL).result()
        sampler = trainer.save_weights_and_get_sampling_client().result()
        gw.out_of_credit = True

        async def run():
            task = asyncio.ensure_future(sampler.sample_async([1], num_samples=1))
            lags = []
            for _ in range(30):  # an unrelated 10 ms timer, while the pause starts
                start = time.monotonic()
                await asyncio.sleep(0.01)
                lags.append(time.monotonic() - start)
            gw.out_of_credit = False
            await task
            return max(lags)

        assert within(lambda: asyncio.run(run())) < 0.15
        assert len(gw.calls("GET", r"/v1/client/config")) >= 1  # read for the pause


def test_a_402_on_the_config_isnt_retried_as_a_sampling_refusal(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    reads = len(gw.calls("GET", r"/v1/client/config"))
    gw._config = None
    sampler._gw._config = None  # not read yet, as in a fresh client
    gw.config_status = 402
    with pytest.raises(tinker.BillingError):
        within(lambda: asyncio.run(sampler.sample_async([1], num_samples=1)))
    assert len(gw.calls("GET", r"/v1/client/config")) == reads + 1
    assert len(gw.calls("POST", r"/v1/sampling")) == 0


def sampling_posts(gw):
    return len(gw.calls("POST", r"/v1/sampling"))


def test_cancelling_during_a_429_backoff_sends_nothing_more(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next(402, 429)  # refused for credit, then turned away while busy

    async def run():
        task = asyncio.ensure_future(sampler.sample_async([1], num_samples=1))
        while sampling_posts(gw) < 2:
            await asyncio.sleep(0.01)
        task.cancel()  # during the 429's backoff
        with pytest.raises(asyncio.CancelledError):
            await task

    within(lambda: asyncio.run(run()))
    time.sleep(1.5)  # past the backoff; the gateway would take a sample now
    assert sampling_posts(gw) == 2
    assert not [j for j in gw.jobs if j.startswith("batch")]


def test_cancelling_during_a_sampler_failure_backoff_sends_nothing_more(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.fail_next_samples = [("vllm load_lora_adapter failed: reset", True)]

    async def run():
        task = asyncio.ensure_future(sampler.sample_async([1], num_samples=1))
        while not gw.calls("GET", r"/v1/sampling/.+"):
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)  # the failure is in; its 1 s backoff has begun
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    within(lambda: asyncio.run(run()))
    time.sleep(1.5)
    assert sampling_posts(gw) == 1


def test_awaiting_sample_pauses_without_blocking_the_callers_event_loop(gw, trainer):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    gw.out_of_credit = True

    async def run():
        sample = asyncio.ensure_future(sampler.sample([1], num_samples=1))
        lags = []
        while sampling_posts(gw) < 3:  # refused, paused, sent again
            start = time.monotonic()
            await asyncio.sleep(0.01)
            lags.append(time.monotonic() - start)
        gw.out_of_credit = False
        return await sample, max(lags)

    done, lag = within(lambda: asyncio.run(run()))
    assert done.sequences and lag < 0.1


def test_retries_count_across_pauses_in_sample_async_as_in_sample(
    gw, trainer, no_backoff
):
    sampler = trainer.save_weights_and_get_sampling_client().result()
    pattern = (429, 402) * (SAMPLE_BUSY_RETRIES + 2)
    gw.fail_next(*pattern)
    with pytest.raises(tinker.RateLimitError):
        within(lambda: sampler.sample([1], num_samples=1).result())
    sync_posts = sampling_posts(gw)
    gw._fail_next.clear()

    gw.fail_next(*pattern)
    with pytest.raises(tinker.RateLimitError):
        within(lambda: asyncio.run(sampler.sample_async([1], num_samples=1)))
    # Every 429 but the last is retried; each 402 between them is a pause.
    assert sampling_posts(gw) - sync_posts == sync_posts == 2 * SAMPLE_BUSY_RETRIES + 1
