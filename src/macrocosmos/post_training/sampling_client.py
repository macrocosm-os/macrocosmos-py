from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import io
import json
import logging
import re
import secrets
import threading
import time
import uuid
import weakref
import zlib
from typing import Any, Awaitable, Callable, Dict, Generator, List, Optional, Tuple

from . import _loop
from ._http import DEFAULT_SAMPLE_TIMEOUT_S  # noqa: F401 - it lived here; still importable
from ._http import SAMPLE_TIMEOUT_ENV, Gateway, encode
from .errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    NotSupportedError,
    PayloadTooLargeError,
    PostTrainingError,
    RequestFailedError,
    refused_field,
    unsupported,
)
from .futures import _TRANSIENT, MAX_POLL_DELAY_S, APIFuture
from .images import IMAGE_TOKEN, image_chunk
from .rest_client import fetch_tokenizer_source
from .tokenizer import Tokenizer, load_tokenizer, token_id
from .types import (
    ImageChunk,
    SampledSequence,
    SampleResponse,
    SamplingParams,
    to_ints,
    to_wire,
)

#: After this long without results, say once why it may be slow.
SLOW_SAMPLE_NOTICE_S = 30.0
#: Then again this often while a sample still waits, so a stuck one isn't silent.
SLOW_SAMPLE_REPEAT_S = 300.0
#: How many samples one sampler has in flight at once, as on Tinker; more wait.
SAMPLE_MAX_IN_FLIGHT = 2000
#: How many times a sample that failed with a retryable error is sent again.
SAMPLE_RETRIES = 3
_RETRY_BACKOFF_S = 1.0  # then 2 s, then 4 s
#: How many times a sampling send or result check is retried, up from the 4 other
#: calls get, so a busy gateway (429, 503) is waited out: with a 10 s
#: `Retry-After` and its jitter, 5 to 7.5 minutes. A result check, a read, also
#: retries 502, 504 and dropped connections this often; a send doesn't.
SAMPLE_BUSY_RETRIES = 30
# The most a stored result may unpack to: bounds memory on a corrupt or hostile file.
# A 262k-token sample is about 5 MiB of JSON.
MAX_STORED_RESULT_JSON_BYTES = 2 << 30
# When the gateway doesn't say whether a failure is `retryable`, these errors from a
# sampler's own infrastructure are treated as retryable.
_TRANSIENT_SAMPLER_ERROR = re.compile(r"connection reset|vllm.*failed", re.IGNORECASE)


logger = logging.getLogger(__name__)


class SamplingClient:
    """Samples from a session's model on Macrocosmos GPUs. Tinker's `SamplingClient`.

    Made by `TrainingClient.save_weights_and_get_sampling_client()` or
    `PostTrainingClient.create_sampling_client()`.

    It samples with the adapter the session currently serves; see
    `save_weights_and_get_sampling_client` for what that means after a save.
    """

    def __init__(
        self,
        gateway: Gateway,
        session_id: str,
        *,
        base_model: str,
        model_path: Optional[str] = None,
        version: Optional[int] = None,
        tokenizer_id: Optional[str] = None,
        tokenizer_revision: Optional[str] = None,
    ) -> None:
        self._gw = gateway
        self.session_id = session_id
        self.base_model = base_model
        self.model_path = model_path
        self.version = version
        """Which save this sampler samples (`adapters/rollout-{version}`), or None for
        the session's newest; `SampleResponse.policy_version` says which answered."""
        # The tokenizer's Hub repo and revision. None (a base model's sampler):
        # the first `get_tokenizer()` asks the gateway.
        self._tokenizer_source: Optional[Tuple[str, Optional[str]]] = (
            (tokenizer_id, tokenizer_revision) if tokenizer_id else None
        )
        # When the next "sampling has waited" notice may be logged (monotonic).
        self._next_slow_notice = 0.0
        self._limit: Optional[asyncio.Semaphore] = None
        # When a sample of this sampler last finished: the sample timeout counts
        # from here, so a queue that's moving never times out (Tinker's rule).
        self._last_progress = time.monotonic()

    def sample(
        self, prompt: Any, num_samples: int = 1, *args: Any, **kw: Any
    ) -> APIFuture[SampleResponse]:
        """Sample `num_samples` completions of `prompt`, a `ModelInput` or token ids.

        As on Tinker, it returns at once: the sample is sent and waited for on
        the SDK's own event loop. `.result()` waits for it; `await` waits
        without holding a thread, and cancelling the await cancels the sample.
        Takes Tinker's arguments: `sampling_params`, then the prompt-logprob
        options. `include_prompt_logprobs=True` fills the response's
        `prompt_logprobs`, one per prompt token (None for the first); the others
        (top-k, targets, last-n) aren't supported yet and raise `NotSupportedError`.
        Each sequence comes back with its tokens' logprobs, which RL losses need.

        A prompt may hold images (`image_chunk()`). The first one loads the model's
        tokenizer, as `get_tokenizer()` does; prompt logprobs aren't available for it.
        """
        body = self._request_body(prompt, num_samples, *args, **kw)
        return _SampleFuture(self, body, label=f"sample({num_samples})")

    def _request_body(
        self,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: Optional[SamplingParams] = None,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
        topk_sample_logprobs: int = 0,
        target_prompt_logprobs: Any = None,
        prompt_alt_tokens_k: int = 0,
        prompt_logprobs_last_n: Optional[int] = None,
        *,
        record_stability_info: bool = False,  # accepted, as older Tinker clients pass it
    ) -> Dict[str, Any]:
        """The /v1/sampling request for `sample`'s arguments, built once: every
        send of this sample sends it, whatever the caller does to `prompt` since."""
        asked = {
            "topk_prompt_logprobs": topk_prompt_logprobs,
            "topk_sample_logprobs": topk_sample_logprobs,
            "target_prompt_logprobs": target_prompt_logprobs is not None,
            "prompt_alt_tokens_k": prompt_alt_tokens_k,
            "prompt_logprobs_last_n": prompt_logprobs_last_n is not None,
        }
        unsupported = [k for k, v in asked.items() if v]
        if unsupported:
            raise NotSupportedError(
                f"sample() doesn't support {', '.join(sorted(unsupported))} yet"
            )
        tokens, images = to_wire(prompt, self._image_token)
        entry: Dict[str, Any] = {
            "prompt_tokens": tokens,
            "n": num_samples,
            "logprobs": True,
            **_sampling_options(sampling_params),
        }
        if images:
            if include_prompt_logprobs:
                raise NotSupportedError(
                    "prompt logprobs (include_prompt_logprobs, compute_logprobs) are "
                    "not supported for a prompt with images"
                )
            entry["images"] = images
        context = entry.get("max_context_length")
        if context is not None and context <= len(entry["prompt_tokens"]):
            raise ValueError(
                f"max_context_length {context} leaves no room for a completion "
                f"after the {len(entry['prompt_tokens'])}-token prompt"
            )
        if include_prompt_logprobs:
            entry["prompt_logprobs"] = True
        body: Dict[str, Any] = {"session_id": self.session_id, "prompts": [entry]}
        # A sampler made from a save asks for that save; otherwise the session's
        # newest save answers.
        # `SampleResponse.policy_version` says which one it was.
        if self.version is not None:
            body["adapter_version"] = self.version
        return body

    async def sample_async(
        self,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: Optional[SamplingParams] = None,
        *args: Any,
        **kw: Any,
    ) -> SampleResponse:
        """`await sampler.sample(...)`, which Tinker 0.41 recommends instead."""
        return await self.sample(prompt, num_samples, sampling_params, *args, **kw)

    def compute_logprobs(
        self, prompt: Any, prompt_logprobs_last_n: Optional[int] = None
    ) -> APIFuture[List[Optional[float]]]:
        """The model's logprob of each token of `prompt` given the ones before it, as
        on Tinker: one per token, None for the first. What a teacher scores a
        student's tokens with in distillation. It samples one token to get them.

        `prompt_logprobs_last_n` (1 to `len(prompt) - 1`) keeps only the last N:
        earlier entries are None, as on Tinker. Unlike Tinker, the whole prompt is
        still scored, so it saves no compute. Awaiting the future, cancelling the
        await and asking again after a network error work as for `sample`."""
        body = self._request_body(prompt, 1, _ONE_TOKEN, include_prompt_logprobs=True)
        last_n = _last_n(prompt, prompt_logprobs_last_n)
        return _LogprobsFuture(self, body, last_n, label="compute_logprobs")

    async def compute_logprobs_async(
        self, prompt: Any, prompt_logprobs_last_n: Optional[int] = None
    ) -> List[Optional[float]]:
        """`await sampler.compute_logprobs(prompt, prompt_logprobs_last_n)`."""
        return await self.compute_logprobs(prompt, prompt_logprobs_last_n)

    def get_tokenizer(self) -> Tokenizer:
        """The base model's tokenizer, loaded locally from the Hugging Face Hub:
        the repo and revision the gateway names for the model. A base model's
        sampler asks the gateway on the first call, so make it before the client
        is closed."""
        return load_tokenizer(*self._tokenizer_repo())

    def _tokenizer_repo(self) -> Tuple[str, Optional[str]]:
        """The Hub repo and revision the gateway names for the model's tokenizer (and
        its image settings); a base model's sampler asks the gateway once."""
        if self._tokenizer_source is None:
            self._tokenizer_source = fetch_tokenizer_source(self._gw, self.base_model)
        return self._tokenizer_source

    def image_chunk(self, image: Any) -> ImageChunk:
        """An image for a prompt or a datum: a PNG or JPEG file's bytes or path, or a
        Pillow image. Its `expected_tokens` is what the base model reads it as, worked
        out from the image's size and the model's settings on the Hugging Face Hub.

        In a prompt it goes where the model's chat format puts images, on Qwen between
        `<|vision_start|>` and `<|vision_end|>`; `utils.render_prompt` does that."""
        return image_chunk(image, self.base_model, *self._tokenizer_repo())

    def _image_token(self) -> int:
        """The placeholder token an image's place in a prompt is filled with."""
        return token_id(
            self.get_tokenizer(),
            IMAGE_TOKEN,
            f"{self.base_model} doesn't take images",
        )

    def get_base_model(self) -> str:
        return self.base_model

    async def get_base_model_async(self) -> str:
        return self.base_model

    def get_telemetry(self) -> None:
        """None: this client sends no telemetry."""
        return None

    # Tinker's ways to share a sampler with other processes; not needed here yet.
    get_sampler_handle = unsupported("sharing a sampler with other processes")
    from_sampler_handle = staticmethod(
        unsupported("sharing a sampler with other processes")
    )
    create = staticmethod(
        unsupported("SamplingClient.create; use create_sampling_client")
    )

    # On Tinker, `create_sampling_client` returns a future of the client:
    # `.result()`, `await` and `.coroutine()` give the client. Ours is ready at
    # once, so it is that future too, already done.

    def result(self, timeout: Optional[float] = None) -> "SamplingClient":
        return self

    def done(self) -> bool:
        return True

    async def result_async(self, timeout: Optional[float] = None) -> "SamplingClient":
        return self

    def __await__(self) -> Generator[Any, None, "SamplingClient"]:
        return self.result_async().__await__()

    async def coroutine(self) -> "SamplingClient":
        return self

    def future(self) -> "concurrent.futures.Future[SamplingClient]":
        done: "concurrent.futures.Future[SamplingClient]" = concurrent.futures.Future()
        done.set_result(self)
        return done

    def __repr__(self) -> str:
        return f"SamplingClient(session={self.session_id!r}, model_path={self.model_path!r})"

    async def _run(
        self, body: Dict[str, Any], attempt: Dict[str, Any]
    ) -> SampleResponse:
        """One sample, start to finish, on the SDK's event loop: send it (waiting
        out a credit pause), wait for its result, and send it again after a
        retryable failure, up to `SAMPLE_RETRIES` times with backoff. Each send
        writes its own results, so a retry never mixes with the failed one.
        Samples from another save than this sampler's are an error, never
        returned. `attempt` carries on across runs: a run that timed out polling
        is started again by the next wait, without sending again."""
        if attempt.get("error") is not None:
            raise attempt["error"]
        async with self._in_flight():
            # This wait's start, for the no-progress limit (see `_time_left`).
            # `.future()` recovering from a network error keeps the clock it had.
            started = attempt.get("started") if attempt.pop("keep_clock", 0) else None
            if started is None:
                started = time.monotonic()
            attempt["started"] = started
            if attempt["handle"] is None:
                try:
                    await self._check_size(body)
                    attempt["handle"] = await self._send(body, attempt)
                except Exception as e:
                    # Never sent again: it may have been taken, or was refused for good.
                    attempt["error"] = refused = _unsupported_field(e)
                    if refused is e:
                        raise
                    raise refused from e
                attempt["replied_at"] = time.monotonic()
            while True:
                retry_at = attempt.get("retry_at")
                if retry_at is not None:
                    # The limit holds through the backoff and any Retry-After:
                    # past it, nothing is sent; the next wait sends it, no
                    # earlier than the gateway allows.
                    await self._sleep_until(
                        retry_at, attempt["handle"], started, resending=True
                    )
                    await self._resend(body, attempt, started)
                    attempt["retry_at"] = None
                    attempt["retries"] += 1
                    attempt["replied_at"] = time.monotonic()
                handle = attempt["handle"]
                result = await self._poll(attempt, started)
                policy_version = result.get("policy_version")
                if result.get("state") != "done":
                    error, retryable = result.get("error"), _retryable(result)
                elif self.version is not None and policy_version not in (
                    None,
                    self.version,
                ):
                    # A sampler serves the newest save it has loaded, so this one
                    # won't come back: fail now rather than pay for retries.
                    error = (
                        f"save {self.version} was asked for, save {policy_version} "
                        "answered (samplers serve a session's newest save); sample "
                        "with a sampler for the newest save"
                    )
                    retryable = False
                else:
                    # A good sample: the queue is moving, so every wait of this
                    # sampler starts its clock again. Failed ones don't count.
                    self._last_progress = time.monotonic()
                    return _response(result)
                if not retryable or attempt["retries"] >= SAMPLE_RETRIES:
                    tries = (
                        f" after {attempt['retries'] + 1} tries"
                        if attempt["retries"]
                        else ""
                    )
                    attempt["error"] = RequestFailedError(
                        f"sampling failed{tries}: {error}",
                        handle=handle,
                        retryable=retryable,
                    )
                    raise attempt["error"]
                attempt["retry_at"] = (
                    time.monotonic() + _RETRY_BACKOFF_S * 2 ** attempt["retries"]
                )

    def _in_flight(self) -> asyncio.Semaphore:
        # Made on the SDK's loop, where every sample runs.
        if self._limit is None:
            self._limit = asyncio.Semaphore(SAMPLE_MAX_IN_FLIGHT)
        return self._limit

    async def _check_size(self, body: Dict[str, Any]) -> None:
        limit = self._gw.known_limit("max_request_bytes")
        if limit is None:  # the gateway's config, read once: off the loop
            limit = await asyncio.get_running_loop().run_in_executor(
                None, lambda: self._gw.max_request_bytes
            )
        if len(encode(body)) > limit:
            prompt = body["prompts"][0]
            tokens = len(prompt["prompt_tokens"])
            images = (
                f" and {len(prompt['images'])} images" if "images" in prompt else ""
            )
            raise PayloadTooLargeError(
                f"a prompt of {tokens} tokens{images} is over the {limit:,}-byte "
                "request limit",
                status_code=413,
            )

    async def _send(
        self,
        body: Dict[str, Any],
        attempt: Dict[str, Any],
        wait: Optional[Callable[[float], Awaitable[None]]] = None,
        ready: Optional[Callable[[], None]] = None,
    ) -> str:
        # Each send is a paid sampling call. When the gateway takes the client's
        # `batch_id`, each send names its batch (a fresh id, so a resend after a
        # failed result never lands on the failed one's keys), and a send whose
        # reply was lost goes again under the same id: the gateway hands back the
        # same batch, sampled and billed once. The id is kept on the attempt until
        # a send gets its handle, so one stopped at the sample timeout goes again
        # under it too. Otherwise it is never sent blindly again: a failed one is
        # sent again only by `_run`, once its result says so.
        named = await self._takes_batch_id()
        if named:
            batch_id = attempt.setdefault("batch_id", secrets.token_hex(16))
            body = {**body, "batch_id": batch_id}
        reply = await self._gw.arequest(
            "POST",
            "/sampling",
            body,
            idempotent=named,
            # Only turned away: the gateway spots a resent batch only on the
            # replica that took it, so after a 502, 504 or a lost reply a resend
            # landing on another one samples it again (billed once). Those get
            # the usual few retries.
            busy_retries=SAMPLE_BUSY_RETRIES,
            wait=wait,
            ready=ready,
        )
        if isinstance(reply, dict) and isinstance(reply.get("handle"), str):
            attempt.pop("batch_id", None)  # sent: the next send is a new batch
            if named and f".{body['batch_id']}." not in reply["handle"]:
                # This replica dropped the id (an older build behind the same
                # address): a resend there would sample and pay twice.
                self._gw.turn_off("client_batch_id", f"handle {reply['handle']}")
            return reply["handle"]
        raise PostTrainingError(
            f"sampling: the gateway's reply has no job handle: {reply!r:.200}"
        )

    async def _takes_batch_id(self) -> bool:
        known = self._gw.known_support("client_batch_id")
        if known is not None:
            return known
        # The config is read once, with a blocking request: off the loop.
        return await asyncio.get_running_loop().run_in_executor(
            None, self._gw.supports, "client_batch_id"
        )

    async def _resend(
        self, body: Dict[str, Any], attempt: Dict[str, Any], started: float
    ) -> None:
        """Send a failed sample again. If that fails, the sample ends here: the
        gateway may have taken it anyway, and sending it again could pay twice.
        Turned away (429, 503, a credit pause), it waits as the gateway asks,
        within the no-progress limit; past the limit it raises the timeout and
        keeps the gateway's earliest retry time for the next wait."""
        handle = attempt["handle"]

        async def wait_out(seconds: float) -> None:
            attempt["retry_at"] = time.monotonic() + seconds
            await self._sleep_until(
                attempt["retry_at"], handle, started, resending=True
            )

        def in_time() -> None:
            # A send slot can come free after the limit: send nothing then.
            limit = self._gw.sample_timeout_s
            if limit is not None and self._time_left(started, limit) <= 0:
                raise self._timed_out(handle, started, limit, True)

        try:
            attempt["handle"] = await self._send(body, attempt, wait_out, in_time)
        except APITimeoutError:
            raise  # the limit, while turned away: not a failure of the sample
        except Exception as e:
            # A typed refusal (402 past the pause, 422...) is kept as is; anything
            # that would otherwise be retried (5xx, 429 after its retries) ends as
            # a RequestFailedError, so nothing asks again.
            definite = isinstance(e, APIStatusError) and not isinstance(
                e, (InternalServerError, RateLimitError)
            )
            failed = (
                e
                if definite
                else RequestFailedError(
                    f"sampling failed, and sending it again failed too: {e}",
                    handle=handle,
                )
            )
            attempt["handle"] = None
            attempt["error"] = failed
            raise failed from (None if definite else e)

    async def _poll(self, attempt: Dict[str, Any], started: float) -> Dict[str, Any]:
        """The one prompt's result, once the gateway has it. Gives up when no
        sample of this sampler has finished for the client's sample timeout
        (`sample_timeout=`, 2 hours by default; None: no limit) and this one has
        waited that long too: Tinker's no-progress rule."""
        handle = attempt["handle"]
        # Said on its own timer, so a GET that hangs doesn't keep it quiet.
        notices = asyncio.ensure_future(self._tell_while_waiting(handle, started))
        try:
            return await self._poll_results(attempt, handle, started)
        finally:
            notices.cancel()

    async def _tell_while_waiting(self, handle: str, started: float) -> None:
        """Log that a sample is still waiting after SLOW_SAMPLE_NOTICE_S, then
        every SLOW_SAMPLE_REPEAT_S, until it's cancelled (the poll ended)."""
        await asyncio.sleep(max(0.0, started + SLOW_SAMPLE_NOTICE_S - time.monotonic()))
        while True:
            self._tell_slow(time.monotonic() - started, handle)
            await asyncio.sleep(max(SLOW_SAMPLE_REPEAT_S, 0.01))

    async def _poll_results(
        self, attempt: Dict[str, Any], handle: str, started: float
    ) -> Dict[str, Any]:
        delay = 0.2
        while True:
            # A 410 (`ResultGoneError`): the gateway returned these results once and
            # has since released them, so the answer never reached us. It is raised,
            # not sampled again: a new batch is charged again and samples other
            # tokens, so whether to buy one is the caller's choice.
            reply = await self._get_result(handle, started)
            attempt["replied_at"] = time.monotonic()  # the gateway answered
            if reply.get("results") is not None:
                [result] = reply["results"]
                # Downloaded before the release, so a retry still gets the link.
                if result.get("result_url"):
                    result = await asyncio.to_thread(self._stored, result)
                self._gw.release(f"/sampling/{handle}")  # it's here
                return result
            await self._sleep_until(time.monotonic() + delay, handle, started)
            delay = min(delay * 1.5, MAX_POLL_DELAY_S)

    def _stored(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """A result too big for the gateway to hand back inline: gzipped JSON at
        `result_url`, a signed link valid for an hour, checked against
        `result_bytes` and `result_sha256`. A download that doesn't match is a
        bad transfer, so transient: the batch isn't released yet, and the next
        `.result()` polls again for a fresh link and downloads it again."""
        size = result.get("result_bytes")
        sized = isinstance(size, int) and size > 0  # an older gateway gives none
        buffer = io.BytesIO()
        url = result["result_url"]
        digest = self._gw.fetch_into(url, buffer, **({"limit": size} if sized else {}))
        where, data = url.split("?")[0], buffer.getvalue()
        got = len(data)
        if sized and got != size:
            raise APIConnectionError(f"downloading {where}: {got} of {size} bytes")
        if digest != result.get("result_sha256"):
            raise APIConnectionError(f"downloading {where}: doesn't match its sha256")
        try:
            body = json.loads(_gunzip(data, MAX_STORED_RESULT_JSON_BYTES))
            return {"index": result.get("index"), "state": "done", **body}
        except (zlib.error, ValueError, TypeError) as e:
            # It was stored like this, so not the transfer's fault: final.
            raise PostTrainingError(f"{where} isn't a sampling result: {e}") from e

    async def _get_result(self, handle: str, started: float) -> Dict[str, Any]:
        """One GET of the result, with its own retries, given up only at the
        no-progress limit. A sibling finishing moves the limit without
        restarting the GET (so its retries keep their Retry-After waits), and
        cancelling the caller cancels it: `asyncio.wait`, unlike `wait_for` on
        Python < 3.12, never trades a cancellation for a result."""
        get = self._gw.arequest(
            "GET", f"/sampling/{handle}", retries=SAMPLE_BUSY_RETRIES
        )
        limit = self._gw.sample_timeout_s
        if limit is None:
            return await get
        if self._time_left(started, limit) <= 0:
            get.close()  # never started
            raise self._timed_out(handle, started, limit)
        task = asyncio.ensure_future(get)
        try:
            while True:
                await asyncio.wait({task}, timeout=self._time_left(started, limit))
                if task.done():
                    return task.result()
                if self._time_left(started, limit) <= 0:
                    raise self._timed_out(handle, started, limit)
        finally:
            if not task.done():
                task.cancel()

    async def _sleep_until(
        self, until: float, handle: str, started: float, *, resending: bool = False
    ) -> None:
        """Sleep until `until`, or raise the no-progress timeout if the limit
        comes first."""
        while True:
            pause = until - time.monotonic()
            limit = self._gw.sample_timeout_s
            if limit is not None:
                left = self._time_left(started, limit)
                if left <= 0:
                    raise self._timed_out(handle, started, limit, resending)
                pause = min(pause, left)  # then check again: a sibling may move it
            if pause <= 0:
                return
            await asyncio.sleep(pause)

    def _time_left(self, started: float, limit: float) -> float:
        """Seconds until the no-progress limit: from the later of when this wait
        began and when a sample of this sampler last finished."""
        return limit - (time.monotonic() - max(started, self._last_progress))

    def _timed_out(
        self, handle: str, started: float, limit: float, resending: bool = False
    ) -> APITimeoutError:
        idle = time.monotonic() - max(started, self._last_progress)
        # The gateway only says "not finished": it can't tell queued from
        # generating, so neither can this message.
        state = (
            "This one failed on a sampler and is due to be sent again; waiting "
            "again sends it."
            if resending
            else "The gateway hasn't reported this one finished or failed: it may "
            "still be queued for a sampler or generating a long answer. Wait again "
            "to keep waiting for it."
        )
        return APITimeoutError(
            f"sampling {handle}: no sample from this sampler has finished in "
            f"{idle:.0f}s (the sample timeout is {limit:g}s). {state} Raise the "
            f"limit with sample_timeout= or {SAMPLE_TIMEOUT_ENV} (0: no limit)."
        )

    def _tell_slow(self, waited: float, handle: str) -> None:
        # The gateway only says "not finished", so this can't tell a busy sampler
        # from one that's starting; say both. Once per sampler at a time, then
        # every SLOW_SAMPLE_REPEAT_S while a sample still waits.
        now = time.monotonic()
        if now >= self._next_slow_notice:
            self._next_slow_notice = now + SLOW_SAMPLE_REPEAT_S
            limit = self._gw.sample_timeout_s
            logger.warning(
                "sampling in session %s has waited %.0fs (sample %s): it may be "
                "queued behind other requests, waiting for a sampler GPU to start "
                "(several minutes), or generating a long answer. Still waiting, %s.",
                self.session_id,
                waited,
                handle,
                "with no limit" if limit is None else f"up to {limit:g}s",
            )


class _SampleFuture(APIFuture[SampleResponse]):
    """A sample running on the SDK's event loop (`SamplingClient.sample`).

    `.result(timeout)` waits for it; a timeout leaves it running. `await`
    waits without holding a thread, and cancelling the await cancels the
    sample: nothing more is sent. So does dropping the future unfinished (its
    result can't be read then), which also covers a task cancelled before it
    started awaiting it. A run that stopped on a timeout or a network error
    while waiting for results is started again by the next wait."""

    def __init__(
        self, client: SamplingClient, body: Dict[str, Any], *, label: str
    ) -> None:
        # Through a weak reference: a bound method would make a reference cycle,
        # keeping a dropped future (and its polling) alive until a GC pass.
        me = weakref.ref(self)
        super().__init__(lambda timeout: me()._wait(timeout), label=label)
        self._client = client
        self._body = body
        # Kept across runs: the handle being waited for, retries, a final error.
        self._attempt: Dict[str, Any] = {"handle": None, "retries": 0}
        self._run_lock = threading.Lock()
        self._task = _loop.submit(client._run(body, self._attempt))
        # The finalizer gets the current run weakly, in a list `_current` updates:
        # a strong one would keep a failed run's exception, whose traceback holds
        # this future, alive for good.
        self._run_ref = [weakref.ref(self._task)]
        weakref.finalize(self, _stop_run, self._run_ref)

    def _current(self) -> "concurrent.futures.Future[SampleResponse]":
        with self._run_lock:
            task = self._task
            if task.done() and not task.cancelled():
                error = task.exception()
                if (
                    isinstance(error, _TRANSIENT)
                    and self._attempt["handle"] is not None
                    and self._attempt.get("error") is None
                ):
                    self._task = task = _loop.submit(
                        self._client._run(self._body, self._attempt)
                    )
                    self._run_ref[0] = weakref.ref(task)
            return task

    def _wait(self, timeout: Optional[float]) -> SampleResponse:
        task = self._current()
        try:
            return task.result(timeout)
        except APITimeoutError:
            # The run's own (its poll timed out): before the clause below, which
            # also catches it on Python 3.11+, where TimeoutError is shared.
            raise
        except concurrent.futures.TimeoutError:
            raise self._still_running(timeout) from None
        except concurrent.futures.CancelledError:
            raise RequestFailedError(f"{self._label} was cancelled") from None

    async def result_async(self, timeout: Optional[float] = None) -> SampleResponse:
        if self.done():
            return self.result()
        task = self._current()
        waiting = asyncio.wrap_future(task)
        try:
            finished, _ = await asyncio.wait({waiting}, timeout=timeout)
        except asyncio.CancelledError:
            task.cancel()  # the caller gave up on this sample: send nothing more
            raise
        if waiting not in finished:
            # Judged by what this loop saw: the run may finish at the deadline
            # with `waiting` not yet told. Read its outcome later, so asyncio
            # doesn't report an error as never retrieved; the next wait has it.
            waiting.add_done_callback(_read_outcome)
            raise self._still_running(timeout)
        error = None if waiting.cancelled() else waiting.exception()
        if isinstance(error, _TRANSIENT):
            # This run's outcome. Not `self.result()`: that would start polling
            # again and wait for it here, on the caller's loop. The next wait does.
            raise error
        return self.result()  # done: returns at once

    def _recovering(self) -> None:
        # `.future()` asks again after a network error: the same wait, so the
        # run it starts keeps this one's no-progress clock.
        self._attempt["keep_clock"] = True

    def _replied_since(self, when: float) -> bool:
        # Its requests are sent from the SDK's loop, not the waiting thread.
        return self._attempt.get("replied_at", float("-inf")) >= when

    def _still_running(self, timeout: Optional[float]) -> APITimeoutError:
        waited = "" if timeout is None else f" after {timeout:g}s"
        return APITimeoutError(
            f"{self._label}: not finished{waited}; wait again to keep waiting"
        )


def _stop_run(run_ref: "list[weakref.ref[concurrent.futures.Future[Any]]]") -> None:
    run = run_ref[0]()
    if run is not None:
        run.cancel()  # a no-op once it's done


def _read_outcome(waiting: "asyncio.Future[Any]") -> None:
    if not waiting.cancelled():
        waiting.exception()


def _gunzip(data: bytes, limit: int) -> bytes:
    """`gzip.decompress`, refusing more than `limit` bytes out."""
    unpacker = zlib.decompressobj(wbits=31)  # 31: a gzip header and trailer
    out = unpacker.decompress(data, limit + 1)
    if len(out) > limit:
        raise PostTrainingError(f"a stored sampling result unpacks to > {limit} bytes")
    if not unpacker.eof:
        raise ValueError("truncated gzip")
    return out


def _response(result: Dict[str, Any]) -> SampleResponse:
    return SampleResponse(
        sequences=[
            SampledSequence(
                stop_reason=seq["stop_reason"],
                tokens=seq["tokens"],
                logprobs=seq.get("logprobs"),
                sequence_id=uuid.uuid4().hex,
            )
            for seq in result["sequences"]
        ],
        policy_version=result.get("policy_version"),
        prompt_cache_hit_tokens=(result.get("usage") or {}).get("cached_tokens") or 0,
        prompt_logprobs=result.get("prompt_logprobs"),
    )


# compute_logprobs reads the prompt's logprobs; the one token it samples is thrown away.
_ONE_TOKEN = SamplingParams(max_tokens=1)


def _last_n(prompt: Any, last_n: Optional[int]) -> Optional[int]:
    """Tinker's bounds on `prompt_logprobs_last_n`, checked before anything is sent."""
    if last_n is None:
        return None
    longest = len(to_ints(prompt)) - 1
    if not 1 <= last_n <= longest:
        raise ValueError(
            f"prompt_logprobs_last_n must be between 1 and {longest} "
            f"(the prompt's length - 1), got {last_n}"
        )
    return last_n


def _unsupported_field(error: Exception) -> Exception:
    """A gateway older than iota-post-training#285 refuses `prompt_logprobs` as an
    unknown field: a feature it lacks, so `NotSupportedError`. So does one older than
    #303 for `max_context_length`, and one older than #335 for `images`. All are
    matched as an unknown field only: newer gateways' own refusals name the fields too
    (a `max_context_length` too long, or `prompt_logprobs` for a prompt with images),
    and those pass through as they are."""
    if refused_field(error, "images"):
        return NotSupportedError(f"images need a newer gateway: {error}")
    if refused_field(error, "max_context_length"):
        return NotSupportedError(
            f"SamplingParams.max_context_length needs a newer gateway: {error}"
        )
    if refused_field(error, "prompt_logprobs"):
        return NotSupportedError(
            "prompt logprobs (include_prompt_logprobs, compute_logprobs) need a newer "
            f"gateway: {error}"
        )
    return error


def _prompt_logprobs(
    response: SampleResponse, last_n: Optional[int] = None
) -> List[Optional[float]]:
    if response.prompt_logprobs is None:
        raise RequestFailedError("the sample came back without prompt logprobs")
    logprobs = list(response.prompt_logprobs)
    if last_n is not None:
        # Masked here, after vLLM scored the whole prompt. Tinker's server
        # skips the prefix (and reads it from its cache); vLLM 0.34 offers that only
        # through SamplingParams.prompt_logprob_start, which its HTTP API doesn't expose.
        logprobs[: len(logprobs) - last_n] = [None] * (len(logprobs) - last_n)
    return logprobs


class _LogprobsFuture(_SampleFuture):
    """`compute_logprobs`: a sample read as its prompt logprobs. Subclassing the
    sample's future keeps its waiting: awaiting holds no thread, cancelling the await
    cancels the sample, and `.future()` recovers as a sample does."""

    def __init__(
        self,
        client: SamplingClient,
        body: Dict[str, Any],
        last_n: Optional[int],
        *,
        label: str,
    ) -> None:
        self._last_n = last_n  # before the sample starts: a fast result reads it
        super().__init__(client, body, label=label)

    def _wait(self, timeout: Optional[float]) -> Any:
        return _prompt_logprobs(super()._wait(timeout), self._last_n)


def _sampling_options(params: Any) -> Dict[str, Any]:
    """`SamplingParams` (ours, or Tinker's pydantic one) as the worker's options."""
    if params is None:
        return {}
    if dataclasses.is_dataclass(params):
        options = {k: v for k, v in dataclasses.asdict(params).items() if v is not None}
    else:
        options = params.model_dump(exclude_none=True)
    stop = options.pop("stop", None)
    if stop is not None and not isinstance(stop, str) and len(stop) == 0:
        raise NotSupportedError(
            "stop=[] (sampling past the end-of-sequence token) is not supported yet"
        )
    if isinstance(stop, str):
        options["stop"] = [stop]
    elif stop and all(isinstance(s, int) for s in stop):
        options["stop_token_ids"] = list(stop)  # Tinker's renderers stop on token ids
    elif stop:
        options["stop"] = list(stop)
    return options


def _retryable(result: Dict[str, Any]) -> bool:
    """Whether a failed result is worth sending again: the gateway's `retryable`
    flag, or, until it sends one, an error from the sampler's own infrastructure."""
    flag = result.get("retryable")
    if flag is not None:
        return bool(flag)
    return bool(_TRANSIENT_SAMPLER_ERROR.search(str(result.get("error") or "")))
