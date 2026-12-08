from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import logging
import re
import time
import uuid
from typing import Any, Callable, Dict, Generator, NoReturn, Optional

from ._http import Gateway, RetryBudget, encode
from .errors import (
    BillingError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    NotSupportedError,
    PayloadTooLargeError,
    PostTrainingError,
    RequestFailedError,
    unsupported,
)
from .futures import _WAITERS, APIFuture, poll, run_in
from .tokenizer import Tokenizer, load_tokenizer
from .types import SampledSequence, SampleResponse, SamplingParams, to_ints

#: How long `.result()` waits for samples when no timeout is given. The first
#: request in a session also waits for a GPU worker to start.
DEFAULT_SAMPLE_TIMEOUT_S = 900.0
#: After this long without results, say once that a sampler GPU may be starting.
SLOW_SAMPLE_NOTICE_S = 30.0
#: How many times a sample that failed with a retryable error is sent again.
SAMPLE_RETRIES = 3
_RETRY_BACKOFF_S = 1.0  # then 2 s, then 4 s
# When the gateway doesn't say whether a failure is `retryable`, these errors from a
# sampler's own infrastructure are treated as retryable.
_TRANSIENT_SAMPLER_ERROR = re.compile(r"connection reset|vllm.*failed", re.IGNORECASE)


def _on_event_loop() -> bool:
    """Whether this thread is running an asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class _CreditPause(Exception):
    """A resend refused for credit, handed back to `sample_async` to wait out
    `delay` seconds on its event loop."""

    def __init__(self, delay: float) -> None:
        super().__init__(f"out of credit: retrying in {delay:.0f}s")
        self.delay = delay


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
    ) -> None:
        self._gw = gateway
        self.session_id = session_id
        self.base_model = base_model
        self.model_path = model_path
        self.version = version
        """Which save this sampler samples (`adapters/rollout-{version}`), or None for
        the session's newest; `SampleResponse.policy_version` says which answered."""
        self._tokenizer_id = tokenizer_id or base_model
        self._told_slow = False

    def sample(
        self, prompt: Any, num_samples: int = 1, *args: Any, **kw: Any
    ) -> APIFuture[SampleResponse]:
        """Sample `num_samples` completions of `prompt`, a `ModelInput` or token ids.

        Takes Tinker's arguments: `sampling_params`, then the prompt-logprob
        options, which aren't supported yet and raise `NotSupportedError`. Each
        sequence comes back with its tokens' logprobs, which RL losses need.
        """
        body = self._request_body(prompt, num_samples, *args, **kw)
        # Called on an event loop (`await sampler.sample(...)`), out of credit
        # raises BillingError at once rather than block the loop for the pause;
        # `sample_async` waits it out on the loop.
        handle = self._submit(body, pause_on_billing=not _on_event_loop())
        # Kept across .result() calls, so waiting again after a timeout picks up
        # the latest attempt.
        attempt = {"handle": handle, "retries": 0}
        return APIFuture(
            lambda timeout: self._collect(body, attempt, timeout),
            label=f"sample({num_samples})",
        )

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
        **tinker_options: Any,
    ) -> Dict[str, Any]:
        """The /v1/sampling request for `sample`'s arguments, built once: every
        send of this sample sends it, whatever the caller does to `prompt` since."""
        asked = {
            "include_prompt_logprobs": include_prompt_logprobs,
            "topk_prompt_logprobs": topk_prompt_logprobs,
            "topk_sample_logprobs": topk_sample_logprobs,
            "target_prompt_logprobs": target_prompt_logprobs is not None,
            "prompt_alt_tokens_k": prompt_alt_tokens_k,
            "prompt_logprobs_last_n": prompt_logprobs_last_n is not None,
            **tinker_options,
        }
        unsupported = [
            k for k, v in asked.items() if v and k != "record_stability_info"
        ]
        if unsupported:
            raise NotSupportedError(
                f"sample() doesn't support {', '.join(sorted(unsupported))} yet"
            )
        entry: Dict[str, Any] = {
            "prompt_tokens": to_ints(prompt),
            "n": num_samples,
            "logprobs": True,
            **_sampling_options(sampling_params),
        }
        body: Dict[str, Any] = {"session_id": self.session_id, "prompts": [entry]}
        # A sampler made from a save asks for that save; otherwise the session's
        # newest save answers.
        # `SampleResponse.policy_version` says which one it was.
        if self.version is not None:
            body["adapter_version"] = self.version
        if len(encode(body)) > self._gw.max_request_bytes:
            raise PayloadTooLargeError(
                f"a prompt of {len(entry['prompt_tokens'])} tokens is over the "
                f"{self._gw.max_request_bytes:,}-byte request limit",
                status_code=413,
            )
        return body

    async def sample_async(
        self,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: Optional[SamplingParams] = None,
        *args: Any,
        **kw: Any,
    ) -> SampleResponse:
        # HTTP calls run in worker threads, off the event loop. Out of credit,
        # each pause (first send or a resend) comes back here and is waited out
        # on the loop: no worker is held, and cancelling stops it before
        # anything more is sent.
        body = await run_in(
            _WAITERS,
            self._request_body,
            prompt,
            num_samples,
            sampling_params,
            *args,
            **kw,
        )
        attempt: Dict[str, Any] = {
            "handle": None,
            "retries": 0,
            "budget": RetryBudget(),
        }
        try:
            while attempt["handle"] is None:
                delay = await run_in(_WAITERS, self._send_or_pause, body, attempt)
                if delay is not None:
                    await asyncio.sleep(delay)
            while True:
                try:
                    return await run_in(
                        _WAITERS, self._collect, body, attempt, None, False
                    )
                except _CreditPause as pause:
                    await asyncio.sleep(pause.delay)
        except asyncio.CancelledError:
            attempt["cancelled"] = True  # a worker still waiting sends nothing more
            raise

    def _send_or_pause(
        self, body: Dict[str, Any], attempt: Dict[str, Any]
    ) -> Optional[float]:
        """Send the sample once: None when sent, or the seconds to wait when it
        was refused for credit (the caller waits, then calls again)."""
        try:
            attempt["handle"] = self._send(body, attempt)
        except BillingError as e:
            delay = self._gw.billing_delay(str(e))
            if delay is None:
                raise
            return delay
        return None

    def _send(self, body: Dict[str, Any], attempt: Dict[str, Any]) -> str:
        """Send this sample once, for a caller that waits out credit pauses
        itself: its retries are counted across those sends, and nothing is
        sent once the sample is cancelled."""
        handle = self._submit(
            body,
            pause_on_billing=False,
            budget=attempt.setdefault("budget", RetryBudget()),
            cancelled=lambda: bool(attempt.get("cancelled")),
        )
        attempt["budget"] = RetryBudget()  # sent: the next send starts afresh
        return handle

    def compute_logprobs(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError("compute_logprobs is not supported yet")

    async def compute_logprobs_async(self, *args: Any, **kwargs: Any) -> NoReturn:
        self.compute_logprobs(*args, **kwargs)

    def get_tokenizer(self) -> Tokenizer:
        """The base model's tokenizer, loaded locally from the Hugging Face Hub."""
        return load_tokenizer(self._tokenizer_id)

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

    def _poll(self, handle: str, timeout: float) -> Dict[str, Any]:
        """The one prompt's result, once the gateway has it."""
        started = time.monotonic()

        def fetch() -> Dict[str, Any]:
            reply = self._gw.request("GET", f"/sampling/{handle}")
            waited = time.monotonic() - started
            if reply.get("results") is None and waited >= SLOW_SAMPLE_NOTICE_S:
                self._tell_slow(waited)
            return reply

        try:
            reply = poll(
                fetch,
                lambda r: r.get("results") is not None,
                timeout=timeout,
                what=f"sampling {handle}",
            )
        except APITimeoutError as e:
            raise APITimeoutError(
                f"{e}. No GPU worker has answered session {self.session_id} yet; the first "
                "request in a session waits for one to start. Wait longer with .result(timeout=...)."
            ) from None
        [result] = reply["results"]
        return result

    def _tell_slow(self, waited: float) -> None:
        # The gateway only says "not finished", so this can't tell a busy sampler
        # from one that's starting; say both, once per sampler.
        if not self._told_slow:
            self._told_slow = True
            logger.warning(
                "sampling in session %s has waited %.0fs: if no sampler GPU was "
                "running, starting one takes several minutes. Still waiting, up to "
                "the timeout.",
                self.session_id,
                waited,
            )

    def _resend(self, body: Dict[str, Any], attempt: Dict[str, Any]) -> None:
        """Send a failed sample again. If that fails, the sample ends here: the
        gateway may have taken it anyway, and sending it again could pay twice."""
        handle = attempt["handle"]
        try:
            attempt["handle"] = self._send(body, attempt)
        except BillingError as e:
            # Out of credit: retried on this wait's clock, like a failed sample, so
            # a short .result(timeout) times out and a later wait carries on.
            delay = self._gw.billing_delay(str(e))
            if delay is None:
                attempt["handle"] = None
                attempt["error"] = e
                raise
            attempt["retry_at"] = time.monotonic() + delay
            attempt["out_of_credit"] = True
        except Exception as e:
            # A typed refusal (402, 422...) is kept as is; anything that would
            # otherwise be retried (5xx, 429 after its retries) ends as a
            # RequestFailedError, so nothing asks again.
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

    def _submit(
        self,
        body: Dict[str, Any],
        pause_on_billing: bool = True,
        budget: Optional[RetryBudget] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> str:
        # Not retried blindly: each submission is a paid sampling call. A failed
        # one is sent again only by `_collect`, once its result says it failed.
        reply = self._gw.request(
            "POST",
            "/sampling",
            body,
            idempotent=False,
            pause_on_billing=pause_on_billing,
            budget=budget,
            cancelled=cancelled,
        )
        if isinstance(reply, dict) and isinstance(reply.get("handle"), str):
            return reply["handle"]
        raise PostTrainingError(
            f"sampling: the gateway's reply has no job handle: {reply!r:.200}"
        )

    def _collect(
        self,
        body: Dict[str, Any],
        attempt: Dict[str, Any],
        timeout: Optional[float],
        wait_out_credit: bool = True,
    ) -> SampleResponse:
        """Wait for the sample. A retryable failure is sent again, up to
        `SAMPLE_RETRIES` times with backoff. Each submission writes its own
        results, so a retry never mixes with the failed one. A retry the caller's
        timeout leaves no room for is a timeout: waiting again carries on.
        Samples from another save than this sampler's are an error, never returned.
        With `wait_out_credit` False, a resend refused for credit raises
        `_CreditPause` for the caller to wait out (see `sample_async`)."""
        deadline = time.monotonic() + (
            DEFAULT_SAMPLE_TIMEOUT_S if timeout is None else timeout
        )
        while True:
            if attempt.get("error") is not None:
                raise attempt["error"]
            retry_at = attempt.get("retry_at")
            if retry_at is not None:
                # A retry is due at retry_at; wait for it if this wait allows.
                if retry_at > deadline:
                    raise APITimeoutError(
                        f"sampling {attempt['handle']} failed and is due to be "
                        f"retried in {retry_at - time.monotonic():.1g}s, after this "
                        "wait's timeout; wait again to retry it"
                    )
                if attempt.get("cancelled"):
                    raise RequestFailedError(
                        "sampling was cancelled", handle=attempt["handle"]
                    )
                left = retry_at - time.monotonic()
                if attempt.get("out_of_credit") and not wait_out_credit and left > 0:
                    raise _CreditPause(left)  # waited out by the caller, then resent
                time.sleep(max(retry_at - time.monotonic(), 0.0))
                if attempt.get("cancelled"):  # cancelled during the backoff
                    raise RequestFailedError(
                        "sampling was cancelled", handle=attempt["handle"]
                    )
                attempt["retry_at"] = None
                if not attempt.pop("out_of_credit", False):  # a pause isn't a retry
                    attempt["retries"] += 1
                self._resend(body, attempt)
                continue
            handle = attempt["handle"]
            result = self._poll(handle, max(deadline - time.monotonic(), 0.0))
            policy_version = result.get("policy_version")
            if result.get("state") != "done":
                error, retryable = result.get("error"), _retryable(result)
            elif self.version is not None and policy_version not in (
                None,
                self.version,
            ):
                # A sampler serves the newest save it has loaded, so this one won't
                # come back: fail now rather than pay for retries.
                error = (
                    f"save {self.version} was asked for, save {policy_version} "
                    "answered (samplers serve a session's newest save); sample with "
                    "a sampler for the newest save"
                )
                retryable = False
            else:
                break
            if not retryable or attempt["retries"] >= SAMPLE_RETRIES:
                tries = (
                    f" after {attempt['retries'] + 1} tries"
                    if attempt["retries"]
                    else ""
                )
                raise RequestFailedError(
                    f"sampling failed{tries}: {error}",
                    handle=handle,
                    retryable=retryable,
                )
            # Kept on the attempt, so a later wait sends it once it's due.
            pause = _RETRY_BACKOFF_S * 2 ** attempt["retries"]
            attempt["retry_at"] = time.monotonic() + pause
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
            policy_version=policy_version,
            prompt_cache_hit_tokens=(result.get("usage") or {}).get("cached_tokens")
            or 0,
        )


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
