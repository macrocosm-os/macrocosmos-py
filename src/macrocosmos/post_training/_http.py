"""The one HTTP connection to the gateway: auth headers, error mapping, retries."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import threading
import time
from typing import (
    Any,
    Awaitable,
    BinaryIO,
    Callable,
    Dict,
    Generator,
    Iterator,
    List,
    Optional,
    Union,
)
from urllib.parse import urljoin, urlsplit

import httpx

from macrocosmos import __package_name__, __version__

from . import _loop
from .credentials import stored_key
from .errors import (
    APIConnectionError,
    APIStatusError,
    PostTrainingError,
    error_for_status,
)


# When this thread last got a reply from the gateway (a `request` that returned):
# how `.future()` tells a wait that was talking to the gateway from one that wasn't.
_replies = threading.local()


def last_reply() -> float:
    """When this thread's latest `Gateway.request` returned (monotonic clock)."""
    return getattr(_replies, "at", float("-inf"))


logger = logging.getLogger(__name__)

API_KEY_ENV = "MACROCOSMOS_POST_TRAINING_API_KEY"
BASE_URL_ENV = "MACROCOSMOS_POST_TRAINING_BASE_URL"
API_PREFIX_ENV = "MACROCOSMOS_POST_TRAINING_API_PREFIX"
MAX_REQUEST_BYTES_ENV = "MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES"
MAX_INFLIGHT_BYTES_ENV = "MACROCOSMOS_POST_TRAINING_MAX_INFLIGHT_BYTES"
SAMPLE_TIMEOUT_ENV = "MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S"
PROJECT_ID_ENV = "MACROCOSMOS_POST_TRAINING_PROJECT_ID"
PROJECT_NAME_ENV = "MACROCOSMOS_POST_TRAINING_PROJECT_NAME"

#: A sample gives up when no sample from its sampler has finished for this long
#: (and it has waited this long itself), unless `sample_timeout=` or
#: MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S say otherwise (0: no limit). Tinker's
#: rule and number (its RetryConfig.progress_timeout): a sample at the back of a
#: long queue keeps waiting while the queue moves; only a sampler that finishes
#: nothing at all is given up on. The gateway fails stuck work sooner itself: a
#: batch no sampler takes within 30 minutes, or one whose sampler is lost.
DEFAULT_SAMPLE_TIMEOUT_S = 2 * 3600.0

# Used when neither base_url= nor MACROCOSMOS_POST_TRAINING_BASE_URL is given.
DEFAULT_BASE_URL = "https://iota-post-training-gateway.api.macrocosmos.ai"

# Every post-training route sits under this prefix on the gateway.
API_PREFIX = (os.environ.get(API_PREFIX_ENV) or "/v1").rstrip("/")

# Connections each HTTP client may open to one host, every one of them kept open
# between requests (see Gateway.__init__). Also how many of the async client's
# requests go out at once; the rest wait their turn in `arequest`. Up to
# SAMPLE_MAX_IN_FLIGHT samples submit and poll through that client, and httpcore's
# pool rescans every request it holds whenever one starts or ends: with ~2,000
# queued in it, that blocked the loop long enough for queued requests to wait out
# the 30 s pool timeout (`PoolTimeout`) while connections sat free.
MAX_CONNECTIONS = 100


def check_api_key(api_key: str) -> None:
    """Refuse a key no HTTP header can carry, without saying the key: an HTTP
    library's own error would print it whole."""
    if not api_key.isprintable() or not api_key.isascii():
        raise PostTrainingError(
            "The API key has characters a header can't carry (a line break, "
            "say, from pasting it); check it"
        )


def _check_prefix(prefix: str) -> None:
    """The prefix is a path on the gateway, never a URL: a saved key is chosen by
    the gateway's URL, so a request must not go to another host. Empty ("/")
    is the gateway's root."""
    if prefix and (
        not prefix.startswith("/")
        or prefix.startswith("//")
        or any(c in prefix for c in ":?#\\@")
    ):
        raise ValueError(
            f"{API_PREFIX_ENV} must be a path, such as /v1, not {prefix!r}"
        )


def url_path(path: str) -> str:
    """The gateway path for a route, given relative to the prefix (`/sessions`)."""
    return API_PREFIX + path


# Size limits for training data, as on Tinker: each request carries at most
# `max_request_bytes` (bigger batches are split across requests), and at most
# `max_inflight_bytes` of a session's data is queued on the gateway at once (more
# waits for earlier requests to finish). The gateway sets both in
# `GET /v1/client/config`, read once on first use, as Tinker's client reads its
# server's config. The `max_request_bytes=` / `max_inflight_bytes=` client options
# or the environment variables above override them; 0 turns the in-flight limit off.
LIMITS = ("max_request_bytes", "max_inflight_bytes")
# Optional fields a gateway says it takes, in the same config. Each lets the client
# name what a call creates, so a call whose reply was lost can be sent again and
# find what the first one made: a sampling batch (`batch_id`), a session
# (`session_id`). A gateway without them ignores (or refuses) the field, so the
# client sends it, and retries the call, only when the gateway says it takes it.
CAPABILITIES = ("client_batch_id", "client_session_id")
# After the config couldn't be read, the capabilities count as absent this long
# before it is asked for again, so a gateway that can't answer it isn't asked
# (with its retries and backoff) on every open and every sample.
CONFIG_RETRY_S = 60.0
# Room in each request for seq_id, loss_fn and its config.
_ENVELOPE_BYTES = 512


def _sample_timeout(value: Optional[float]) -> Optional[float]:
    """The sample timeout in seconds: `sample_timeout=`, else the environment,
    else DEFAULT_SAMPLE_TIMEOUT_S. 0 means no limit (None)."""
    if value is None:
        raw = os.environ.get(SAMPLE_TIMEOUT_ENV, "").strip()
        if not raw:
            return DEFAULT_SAMPLE_TIMEOUT_S
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(
                f"{SAMPLE_TIMEOUT_ENV} must be a number of seconds (0: no limit), got {raw!r}"
            ) from None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            f"sample_timeout must be a number of seconds >= 0 (0: no limit), got {value!r}"
        )
    return None if value == 0 else float(value)


def _override(value: Optional[int], env: str) -> Optional[int]:
    """A size limit the user set: the option if given, else the environment, else None."""
    if value is None:
        raw = os.environ.get(env, "").strip().replace("_", "")
        if not raw:
            return None
        if not raw.isdigit():
            raise ValueError(f"{env} must be a whole number of bytes, got {raw!r}")
        value = int(raw)
    return _checked("", value)


def _checked(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        where = f"the gateway's {name}" if name else "a size limit"
        raise ValueError(f"{where} must be a whole number of bytes >= 0, got {value!r}")
    return value


# The gateway didn't take the request (busy, a full queue, draining): sending it
# again is safe for any call, even one that opens a session or pays for samples.
_NOT_ACCEPTED = frozenset({429, 503})
# The request may or may not have been carried out: sent again only when that's safe.
_MAYBE_DONE = frozenset({502, 504})
# The most of a `Retry-After` honoured, before the jitter below (so a wait is
# at most 45 s).
_MAX_RETRY_AFTER_S = 30.0
# Every retry wait (`Retry-After` or the backoff) is stretched by a random
# 0-50%: requests turned away together (a busy gateway refusing a burst) then
# come back spread out, not as one wave that is refused again.
_JITTER = 0.5
_RETRIES = 4
# How long training calls keep going through a busy or unreachable gateway (429,
# 503, 502, 504, dropped connections), as Tinker's `execute_with_retries`: a
# gateway that is down for a few minutes (a credit-check outage, a deploy)
# pauses every run instead of ending it. A send (deduped by `seq_id`) is
# retried for this long; a poll for its result keeps polling through failed
# polls for this long (within the caller's own timeout).
RIDE_OUT_S = 300.0
# A release (`Gateway.release`) is given up after this long: it is only a hint.
RELEASE_TIMEOUT_S = 10.0
# The most a storage download may be: an adapter of the largest base models at a
# high LoRA rank is a few GB.
MAX_FETCH_BYTES = 16 * 1024**3
# The shortest wait between retries, even when `Retry-After` says 0: a gateway
# answering "retry now" every time must not be sent thousands of requests.
_MIN_RETRY_WAIT_S = 0.5


class CancelScope:
    """An `*_async` submission's cancellation, as its worker thread sees it
    (`futures.run_in`). `event` is set when the await is cancelled.
    `committed` is set once a write of the submission may have been taken by
    the gateway: from then on it ignores the cancellation and finishes (every
    part of a split batch, a load's wait for its step), so the SDK's state
    never parts from the trainer's. Only submissions have one: a waiter on a
    future never cancels the job's own work (a replay, a later part)."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.committed = False

    @property
    def stops(self) -> bool:
        return self.event.is_set() and not self.committed


class _Scope(threading.local):
    current: Optional[CancelScope] = None


_scope = _Scope()


class Cancelled(PostTrainingError):
    """The caller gave up on a submission (its `await` was cancelled) before
    the gateway took anything of it: nothing more is sent. As when its retries
    run out, nothing of it is on the trainer. Never a job's outcome."""


@contextlib.contextmanager
def cancel_scope(scope: Optional[CancelScope]) -> Iterator[None]:
    """Requests made in this thread inside the block stop once `scope` is
    cancelled (until it's committed). None: nothing cancels them (cleanup)."""
    outer, _scope.current = _scope.current, scope
    try:
        yield
    finally:
        _scope.current = outer


def _check_cancelled(method: str, path: str) -> None:
    scope = _scope.current
    if scope is not None and scope.stops:
        raise Cancelled(f"{method} {path}: cancelled; not sent")


def _committed() -> None:
    """A write that may have been taken: its submission finishes now."""
    if _scope.current is not None:
        _scope.current.committed = True


def _retry_wait(seconds: float, method: str, path: str) -> None:
    """Wait `seconds` before a retry; a submission cancelled meanwhile (and
    not yet committed) stops."""
    scope = _scope.current
    if scope is None or scope.committed:
        time.sleep(seconds)
    elif scope.event.wait(seconds) and not scope.committed:
        raise Cancelled(f"{method} {path}: cancelled; not sent again")


# Never sent: the connection was refused or not made in time, or no connection of
# our own pool came free in time (`PoolTimeout`). Sending it again is safe for any
# call, as for _NOT_ACCEPTED.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

# Out of credit (402), as on Tinker: the gateway refuses new work before it
# reaches a GPU, keeps the session, and reads the balance on every request. So
# a refused request is sent again until credit is added, for up to the gateway's
# `billing_pause_max_s` (from GET /v1/client/config; this default when it
# doesn't say, 0 for no pause), then raises BillingError. One pause per client:
# parallel requests share its clock and its log line.
BILLING_PAUSE_MAX_S = 3600.0
BILLING_RETRY_S = 10.0
BILLING_LOG_EVERY_S = 60.0
# A 402 this long after the previous one starts a new pause with a fresh limit.
BILLING_QUIET_S = 300.0
# Only a 402 that credit can clear pauses: the gateway's "out of credit" and
# "suspended" both say "add credit to continue". A billing hold pending review
# ("contact support") or an unknown account state raises at once.
_CREDIT_CLEARS = re.compile(r"add credit", re.IGNORECASE)


def resolve_base_url(base_url: Optional[str] = None) -> str:
    """The gateway URL: `base_url`, else MACROCOSMOS_POST_TRAINING_BASE_URL, else
    the Macrocosmos gateway."""
    return (
        (base_url or os.environ.get(BASE_URL_ENV) or "").strip() or DEFAULT_BASE_URL
    ).rstrip("/")


_LOOPBACK = {"localhost", "127.0.0.1", "::1", "[::1]"}
_warned_plaintext: set = set()


def _warn_if_plaintext(base_url: str) -> None:
    """Warn, once per gateway, when the API key would cross the network unencrypted."""
    parts = urlsplit(base_url)
    host = (parts.hostname or "").lower()
    if parts.scheme != "http" or host in _LOOPBACK or host.endswith(".localhost"):
        return
    if base_url not in _warned_plaintext:
        _warned_plaintext.add(base_url)
        logger.warning(
            "the gateway %s is plain http: the API key is sent unencrypted", base_url
        )


def encode(body: Any) -> bytes:
    try:
        return json.dumps(body, separators=(",", ":"), allow_nan=False).encode()
    except (
        ValueError
    ) as e:  # NaN or infinity: not valid JSON, and a sign of a bug upstream
        raise ValueError(
            "a value to send is NaN or infinite; check the rewards and advantages"
        ) from e


class Gateway:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        timeout: float = 30.0,
        app_name: Optional[str] = None,
        transport: Optional[httpx.BaseTransport] = None,
        max_request_bytes: Optional[int] = None,
        max_inflight_bytes: Optional[int] = None,
        sample_timeout: Optional[float] = None,
    ) -> None:
        #: How long a sample waits for its result, in seconds; None: no limit.
        self.sample_timeout_s = _sample_timeout(sample_timeout)
        self._overrides = {
            "max_request_bytes": _override(max_request_bytes, MAX_REQUEST_BYTES_ENV),
            "max_inflight_bytes": _override(max_inflight_bytes, MAX_INFLIGHT_BYTES_ENV),
        }
        _check_request_limit(self._overrides["max_request_bytes"])
        self._config: Optional[Dict[str, Any]] = None
        self._config_lock = threading.Lock()
        # GET /v1/base_models, read once (`base_models`); None until it is.
        self._base_models: Optional[List[Dict[str, Any]]] = None
        self._base_models_lock = threading.Lock()
        self._config_failed_at = -math.inf  # the last failed read, for `supports`
        # Capabilities a reply showed this gateway doesn't have after all (one
        # replica on an older build): off for the rest of this client.
        self._turned_off: set = set()
        self._billing = _BillingPause()
        _check_prefix(API_PREFIX)
        base_url = resolve_base_url(base_url)
        # The key: given, else the environment, else saved by `mc auth
        # login` for this gateway (never one saved for another gateway).
        if (api_key or "").strip():
            self.key_source = "argument"
        elif os.environ.get(API_KEY_ENV, "").strip():
            api_key, self.key_source = os.environ[API_KEY_ENV], "environment"
        else:
            api_key, self.key_source = stored_key(base_url), "file"
        api_key = (api_key or "").strip()
        if not api_key:
            raise error_for_status(
                401,
                f"No API key: run `mc auth login`, set {API_KEY_ENV}, or pass api_key=. "
                "Create a key at https://platform.macrocosmos.ai",
            )
        check_api_key(api_key)
        headers = {
            "X-API-Key": api_key,
            "x-client-id": __package_name__,
            "x-client-version": __version__,
        }
        if app_name:
            headers["x-source"] = app_name
        self.base_url = base_url
        _warn_if_plaintext(base_url)
        self.closed = False
        # Keep as many idle connections as a client may open. With httpx's
        # default (100 open, 20 kept), httpcore prunes idle connections on every
        # request once more than 20 are open, outside its lock, and can close one
        # it has just handed to another request: that request then fails with
        # "[Errno 9] Bad file descriptor", or hangs until its timeout. Many
        # threads share these clients, and a sampling submission isn't sent
        # again after such an error, so it reaches the caller.
        limits = httpx.Limits(
            max_connections=MAX_CONNECTIONS, max_keepalive_connections=MAX_CONNECTIONS
        )
        self._http = httpx.Client(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
            limits=limits,
        )
        # For `arequest`, made on the SDK's event loop when first used there.
        self._async_args = {
            "base_url": base_url,
            "headers": headers,
            "timeout": timeout,
            "limits": limits,
            "transport": transport
            if transport is None or hasattr(transport, "handle_async_request")
            else _AsyncOverSync(transport),
        }
        self._ahttp: Optional[httpx.AsyncClient] = None
        # At most MAX_CONNECTIONS of `arequest`'s sends at once (made with `_ahttp`).
        self._asends: Optional[asyncio.Semaphore] = None
        self._releases: set = set()  # releases on their way (see `release`)
        # Signed storage URLs carry their own authorisation: never send them the API key.
        # Redirects are followed by `fetch` itself, only to URLs it allows.
        self._storage = httpx.Client(
            timeout=300.0, transport=transport, follow_redirects=False, limits=limits
        )

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        idempotent: bool = True,
        retries: int = _RETRIES,
        busy_retries: Optional[int] = None,
        timeout: Optional[float] = None,
        pause_on_billing: bool = True,
        maybe_taken: Optional[Callable[[], None]] = None,
        ride_out: Union[bool, float] = False,
        deadline: Optional[float] = None,
    ) -> Any:
        """Send one request; return the decoded JSON or raise a typed error.

        Every call is retried on 429 and 503 (the gateway didn't take it),
        waiting at least as long as `Retry-After` says. Reads and idempotent
        writes (closing a session, creating its model, training ops deduplicated
        by `seq_id`) are also retried on transport errors, 502 and 504. A
        non-idempotent write (opening a session, submitting samples) is retried
        only when it never reached the gateway or was turned away, so a retry
        can't open a second session or pay for samples twice.

        `retries` and `timeout` (seconds) change this per call: fewer for calls
        that must not linger, such as closing sessions at exit; more for
        sampling result checks (SAMPLE_BUSY_RETRIES). `busy_retries`, if given,
        counts the retries of a request the gateway didn't take (429, 503, never
        sent) apart from `retries`, which then covers only the rest: a sampling
        send waits out a busy gateway without resending, as often, a batch the
        gateway may already have.

        A 402 that credit can clear pauses and sends the request again, as on
        Tinker (see BILLING_PAUSE_MAX_S), unless `pause_on_billing` is False:
        opening a session fails at once.

        `ride_out=True` (training sends, which the gateway dedupes) replaces the
        retry counts with a time limit: the request is retried as above for up
        to RIDE_OUT_S seconds, as Tinker does. A number is that window instead
        (a caller's remaining time, at most RIDE_OUT_S).

        `deadline` (a `time.monotonic()` value) is a caller's own limit: no wait
        or send outlasts it, and once it passes nothing more is sent (the last
        failure is raised).

        `maybe_taken()`, if given, runs whenever a send may have been carried out:
        a 2xx (whose reply may still be unreadable), the connection dropped after
        sending, a 5xx other than 503. So the caller can tell a failure that left
        nothing behind from one that may have.
        """
        content, headers, extra = self._prepare(body, timeout)
        write = method != "GET"

        def taken() -> None:
            if write:
                _committed()
            if maybe_taken is not None:
                maybe_taken()

        steps = self._exchange(
            method,
            path,
            idempotent,
            retries,
            busy_retries,
            pause_on_billing,
            taken,
            _window(ride_out),
            deadline,
        )
        try:
            step = next(steps)
            while True:
                if step is None:
                    _check_cancelled(method, path)
                    send = dict(extra)
                    if deadline is not None:  # no send outlasts the caller's limit
                        left = max(deadline - time.monotonic(), 0.001)
                        configured = send.get("timeout", self._http.timeout.read)
                        send["timeout"] = (
                            left if configured is None else min(configured, left)
                        )
                    try:
                        resp = self._http.request(
                            method,
                            url_path(path),
                            content=content,
                            headers=headers,
                            **send,
                        )
                    except (httpx.TransportError, httpx.DecodingError) as e:
                        step = steps.throw(e)
                        continue
                    step = steps.send(resp)
                else:
                    _retry_wait(step, method, path)
                    step = steps.send(None)
        except StopIteration as done:
            _replies.at = time.monotonic()
            return done.value

    async def arequest(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        idempotent: bool = True,
        retries: int = _RETRIES,
        busy_retries: Optional[int] = None,
        pause_on_billing: bool = True,
        ride_out: bool = False,
        wait: Optional[Callable[[float], Awaitable[None]]] = None,
        ready: Optional[Callable[[], None]] = None,
    ) -> Any:
        """`request`, on the SDK's event loop (`_loop`): the same retries and
        credit pause, waited out with `asyncio.sleep`, so cancelling the caller
        stops it before anything more is sent. `wait(seconds)`, if given, waits
        out each retry delay and credit pause instead, and may raise to stop
        before anything more is sent. `ready()`, if given, runs just before each
        send, once a send slot is free, and may raise to stop it."""
        content, headers, extra = self._prepare(body, None)
        self._on_loop()
        steps = self._exchange(
            method,
            path,
            idempotent,
            retries,
            busy_retries,
            pause_on_billing,
            ride_out_s=RIDE_OUT_S if ride_out else None,
        )
        try:
            step = next(steps)
            while True:
                if step is None:
                    try:
                        async with self._asends:  # no more sends than connections
                            if ready is not None:
                                ready()  # after any wait for a slot
                            resp = await self._ahttp.request(
                                method, url_path(path), content=content, headers=headers
                            )
                    except (httpx.TransportError, httpx.DecodingError) as e:
                        step = steps.throw(e)
                        continue
                    step = steps.send(resp)
                else:
                    await (asyncio.sleep(step) if wait is None else wait(step))
                    step = steps.send(None)
        except StopIteration as done:
            return done.value

    def _on_loop(self) -> None:
        """Make the async client and its send slots: on the SDK's loop, when first
        used there."""
        if self._ahttp is None:
            self._ahttp = httpx.AsyncClient(**self._async_args)
        if self._asends is None:
            self._asends = asyncio.Semaphore(MAX_CONNECTIONS)

    def release(self, path: str) -> None:
        """Tell the gateway a finished result has arrived (`DELETE path`), so it
        removes it now. Otherwise it keeps a result it has sent for a few minutes,
        for a client whose reply was lost and asks again.

        Only a hint: sent once, in the background on the SDK's loop, and nothing
        waits for it or hears if it fails (an older gateway has no such route)."""
        coro = self._release(path)
        try:
            sent = _loop.submit(coro)
        except RuntimeError:  # the interpreter is shutting down
            coro.close()
            return
        self._releases.add(sent)  # kept until done, so the task isn't collected
        sent.add_done_callback(self._releases.discard)

    async def _release(self, path: str) -> None:
        try:
            if self.closed:
                return
            self._on_loop()
            async with self._asends:
                await self._ahttp.request(
                    "DELETE", url_path(path), timeout=RELEASE_TIMEOUT_S
                )
        except Exception:  # noqa: BLE001 - the gateway removes it later by itself
            pass

    def _prepare(self, body: Any, timeout: Optional[float]) -> Any:
        if self.closed:
            raise PostTrainingError(
                "this client is closed; create a new one to keep going"
            )
        content = None if body is None else encode(body)
        headers = {"content-type": "application/json"} if content else None
        extra = {} if timeout is None else {"timeout": timeout}
        return content, headers, extra

    def _exchange(
        self,
        method: str,
        path: str,
        idempotent: bool,
        retries: int,
        busy_retries: Optional[int],
        pause_on_billing: bool,
        maybe_taken: Optional[Callable[[], None]] = None,
        ride_out_s: Optional[float] = None,
        deadline: Optional[float] = None,
    ) -> Generator[Optional[float], Any, Any]:
        """`request`'s retry and pause rules, without the I/O, for both drivers:
        it yields None to have the request sent (the response is sent back in,
        or the transport error thrown in), or a number of seconds to wait, and
        returns the decoded reply."""
        # Retries left: of a request the gateway didn't take, and of the rest.
        # Without `busy_retries` both draw on `retries`.
        left = {"busy": busy_retries or 0, "other": retries}
        spent = 0
        # The time limit of `ride_out_s`, from the first outage failure: a call
        # that only meets credit pauses stays on the billing limit alone. A
        # credit pause after that moves it on, so time spent out of credit
        # doesn't count against the outage window.
        ride_until: Optional[float] = None
        # The last failure, raised (or decoded) if the window ends while waiting.
        last: Any = None

        def again(busy: bool, why: str = "") -> bool:
            """Whether to retry; if so, counts it."""
            nonlocal spent, ride_until
            if ride_out_s is not None:
                now = time.monotonic()
                if ride_until is None:  # the outage starts here
                    ride_until = now + ride_out_s
                if now >= ride_until:
                    return False
                if spent == _RETRIES:  # where the count would have given up: say so
                    logger.warning(
                        "%s %s: the gateway is busy or unreachable (%s); still "
                        "retrying, for up to %.0f s in all",
                        method,
                        path,
                        why or "no reply",
                        ride_out_s,
                    )
                spent += 1
                return True
            kind = "busy" if busy and busy_retries is not None else "other"
            if left[kind] <= 0:
                return False
            left[kind] -= 1
            spent += 1
            return True

        while True:
            wait: Optional[float] = None
            try:
                resp = yield None
            except _NOT_SENT as e:
                if not again(busy=True, why=type(e).__name__):
                    raise APIConnectionError(f"{method} {path}: {e}") from e
                last = e
            except httpx.DecodingError as e:
                # The reply came but its body couldn't be read (a corrupt
                # encoding): the request may well have been carried out.
                if maybe_taken is not None:
                    maybe_taken()
                raise PostTrainingError(
                    f"{method} {path}: the reply couldn't be read ({e})"
                ) from e
            except httpx.TransportError as e:
                if maybe_taken is not None:
                    maybe_taken()
                if not (idempotent and again(busy=False, why=type(e).__name__)):
                    raise APIConnectionError(f"{method} {path}: {e}") from e
                last = e
            else:
                status = resp.status_code
                if maybe_taken is not None and (
                    resp.is_success or (status >= 500 and status != 503)
                ):
                    maybe_taken()
                if status == 402 and pause_on_billing:
                    delay = self.billing_delay(_detail(resp))
                    if delay is not None:
                        if ride_until is not None:
                            ride_until += delay  # nor part of the outage window
                        yield delay  # a pause isn't one of the retries
                        if ride_until is not None and time.monotonic() >= ride_until:
                            # The outage window had run out before this 402 came
                            # back: the pause is left out, but no more is sent.
                            if isinstance(last, BaseException):
                                raise APIConnectionError(
                                    f"{method} {path}: {last}"
                                ) from last
                            return _final(last if last is not None else resp)
                        continue
                elif (
                    resp.is_success and method == "POST" and not path.endswith("/close")
                ):
                    # The gateway checks credit on every POST but close: this one
                    # passed, so any pause is over, whoever was waiting it out.
                    # Not a PATCH (moving a session to a project): it adds no work
                    # and isn't credit-checked, so it says nothing about credit.
                    self._billing.resumed()
                if status in _NOT_ACCEPTED:
                    retry = again(busy=True, why=str(status))
                else:
                    # A 500 on a read is retried too: a GET changes nothing, so
                    # asking again is safe (a gateway that is down answers 500).
                    retry = (
                        idempotent
                        and (
                            status in _MAYBE_DONE or (status == 500 and method == "GET")
                        )
                        and again(busy=False, why=str(status))
                    )
                if not retry:
                    return _final(resp)
                last = resp
                wait = _retry_after(resp)
            pause = (
                _backoff(spent - 1) if wait is None else max(wait, _MIN_RETRY_WAIT_S)
            )
            if deadline is not None:
                # Not `left`: that's the retry counts `again` reads.
                time_left = deadline - time.monotonic()
                if time_left <= 0:  # the caller's limit: nothing more is sent
                    if isinstance(last, httpx.Response):
                        return _final(last)
                    raise APIConnectionError(f"{method} {path}: {last}") from last
                pause = min(pause, time_left)
            yield pause
            if (ride_until is not None and time.monotonic() >= ride_until) or (
                deadline is not None and time.monotonic() >= deadline
            ):
                # The window ended during the wait: don't send once more.
                if isinstance(last, httpx.Response):
                    return _final(last)
                raise APIConnectionError(f"{method} {path}: {last}") from last

    @property
    def max_request_bytes(self) -> int:
        return self._limit("max_request_bytes")

    @property
    def max_inflight_bytes(self) -> int:
        return self._limit("max_inflight_bytes")

    def known_limit(self, name: str) -> Optional[int]:
        """A size limit without asking the gateway: the override, or the config
        if it has been read; else None."""
        override = self._overrides[name]
        if override is not None:
            return override
        config = self._config
        return None if config is None else config[name]

    def supports(self, name: str) -> bool:
        """Whether the gateway takes one of the CAPABILITIES. Reads the config
        once; a gateway whose config can't be read is taken not to, so the
        call is sent as before rather than failed, and isn't asked again for
        CONFIG_RETRY_S."""
        known = self.known_support(name)
        if known is not None:
            return known
        if time.monotonic() - self._config_failed_at < CONFIG_RETRY_S:
            return False
        try:
            self._client_config()
        except Cancelled:
            raise  # the caller gave up, not the gateway: the next caller asks again
        except Exception:  # noqa: BLE001
            self._config_failed_at = time.monotonic()
            return False
        return bool(self.known_support(name))

    def known_support(self, name: str) -> Optional[bool]:
        """`supports`, without asking the gateway: None until the config is read."""
        if name in self._turned_off:
            return False
        config = self._config
        return None if config is None else bool(config[name])

    def turn_off(self, name: str, why: str) -> None:
        """A reply showed the gateway doesn't take capability `name` after all (a
        replica on an older build): stop using it, so no call relies on it."""
        if name not in self._turned_off:
            self._turned_off.add(name)
            logger.warning(
                "the gateway doesn't take %s after all (%s): not using it", name, why
            )

    def _limit(self, name: str) -> int:
        override = self._overrides[name]
        return override if override is not None else self._client_config()[name]

    def billing_delay(self, detail: str) -> Optional[float]:
        """For a 402 with the gateway's `detail`: the seconds to wait before
        sending the request again, or None when it should raise (credit can't
        clear it, or the pause has lasted the gateway's limit). The caller does
        the waiting, so async code can wait on its event loop."""
        if not _CREDIT_CLEARS.search(detail):
            return None
        return self._billing.pause(detail, self._billing_pause_max_s())

    def _billing_pause_max_s(self) -> float:
        """How long a request refused for credit is sent again: the gateway's
        `billing_pause_max_s`, else BILLING_PAUSE_MAX_S (also when the config
        can't be read: the 402 is what the caller needs to hear about)."""
        try:
            return self._client_config()["billing_pause_max_s"]
        except Exception:  # noqa: BLE001
            return BILLING_PAUSE_MAX_S

    def base_models(self) -> List[Dict[str, Any]]:
        """`GET /v1/base_models`, read once per client, as the client config is:
        for what stays put while a client runs (each model's tokenizer). A loop
        that makes a sampler per step then asks once, not once per sampler."""
        with self._base_models_lock:
            if self._base_models is None:
                self._base_models = list(self.request("GET", "/base_models"))
            return self._base_models

    def _client_config(self) -> Dict[str, Any]:
        """The gateway's limits, read once (`GET /v1/client/config`)."""
        with self._config_lock:
            if self._config is None:
                # Never paused: a pause reads this config, under this lock.
                reply = self.request("GET", "/client/config", pause_on_billing=False)
                if not isinstance(reply, dict) or any(n not in reply for n in LIMITS):
                    raise PostTrainingError(
                        f"the gateway's client config lacks {', '.join(LIMITS)}: {reply!r}"
                    )
                config: Dict[str, Any] = {
                    name: _checked(name, reply[name]) for name in LIMITS
                }
                _check_request_limit(config["max_request_bytes"])
                config["billing_pause_max_s"] = _seconds(
                    reply.get("billing_pause_max_s"), BILLING_PAUSE_MAX_S
                )
                for name in CAPABILITIES:  # absent on an older gateway: not taken
                    config[name] = reply.get(name) is True
                self._config = config
            return self._config

    def fetch(
        self, url: str, retries: int = _RETRIES, limit: int = MAX_FETCH_BYTES
    ) -> bytes:
        """`fetch_into` a buffer: for small files (a result's logprobs)."""
        buffer = io.BytesIO()
        self.fetch_into(url, buffer, retries=retries, limit=limit)
        return buffer.getvalue()

    def fetch_into(
        self,
        url: str,
        out: BinaryIO,
        *,
        retries: int = _RETRIES,
        limit: int = MAX_FETCH_BYTES,
    ) -> str:
        """Download a signed storage URL (no API key is sent) into `out`, and
        return its sha256. A GET, retried as the gateway's idempotent requests
        are: 429, 503, 502, 504 and dropped connections, honouring `Retry-After`;
        each try starts `out` again. Only https URLs are fetched, redirects only
        to such URLs, and more than `limit` bytes is an error. A plain-http
        gateway (local testing) may also hand out http URLs on its own host or
        on loopback."""
        where = url.split("?")[0]
        for attempt in range(retries + 1):
            last = attempt == retries
            out.seek(0)
            out.truncate()
            try:
                resp, digest = self._get_storage(url, limit, out)
            except httpx.TransportError as e:
                if last:
                    raise APIConnectionError(f"downloading {where}: {e}") from e
            else:
                if resp.is_success:
                    return digest
                status = resp.status_code
                if last or status not in _NOT_ACCEPTED | _MAYBE_DONE:
                    raise error_for_status(
                        status, f"downloading {where}: {status} {resp.reason_phrase}"
                    )
                wait = _retry_after(resp)
                if wait is not None:
                    time.sleep(wait)
                    continue
            time.sleep(_backoff(attempt))
        raise AssertionError("unreachable")

    def put_file(
        self,
        url: str,
        headers: Dict[str, str],
        file: BinaryIO,
        *,
        retries: int = _RETRIES,
    ) -> None:
        """Upload all of `file` to a signed storage URL (no API key is sent), with
        the `headers` it was signed for. Retried as `fetch_into` is. The URL takes
        one file, once: a 412 says an earlier try, whose reply was lost, got through."""
        self._allowed_storage_url(url)
        where = url.split("?")[0]
        for attempt in range(retries + 1):
            last = attempt == retries
            wait: Optional[float] = None
            file.seek(0)
            try:
                resp = self._storage.put(url, content=file, headers=headers)
            except httpx.TransportError as e:
                if last:
                    raise APIConnectionError(f"uploading to {where}: {e}") from e
            else:
                status = resp.status_code
                if resp.is_success or status == 412:
                    return
                if last or status not in _NOT_ACCEPTED | _MAYBE_DONE:
                    raise error_for_status(
                        status, f"uploading to {where}: {status} {resp.reason_phrase}"
                    )
                wait = _retry_after(resp)
            time.sleep(_backoff(attempt) if wait is None else wait)
        raise AssertionError("unreachable")

    def _allowed_storage_url(self, url: str) -> None:
        parts, gateway = urlsplit(url), urlsplit(self.base_url)
        if parts.scheme == "https":
            return
        host = (parts.hostname or "").lower()
        if (
            parts.scheme == "http"
            and gateway.scheme == "http"
            and (host in _LOOPBACK or host == (gateway.hostname or "").lower())
        ):
            return  # a plain-http gateway's own storage, or a local one
        raise PostTrainingError(
            f"refusing to use {url.split('?')[0]}: not an https URL"
        )

    def _get_storage(
        self, url: str, limit: int, out: BinaryIO
    ) -> "tuple[httpx.Response, str]":
        """GET `url`, following up to 5 redirects to allowed URLs, and write at
        most `limit` bytes of a successful reply to `out`; its sha256."""
        for _ in range(6):
            self._allowed_storage_url(url)
            with self._storage.stream("GET", url) as resp:
                if resp.is_redirect and "location" in resp.headers:
                    url = urljoin(url, resp.headers["location"])
                    continue
                if not resp.is_success:
                    resp.read()
                    return resp, ""
                digest, size = hashlib.sha256(), 0
                for chunk in resp.iter_bytes():
                    size += len(chunk)
                    if size > limit:
                        raise PostTrainingError(
                            f"downloading {url.split('?')[0]}: more than {limit} bytes"
                        )
                    digest.update(chunk)
                    out.write(chunk)
                return resp, digest.hexdigest()
        raise PostTrainingError(f"downloading {url.split('?')[0]}: too many redirects")

    def close(self) -> None:
        self.closed = True
        self._http.close()
        self._storage.close()
        if self._ahttp is not None and not _loop.on_loop_thread():
            try:  # closed on the loop it was made on
                _loop.submit(self._ahttp.aclose()).result(timeout=5)
            except Exception:  # noqa: BLE001 - closing anyway
                pass


class _RedactSignedURLs(logging.Filter):
    """Keeps signed storage URLs' credentials out of httpx's and httpcore's logs
    (request lines at INFO, response headers such as a redirect's `Location`
    at DEBUG): anyone with a signed URL can download until it expires."""

    _SIGNED = re.compile(
        r"\?[^\s'\"<>]*?(?:X-Amz-Signature|X-Amz-Credential|Signature=|sig=)[^\s'\"<>]*"
    )

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._SIGNED.sub("?<signed>", record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                self._SIGNED.sub("?<signed>", str(a))
                if self._SIGNED.search(str(a))
                else a
                for a in record.args
            )
        return True


# Filters apply to the logger a record is made on, so each one is named.
for _name in (
    "httpx",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
):
    logging.getLogger(_name).addFilter(_RedactSignedURLs())


class _AsyncOverSync(httpx.AsyncBaseTransport):
    """A sync-only custom transport (`transport=`), for the async client that
    samples on the SDK's loop: each request is sent by it in a worker thread."""

    def __init__(self, transport: httpx.BaseTransport) -> None:
        self._transport = transport

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        def send() -> httpx.Response:
            response = self._transport.handle_request(request)
            try:
                content = response.read()  # decoded, so the encoding headers go
            finally:
                response.close()
            headers = [
                (k, v)
                for k, v in response.headers.multi_items()
                if k.lower()
                not in ("content-encoding", "content-length", "transfer-encoding")
            ]
            return httpx.Response(
                response.status_code,
                headers=headers,
                content=content,
                extensions=response.extensions,
            )

        return await asyncio.get_running_loop().run_in_executor(None, send)


class _BillingPause:
    """One client's pause while its org is out of credit: when it began, the
    latest 402, and when it last said so. Shared by every request of the client,
    so parallel requests wait out one limit and log one line a minute."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._since: Optional[float] = None  # the pause's first 402
        self._latest = 0.0
        self._logged = -math.inf

    def pause(self, detail: str, limit: float) -> Optional[float]:
        """On a 402: how long to wait before sending it again, or None when the
        pause has lasted `limit` seconds (the caller raises BillingError)."""
        now = time.monotonic()
        with self._lock:
            if self._since is None or now - self._latest > BILLING_QUIET_S:
                self._since, self._logged = now, -math.inf
            self._latest = now
            paused = now - self._since
            if paused >= limit:
                if self._logged > -math.inf:  # said it was waiting: say it stopped
                    self._logged = -math.inf
                    logger.error(
                        "out of credit for %.0f s, the most the gateway allows: "
                        "giving up (BillingError)",
                        paused,
                    )
                return None
            if now - self._logged >= BILLING_LOG_EVERY_S:
                self._logged = now
                logger.warning(
                    "paused: %s. Retrying every %.0f s for up to %s (%.0f s so far)",
                    detail.rstrip("."),
                    BILLING_RETRY_S,
                    f"{limit / 60:.0f} min" if limit >= 120 else f"{limit:.0f} s",
                    paused,
                )
        return min(BILLING_RETRY_S, limit - paused)

    def resumed(self) -> None:
        """A request that needed credit was taken: any pause is over."""
        with self._lock:
            if self._since is None:
                return
            paused, self._since = time.monotonic() - self._since, None
        logger.warning("credit is back: resuming after %.0f s paused", paused)


def _detail(resp: httpx.Response) -> str:
    """The gateway's reason for an error reply, for a log line."""
    try:
        body = resp.json()
    except ValueError:
        return resp.reason_phrase or str(resp.status_code)
    detail = body.get("detail") if isinstance(body, dict) else body
    return str(detail or resp.reason_phrase)


def _seconds(value: Any, default: float) -> float:
    """A duration from the gateway's config, or `default` if it sent none or
    one that isn't a number of seconds >= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value) if math.isfinite(value) and value >= 0 else default


def _jittered(seconds: float) -> float:
    """`seconds` plus a random 0 to _JITTER of it: never less than asked."""
    return seconds * (1 + random.uniform(0, _JITTER))


def _window(ride_out: Union[bool, float]) -> Optional[float]:
    """`request`'s `ride_out` as seconds: True is RIDE_OUT_S, a number is itself
    (at most RIDE_OUT_S, at least 0), False is no window (counted retries)."""
    if ride_out is True:
        return RIDE_OUT_S
    if ride_out is False:
        return None
    return min(max(float(ride_out), 0.0), RIDE_OUT_S)


def _backoff(attempt: int) -> float:
    """Seconds before retrying after the `attempt`-th try: 0.5 s, doubling, up to
    8 s, jittered."""
    return _jittered(min(0.5 * 2 ** min(attempt, 8), 8.0))


def _retry_after(resp: httpx.Response) -> Optional[float]:
    """The seconds a `Retry-After` header asks for, capped and jittered, or None."""
    try:
        seconds = float(resp.headers.get("retry-after", ""))
    except ValueError:
        return None
    if not math.isfinite(seconds):  # "nan", "inf"
        return None
    return _jittered(min(max(seconds, 0.0), _MAX_RETRY_AFTER_S))


def _check_request_limit(value: Optional[int]) -> None:
    if value is not None and value <= _ENVELOPE_BYTES:
        raise ValueError(f"max_request_bytes must be over {_ENVELOPE_BYTES} bytes")


def _final(resp: httpx.Response) -> Any:
    """`_decode`, with the wait the gateway asked for kept on the error
    (`retry_after`), so a caller that polls again honours it."""
    try:
        return _decode(resp)
    except APIStatusError as e:
        e.retry_after = _retry_after(resp)  # type: ignore[attr-defined]
        raise


def _decode(resp: httpx.Response) -> Any:
    if resp.is_success:
        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:  # e.g. a proxy's HTML page with a 200
            raise PostTrainingError(
                f"{resp.request.method} {resp.request.url.path}: the reply "
                f"({resp.status_code}) isn't JSON"
            ) from None
    try:
        body = resp.json()
        detail = body.get("detail", body) if isinstance(body, dict) else body
    except ValueError:  # not JSON, e.g. a proxy's HTML error page
        body, detail = resp.text, resp.reason_phrase
    if resp.status_code == 413:
        detail = (
            f"{detail} (the gateway takes smaller requests than this client sends; "
            f"lower max_request_bytes= or {MAX_REQUEST_BYTES_ENV})"
        )
    where = f"{resp.request.method} {resp.request.url.path}"
    raise error_for_status(
        resp.status_code, f"{where}: {resp.status_code} {detail}", body
    )
