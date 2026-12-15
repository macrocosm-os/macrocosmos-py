"""`APIFuture`: what every call returns, as on Tinker.

Calls are submitted when they're made, in order, so `forward_backward` and
`optim_step` can be queued back to back. The result is fetched when it's asked
for: `.result()` blocks, `await future` doesn't.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import functools
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Generator, Generic, Optional, TypeVar

from . import _http
from .errors import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    RequestFailedError,
)

T = TypeVar("T")
U = TypeVar("U")

_NOT_YET = object()

# Errors that say nothing about the call itself (the network, a busy or
# restarting gateway, a timeout), so a future doesn't keep them: the next
# `.result()` tries again. Anything else is final.
_TRANSIENT = (APITimeoutError, APIConnectionError, InternalServerError, RateLimitError)

# Awaited futures wait in these threads. Waiting is mostly sleeping between
# polls, so a generous pool lets many samples be gathered at once.
_HICCUPS = tuple(e for e in _TRANSIENT if e is not APITimeoutError)
#: How long `.future()` keeps asking again after network errors with no
#: reply from the gateway in between.
HICCUP_PATIENCE_S = 1800.0  # the longest default wait, a training job's
_FUTURE_LOCK = threading.Lock()  # makes each APIFuture's .future() once
_WAITERS = ThreadPoolExecutor(
    max_workers=128, thread_name_prefix="macrocosmos-post-training"
)


class APIFuture(Generic[T]):
    """The result of a call to the gateway.

    `future.result(timeout=None)` waits for it and returns it, or raises the
    call's error. `await future` does the same without blocking the event loop.
    A timeout leaves the call running: ask again to keep waiting. So do
    network errors and a busy gateway (5xx, 429): only a final failure, such as
    the job failing, is kept and raised again on every later call.

    Awaited training futures wait in a shared pool of 128 threads, so gathering
    more than that many at once queues the rest. Samples don't: they run on the
    SDK's event loop (see `SamplingClient.sample`).
    """

    def __init__(
        self, resolve: Callable[[Optional[float]], T], *, label: str = ""
    ) -> None:
        self._resolve = resolve
        self._label = label
        self._lock = threading.Lock()
        self._value: Any = _NOT_YET
        self._error: Optional[Exception] = None
        self._concurrent: Optional["concurrent.futures.Future[T]"] = None

    @classmethod
    def completed(cls, value: T, *, label: str = "") -> "APIFuture[T]":
        future: APIFuture[T] = cls(lambda _timeout: value, label=label)
        future._value = value
        return future

    def result(self, timeout: Optional[float] = None) -> T:
        # A wait on a job is never part of a submission's cancellation: a load
        # waiting on the step before it mustn't cut that step's replay short,
        # nor be committed by it (`_http.CancelScope`).
        with _http.cancel_scope(None):
            return self._result(timeout)

    def _result(self, timeout: Optional[float]) -> T:
        deadline = None if timeout is None else time.monotonic() + timeout
        # Another thread may be waiting on this same call; wait our turn, within our timeout.
        if not self._lock.acquire(timeout=-1 if timeout is None else max(timeout, 0)):
            raise APITimeoutError(f"{self._label}: not finished after {timeout:g}s")
        try:
            if self._value is _NOT_YET and self._error is None:
                remaining = (
                    None if deadline is None else max(deadline - time.monotonic(), 0.0)
                )
                try:
                    self._value = self._resolve(remaining)
                except _TRANSIENT + (_http.Cancelled,):
                    # Not final: the call may still succeed (a cancelled waiter's
                    # wait isn't the job's outcome), so a later call retries.
                    raise
                except Exception as e:  # noqa: BLE001 - final: kept, and raised to every caller
                    self._error = e
                # Settled: drop the closure, so what it held (a step's data, the
                # previous step's future) can be freed.
                self._resolve = None  # type: ignore[assignment]
            if self._error is not None:
                raise self._error
            return self._value
        finally:
            self._lock.release()

    async def result_async(self, timeout: Optional[float] = None) -> T:
        if self.done():
            return self.result()
        # A waiter, not a submission: cancelling this await leaves the job's
        # own work (a replay, a later part) to finish for any other waiter.
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _WAITERS, functools.partial(self.result, timeout)
        )

    def __await__(self) -> Generator[Any, None, T]:
        return self.result_async().__await__()

    async def coroutine(self) -> T:
        """Tinker's: the result, awaited (`await future.coroutine()`)."""
        return await self.result_async()

    def future(self) -> "concurrent.futures.Future[T]":
        """Tinker's: a `concurrent.futures.Future` that resolves in the background;
        the same one on every call."""
        with _FUTURE_LOCK:
            if self._concurrent is None:
                self._concurrent = _WAITERS.submit(self._result_through_hiccups)
            return self._concurrent

    def _result_through_hiccups(self) -> T:
        # `.result()` recovers from a network error or a busy gateway when asked
        # again; this one is asked once, so it asks again itself. HICCUP_PATIENCE_S
        # bounds only the recovering: a wait lasts as long as the operation itself
        # does (a training job's timeout, a sample's progress clock). Recovery
        # starts again only after the gateway has actually answered.
        recovering_since: Optional[float] = None
        while True:
            began = time.monotonic()
            try:
                return self.result()
            except _HICCUPS:  # not a timeout: that's the operation's own outcome
                now = time.monotonic()
                if recovering_since is None or self._replied_since(began):
                    recovering_since = now
                if now - recovering_since >= HICCUP_PATIENCE_S:
                    raise
                time.sleep(1.0)
                self._recovering()

    def _recovering(self) -> None:
        """Called before `.future()` asks again after a network error."""

    def _replied_since(self, when: float) -> bool:
        """Whether the gateway answered this future's wait since `when`. Its
        requests are sent from the waiting thread."""
        return _http.last_reply() >= when

    def then(self, fn: Callable[[T], U], *, label: str = "") -> "APIFuture[U]":
        """A future of `fn(result)`, resolved when it's asked for."""
        return APIFuture(
            lambda timeout: fn(self.result(timeout)), label=label or self._label
        )

    def done(self) -> bool:
        return self._value is not _NOT_YET or self._error is not None

    def __repr__(self) -> str:
        state = (
            "failed"
            if self._error is not None
            else "done"
            if self.done()
            else "pending"
        )
        return f"<APIFuture {self._label} {state}>"


class ClientFuture(APIFuture[T]):
    """A future of a client (`create_lora_training_client`,
    `save_weights_and_get_sampling_client`). As with Tinker's backcompat futures,
    it can also be used as the client itself: an attribute it doesn't have waits
    for the client and is taken from it. That use is deprecated on Tinker too;
    call `.result()` or `await` it."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        global _WARNED_CLIENT_FUTURE
        if not _WARNED_CLIENT_FUTURE:
            _WARNED_CLIENT_FUTURE = True
            warnings.warn(
                f"using the future from {self._label or 'this call'} as the client is "
                "deprecated, as on Tinker; call .result() or await it",
                DeprecationWarning,
                stacklevel=2,
            )
        return getattr(self.result(), name)


_WARNED_CLIENT_FUTURE = False


#: The longest pause between two polls of a job.
MAX_POLL_DELAY_S = 2.0


def poll(
    fetch: Callable[[], Any],
    ready: Callable[[Any], bool],
    *,
    timeout: Optional[float],
    what: str,
    on_wait: Optional[Callable[[], None]] = None,
) -> Any:
    """Call `fetch` until `ready(reply)`, backing off from 0.2 s to `MAX_POLL_DELAY_S`.
    `on_wait()`, if given, runs after each reply that isn't ready. A fetch that
    fails on a busy or unreachable gateway counts as not ready: the same job is
    read again until `timeout`, as Tinker's futures do (see `Outage`), honouring
    a `Retry-After` the gateway sent between polls. A single poll's own
    retries aren't bounded by `timeout`."""
    deadline = None if timeout is None else time.monotonic() + timeout
    delay = 0.2
    outage = Outage(deadline)
    while True:
        wait = delay
        try:
            reply = fetch()
        except _HICCUPS as e:
            wait = max(delay, outage.failed(e))
        else:
            outage.over()
            if ready(reply):
                return reply
        if on_wait is not None:
            on_wait()
        if deadline is not None and time.monotonic() + wait > deadline:
            raise APITimeoutError(f"{what}: not finished after {timeout:g}s")
        time.sleep(wait)
        delay = min(delay * 1.5, MAX_POLL_DELAY_S)


class Outage:
    """Failed polls in a row, as Tinker's futures ride them out: a busy or
    unreachable gateway (5xx, 429, dropped connections) doesn't end a wait for
    a job the gateway took; the poll's own deadline does. With no deadline, the
    last error is raised after HICCUP_PATIENCE_S of failures in a row. A poll
    that gets a reply ends the outage."""

    def __init__(self, deadline: Optional[float]) -> None:
        self._deadline = deadline
        self._since: Optional[float] = None

    def failed(self, error: BaseException) -> float:
        """Count a failed poll; return the wait the gateway asked for (0 if
        none), or raise `error` once the outage has lasted too long."""
        now = time.monotonic()
        if self._since is None:
            self._since = now
        if self._deadline is None and now - self._since >= HICCUP_PATIENCE_S:
            raise error
        return getattr(error, "retry_after", None) or 0.0

    def over(self) -> None:
        self._since = None


def fetch_job(gateway: Any, handle: str) -> Dict[str, Any]:
    """A training job's state now (`GET .../training/{handle}`): pending, done or
    failed. A finished one is here now, so the gateway is told it can remove it."""
    job = gateway.request("GET", f"/training/{handle}")
    if isinstance(job, dict) and job.get("state") in ("done", "failed"):
        gateway.release(f"/training/{handle}")
    return job


def job_phase(job: Any) -> Optional[str]:
    """Where a pending training job is, in words, from the gateway's `phase` and
    `ahead`; None from an older gateway that doesn't send them."""
    phase = job.get("phase") if isinstance(job, dict) else None
    if phase == "waiting_for_capacity":
        ahead = job.get("ahead")
        if isinstance(ahead, int) and not isinstance(ahead, bool):
            sessions = "session" if ahead == 1 else "sessions"
            return f"waiting for a free trainer GPU, {ahead} {sessions} ahead"
        return "waiting for a free trainer GPU"
    if phase == "queued":
        return "queued for its trainer"
    if phase == "running":
        return "running on a trainer"
    return None


def wait_for_job(
    gateway: Any,
    handle: str,
    timeout: Optional[float],
    *,
    what: str = "",
    on_wait: Optional[Callable[[Any], None]] = None,
) -> Any:
    """Wait for a training job (`GET .../training/{handle}`) and return its result.

    Only `done` and `failed` are final; any other state keeps it waiting.
    `on_wait(job)` runs after each poll that isn't final, with the last answer
    read (None until one is). A timeout says where the job last was.
    """
    last: Dict[str, Any] = {}

    def fetch() -> Any:
        last["job"] = fetch_job(gateway, handle)
        return last["job"]

    try:
        job = poll(
            fetch,
            lambda j: j.get("state") in ("done", "failed"),
            timeout=timeout,
            what=what or handle,
            on_wait=None if on_wait is None else lambda: on_wait(last.get("job")),
        )
    except APITimeoutError as e:
        where = job_phase(last.get("job"))
        if where is None:
            raise
        raise APITimeoutError(f"{e} ({where})") from None
    if job["state"] == "failed":
        raise RequestFailedError(
            f"{what or handle} failed: {job.get('error') or 'no reason given'}",
            handle=handle,
        )
    return job.get("result") or {}


def run_in(
    executor: ThreadPoolExecutor, fn: Callable[..., T], *args: Any, **kwargs: Any
) -> "asyncio.Future[T]":
    """Run a blocking submission (an `*_async` call) in `executor` from async
    code. Cancelling the await stops it while the gateway has taken nothing of
    it: its requests send nothing more (`_http.Cancelled` in the thread, which
    nobody reads). Once a write of it may have been taken, it finishes, so the
    SDK's state stays the trainer's (`_http.CancelScope`)."""
    scope = _http.CancelScope()

    def call() -> T:
        with _http.cancel_scope(scope):
            return fn(*args, **kwargs)

    future = asyncio.get_running_loop().run_in_executor(executor, call)
    future.add_done_callback(lambda f: scope.event.set() if f.cancelled() else None)
    return future
