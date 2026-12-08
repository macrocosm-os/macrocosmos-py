"""The SDK's own event loop, in one background thread, as Tinker's client has.

Samples run there from start to finish (send, wait out a credit pause, poll,
send again after a sampler failure), so `sample()` returns at once wherever it
is called from, and awaiting its future holds no thread.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import Any, Coroutine, Optional, TypeVar

T = TypeVar("T")

_lock = threading.Lock()
_loop: Optional[asyncio.AbstractEventLoop] = None
_thread: Optional[threading.Thread] = None


def get_loop() -> asyncio.AbstractEventLoop:
    """The background loop, started on first use. A daemon thread: it never
    keeps the interpreter alive."""
    global _loop, _thread
    with _lock:
        if _loop is None or not _thread or not _thread.is_alive():
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="macrocosmos-post-training-loop",
                daemon=True,
            )
            thread.start()
            _loop, _thread = loop, thread
        return _loop


def on_loop_thread() -> bool:
    return _thread is not None and threading.current_thread() is _thread


def submit(coro: Coroutine[Any, Any, T]) -> "concurrent.futures.Future[T]":
    """Run `coro` on the background loop. Cancelling the returned future
    cancels the coroutine where it is waiting."""
    return asyncio.run_coroutine_threadsafe(coro, get_loop())
