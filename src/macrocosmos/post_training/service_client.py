from __future__ import annotations

import atexit
import logging
import threading
import time
from typing import Any, Dict, List, NoReturn, Optional, Set

import httpx

from ._http import Gateway
from .errors import (
    APIStatusError,
    NotSupportedError,
    PostTrainingError,
    RequestFailedError,
)
from .futures import _TRANSIENT, _WAITERS, APIFuture, ClientFuture, run_in, wait_for_job
from .rest_client import RestClient, fetch_model_info, parse_path
from .sampling_client import SamplingClient
from .training_client import DEFAULT_TRAIN_TIMEOUT_S, TrainingClient, adam_settings

logger = logging.getLogger(__name__)

# While a session is open the client tells the gateway it's still there, so a
# session whose script died (a hard kill, a laptop gone to sleep) is closed
# instead of holding GPUs. Same period and warning as Tinker.
HEARTBEAT_PERIOD_S = 10.0
HEARTBEAT_WARN_AFTER_S = 120.0
# The session is gone (410), or the gateway has no heartbeat route (404/405):
# stop sending for that session.
_STOP_BEATING = (404, 405, 410)


class PostTrainingClient:
    """The entry point. Owns every session it opens. Also available as
    `ServiceClient`, its name on Tinker.

        import macrocosmos as mc

        with mc.PostTrainingClient() as client:
            training_client = client.create_lora_training_client(
                base_model="Qwen/Qwen3-8B", rank=32
            ).result()
            ...

    Unlike Tinker, a session reserves GPUs for you while it's open. Leaving the
    `with` block or calling `close()` closes every session this client opened,
    and so does the interpreter exiting.

    The API key comes from `api_key=` or `MACROCOSMOS_POST_TRAINING_API_KEY`, the URL from
    `base_url=` or `MACROCOSMOS_POST_TRAINING_BASE_URL`, else the Macrocosmos
    gateway (`https://iota-post-training-gateway.api.macrocosmos.ai`).

    Training data goes out in requests of at most `max_request_bytes` (bigger
    batches are split), with at most `max_inflight_bytes` of a session's data
    queued at once, as on Tinker. The gateway sets both (5 MiB and 50 MiB today);
    pass them, or set `MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES` /
    `..._MAX_INFLIGHT_BYTES`, to override it.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        *,
        app_name: Optional[str] = None,
        timeout: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
        max_request_bytes: Optional[int] = None,
        max_inflight_bytes: Optional[int] = None,
        **_tinker_options: Any,  # user_metadata, project_id, display_name: accepted, unused
    ) -> None:
        self._gw = Gateway(
            api_key,
            base_url,
            timeout=timeout,
            app_name=app_name,
            transport=transport,
            max_request_bytes=max_request_bytes,
            max_inflight_bytes=max_inflight_bytes,
        )
        self._sessions: List[str] = []
        self._closed: Set[str] = set()
        # This client's training clients by model id, so a saved path can be sampled.
        self._trainers: Dict[str, TrainingClient] = {}
        self._lock = threading.Lock()
        # Sessions being opened right now: close() waits for them, so a session
        # opened while closing is still closed.
        self._opening = 0
        self._opened = threading.Condition(self._lock)
        self._closing = False
        self._stop_beating = threading.Event()
        self._unbeaten: Set[str] = set()  # sessions the heartbeat has given up on
        self._heartbeat: Optional[threading.Thread] = None

    # --- clients --------------------------------------------------------------------

    def create_lora_training_client(
        self,
        base_model: str,
        rank: int = 32,
        seed: Optional[int] = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = True,
        user_metadata: Optional[Dict[str, str]] = None,
        optimizer: Any = None,
        *,
        max_output_tokens: Optional[int] = None,
        **_: Any,
    ) -> APIFuture[TrainingClient]:
        """Open a session and create a LoRA adapter on `base_model`.

        `max_output_tokens` is the longest completion the session will be asked for.
        `user_metadata` is accepted, as on Tinker, and not stored. `optimizer` may
        only be Adam (the default); another raises `NotSupportedError`.

        The session opens and the model is requested when this is called, so
        errors such as an unknown base model are raised here. `.result()` waits
        for the model to be built and returns its `TrainingClient`.
        """
        if optimizer is not None:  # refused before a session opens
            adam_settings(optimizer, "create_lora_training_client")
        session_id = self._open_session(
            base_model, lora_rank=rank, max_output_tokens=max_output_tokens
        )
        lora: Dict[str, Any] = {
            "rank": rank,
            "train_mlp": train_mlp,
            "train_attn": train_attn,
            "train_unembed": train_unembed,
        }
        if seed is not None:
            lora["seed"] = seed
        try:
            # The session already has the base model.
            created = self._gw.request(
                "POST", f"/sessions/{session_id}/models", {"lora": lora}
            )
            if not (
                isinstance(created, dict)
                and isinstance(created.get("handle"), str)
                and isinstance(created.get("model_id"), str)
            ):
                raise PostTrainingError(
                    "creating the model: the gateway's reply has no job handle and "
                    f"model id: {created!r:.200}"
                )
        except BaseException:
            self._release(session_id)  # don't hold GPUs for a model that won't exist
            raise

        def resolve(timeout: Optional[float]) -> TrainingClient:
            try:
                result = wait_for_job(
                    self._gw,
                    created["handle"],
                    DEFAULT_TRAIN_TIMEOUT_S if timeout is None else timeout,
                    what=f"creating the LoRA on {base_model}",
                )
            except _TRANSIENT:
                raise  # wait again to retry
            except BaseException:  # failed for good (the job, or a 404 on it)
                self._release(session_id)
                raise
            try:
                info = fetch_model_info(self._gw, created["model_id"])
            except _TRANSIENT:
                raise  # wait again to retry
            except BaseException:
                self._release(session_id)
                raise
            trainer = TrainingClient(
                self._gw, session_id, info, step=result.get("step") or 0
            )
            self._trainers[trainer.model_id] = trainer
            return trainer

        return ClientFuture(resolve, label=f"create_lora_training_client({base_model})")

    def create_sampling_client(
        self,
        model_path: Optional[str] = None,
        base_model: Optional[str] = None,
        **_: Any,
    ) -> SamplingClient:
        """A sampler for a save from one of this client's open training sessions
        (`model_path`, as `save_weights_for_sampler()` returns it), or for a base
        model in a session of its own (`base_model`).

        As on Tinker, `.result()` and `await` on it give the sampler itself."""
        if model_path is not None:
            return self._sampler_for_save(model_path, base_model)
        if base_model is None:
            raise ValueError("pass model_path= or base_model=")
        session_id = self._open_session(base_model)
        return SamplingClient(
            self._gw, session_id, base_model=base_model, model_path=model_path
        )

    async def create_lora_training_client_async(
        self, base_model: str, rank: int = 32, **kw: Any
    ) -> TrainingClient:
        future = await run_in(
            _WAITERS, self.create_lora_training_client, base_model, rank, **kw
        )
        return await future

    async def create_sampling_client_async(
        self,
        model_path: Optional[str] = None,
        base_model: Optional[str] = None,
        **kw: Any,
    ) -> SamplingClient:
        return await run_in(
            _WAITERS, self.create_sampling_client, model_path, base_model, **kw
        )

    def get_server_capabilities(self) -> NoReturn:
        raise NotSupportedError(
            "listing the base models isn't supported yet; pass base_model= by name, "
            'e.g. "Qwen/Qwen3-4B"'
        )

    def create_training_client_from_state(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError("resuming from a checkpoint is not supported yet")

    create_training_client_from_state_with_optimizer = create_training_client_from_state

    async def create_training_client_from_state_async(
        self, *args: Any, **kwargs: Any
    ) -> NoReturn:
        self.create_training_client_from_state(*args, **kwargs)

    create_training_client_from_state_with_optimizer_async = (
        create_training_client_from_state_async
    )

    def create_rest_client(self) -> RestClient:
        """Tinker's `RestClient`: here, signed download URLs for saved adapters."""
        return RestClient(self._gw)

    # --- sessions -------------------------------------------------------------------

    @property
    def session_ids(self) -> List[str]:
        """Every session this client opened, open or closed."""
        return list(self._sessions)

    def close(
        self, status: Optional[str] = None, detail: Optional[str] = None
    ) -> APIFuture[None]:
        """Close every session this client opened. Safe to call more than once.

        `status` and `detail` are accepted, as on Tinker (`close("success")`),
        and not used. Returns a finished future, so `.result()` and `await` work.
        """
        self._stop_beating.set()
        with self._opened:
            self._closing = True
            while self._opening:
                self._opened.wait()
            still_open = [s for s in self._sessions if s not in self._closed]
        errors = []
        for session_id in still_open:
            try:
                self._close_session(session_id)
            except Exception as e:  # noqa: BLE001 - try every session, then report
                errors.append(f"{session_id}: {e}")
        if errors:  # stays registered, so exit tries again
            raise RequestFailedError("could not close sessions: " + "; ".join(errors))
        _OPEN_CLIENTS.discard(self)
        self._gw.close()
        return APIFuture.completed(None, label="close")

    def __enter__(self) -> "PostTrainingClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise  # otherwise the with-body's own exception is the one to see

    def __repr__(self) -> str:
        return f"PostTrainingClient({self._gw.base_url!r}, sessions={self._sessions})"

    def _sampler_for_save(
        self, model_path: str, base_model: Optional[str]
    ) -> SamplingClient:
        model_id, _ = parse_path(model_path)
        trainer = self._trainers.get(model_id)
        if trainer is None or trainer.session_id in self._closed:
            raise NotSupportedError(
                f"can't sample {model_path!r}: samplers load saves from this client's "
                "open training sessions only"
            )
        trained_on = trainer.get_info().model_data.model_name
        if base_model is not None and base_model != trained_on:
            raise ValueError(
                f"{model_path!r} was trained on {trained_on!r}, not {base_model!r}"
            )
        return trainer.create_sampling_client(model_path)

    def _open_session(
        self,
        base_model: str,
        *,
        lora_rank: Optional[int] = None,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        requirements: Dict[str, Any] = {}
        if lora_rank is not None:
            requirements["max_lora_rank"] = lora_rank
        if max_output_tokens is not None:
            requirements["max_output_tokens"] = max_output_tokens
        body = {"base_model": base_model, "requirements": requirements}
        # Not retried blindly: a retry could open a second session. If the
        # connection drops after sending, the session may exist anyway; the
        # gateway's idle timeout closes it.
        with self._opened:
            if self._closing:
                raise PostTrainingError("this client is closed")
            self._opening += 1
            # Registered before sending, so exit waits for this open and closes it.
            _OPEN_CLIENTS.add(self)
        session: Optional[Dict[str, Any]] = None
        try:
            session = self._gw.request("POST", "/sessions", body, idempotent=False)
        finally:
            with self._opened:
                self._opening -= 1
                if session is not None:
                    self._sessions.append(session["session_id"])
                    self._start_heartbeat()
                elif not self._sessions and not self._opening:
                    _OPEN_CLIENTS.discard(self)  # nothing of this client to close
                self._opened.notify_all()
        return session["session_id"]

    def _start_heartbeat(self) -> None:
        # Called with the lock held. A daemon thread: it never keeps the
        # interpreter alive, and exit closes the sessions anyway.
        if self._heartbeat is None:
            self._heartbeat = threading.Thread(
                target=self._beat, name="post-training-heartbeat", daemon=True
            )
            self._heartbeat.start()

    def _beat(self) -> None:
        """Every HEARTBEAT_PERIOD_S, tell the gateway each open session is alive.

        One try per beat, short timeout: a missed beat is made up by the next.
        """
        last_ok = time.monotonic()
        warned = False
        while not self._stop_beating.wait(HEARTBEAT_PERIOD_S):
            with self._lock:
                beating = [
                    s
                    for s in self._sessions
                    if s not in self._closed and s not in self._unbeaten
                ]
            failed: Optional[Exception] = None
            for session_id in beating:
                if self._stop_beating.is_set():
                    return
                try:
                    self._gw.request(
                        "POST",
                        f"/sessions/{session_id}/heartbeat",
                        retries=0,
                        timeout=10.0,
                    )
                except APIStatusError as e:
                    if e.status_code in _STOP_BEATING:
                        with self._lock:
                            self._unbeaten.add(session_id)
                        if e.status_code == 410:
                            logger.warning(
                                "session %s was closed by the gateway: %s",
                                session_id,
                                e,
                            )
                        continue
                    failed = e
                except Exception as e:  # noqa: BLE001 - a network blip; next beat retries
                    failed = e
            if failed is None:
                last_ok, warned = time.monotonic(), False
            elif not warned and time.monotonic() - last_ok > HEARTBEAT_WARN_AFTER_S:
                warned = True
                logger.warning(
                    "session heartbeats have failed for %.0f s (%s). Your connection "
                    "may be unreliable; if this persists, the gateway closes the session.",
                    time.monotonic() - last_ok,
                    failed,
                )

    def _close_session(self, session_id: str) -> None:
        # Short and retried once: this runs on Ctrl-C and at exit, where waiting
        # minutes would be worse than leaving it to the gateway's idle timeout.
        self._gw.request(
            "POST", f"/sessions/{session_id}/close", retries=1, timeout=10.0
        )
        with self._lock:
            self._closed.add(session_id)

    def _release(self, session_id: str) -> None:
        """Close a session now, on an error path: never raises over the original error."""
        try:
            self._close_session(session_id)
        except Exception:  # noqa: BLE001 - close() and exit try again
            pass


# Clients with sessions still open. Held strongly on purpose: a client that is
# garbage-collected (say only its TrainingClient was kept) must still have its
# sessions closed at exit.
_OPEN_CLIENTS: Set[PostTrainingClient] = set()

#: Tinker's name for the entry point, so ported scripts keep working.
ServiceClient = PostTrainingClient


def _close_open_clients() -> None:
    """Close sessions left open by scripts that don't use `with`.

    A hard kill skips this; the gateway's idle timeout closes those sessions.
    """
    for client in list(_OPEN_CLIENTS):
        try:
            client.close()
        except Exception:  # noqa: BLE001 - the interpreter is exiting anyway
            pass


# Close sessions before the interpreter waits for the SDK's worker threads (which
# can be in a long wait for a job): threading's exit hooks run before `atexit`'s,
# newest first, after concurrent.futures' own.
try:
    threading._register_atexit(_close_open_clients)  # type: ignore[attr-defined]
except (AttributeError, RuntimeError):  # pragma: no cover - before Python 3.9
    atexit.register(_close_open_clients)
