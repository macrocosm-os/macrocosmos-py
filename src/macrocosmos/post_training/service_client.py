from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import logging
import os
import re
import secrets
import threading
import time
import urllib.parse
from typing import Any, Dict, Iterator, List, Optional, Set

import httpx

from . import _http
from ._http import Gateway
from .errors import (
    APITimeoutError,
    ConflictError,
    NotFoundError,
    NotSupportedError,
    PostTrainingError,
    RequestFailedError,
    UnprocessableEntityError,
    refuse_options,
    unsupported,
)
from .futures import (
    _TRANSIENT,
    _WAITERS,
    APIFuture,
    ClientFuture,
    job_phase,
    run_in,
    wait_for_job,
)
from .rest_client import (
    RestClient,
    fetch_capabilities,
    fetch_model_info,
    parse_path,
    parse_state_path,
)
from .sampling_client import BASE_VERSION, SamplingClient
from .types import GetServerCapabilitiesResponse
from .training_client import DEFAULT_TRAIN_TIMEOUT_S, TrainingClient, adam_settings

logger = logging.getLogger(__name__)

# Tinker's ServiceClient options (and its HTTP client's), accepted and not used.
_TINKER_CLIENT_OPTIONS = frozenset(
    {
        "user_metadata",
        "display_name",
        "default_headers_overrides",
        "default_headers",
        "default_query",
        "max_retries",
        "http_client",
    }
)

# A LoRA create still waiting this long says so, with its place in the queue when the
# gateway gives it, then again every CREATE_NOTICE_EVERY_S, or sooner when that place
# changes (at most every CREATE_NOTICE_AFTER_S): it is usually waiting for a trainer GPU.
CREATE_NOTICE_AFTER_S = 30.0
CREATE_NOTICE_EVERY_S = 300.0

#: The LoRA rank when none is given, as on Tinker.
DEFAULT_LORA_RANK = 32


class PostTrainingClient:
    """The entry point. Owns every session it opens. Also available as
    `ServiceClient`, its name on Tinker.

        import macrocosmos as mc

        with mc.PostTrainingClient() as client:
            training_client = client.create_lora_training_client(
                base_model="Qwen/Qwen3.5-4B", rank=32
            ).result()
            ...

    Unlike Tinker, a session reserves GPUs for you while it's open. Leaving the
    `with` block or calling `close()` closes every session this client opened,
    and so does the interpreter exiting.

    The API key comes from `api_key=`, `MACROCOSMOS_POST_TRAINING_API_KEY`, or the
    key `mc auth login` saved; the URL from
    `base_url=` or `MACROCOSMOS_POST_TRAINING_BASE_URL`, else the Macrocosmos
    gateway (`https://iota-post-training-gateway.api.macrocosmos.ai`).

    Training data goes out in requests of at most `max_request_bytes` (bigger
    batches are split), with at most `max_inflight_bytes` of a session's data
    queued at once, as on Tinker. The gateway sets both (5 MiB and 50 MiB today);
    pass them, or set `MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES` /
    `..._MAX_INFLIGHT_BYTES`, to override it.

    A sample waits up to `sample_timeout` seconds for its result (2 hours by
    default, as Tinker's progress timeout; 0: no limit), or
    `MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S`. `.result(timeout=...)` bounds a
    single wait without giving up on the sample.

    Sessions open in your organization's project `project_id=` (as on Tinker) or
    `project_name=`, not both; else `MACROCOSMOS_POST_TRAINING_PROJECT_ID` or
    `..._PROJECT_NAME`; else its Default project.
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
        sample_timeout: Optional[float] = None,
        project_id: Optional[str] = None,
        project_name: Optional[str] = None,
        **tinker_options: Any,
    ) -> None:
        unknown = sorted(set(tinker_options) - _TINKER_CLIENT_OPTIONS)
        if unknown:  # a typo (projct_id=) must not quietly use the defaults
            raise TypeError(
                f"PostTrainingClient() got an unexpected keyword argument {unknown[0]!r}"
            )
        _check_positional(api_key, base_url)
        self._project = _project(project_id, project_name)
        self._gw = Gateway(
            api_key,
            base_url,
            timeout=timeout,
            app_name=app_name,
            transport=transport,
            max_request_bytes=max_request_bytes,
            max_inflight_bytes=max_inflight_bytes,
            sample_timeout=sample_timeout,
        )
        self._sessions: List[str] = []
        self._closed: Set[str] = set()
        # Ids of opens that failed after a send may have opened them, still to
        # close: close() and exit try again until the close lands or is a 404.
        self._strays: Set[str] = set()
        # This client's training clients by model id, so a saved path can be sampled.
        self._trainers: Dict[str, TrainingClient] = {}
        self._lock = threading.Lock()
        # Sessions being opened right now: close() waits for them, so a session
        # opened while closing is still closed.
        self._opening = 0
        self._opened = threading.Condition(self._lock)
        self._closing = False

    # --- clients --------------------------------------------------------------------

    def create_lora_training_client(
        self,
        base_model: str,
        rank: int = DEFAULT_LORA_RANK,
        seed: Optional[int] = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = True,
        user_metadata: Optional[Dict[str, str]] = None,
        optimizer: Any = None,
        *,
        max_output_tokens: Optional[int] = None,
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
            # Out of credit fails here at once, as opening the session does.
            # Its own cancellation scope: the session's open committed the async
            # caller's, but until the gateway may have taken the create, a cancel
            # still stops its resends (and the session is closed below).
            outer = _http._scope.current
            inner = None
            if outer is not None:
                inner = _http.CancelScope()
                inner.event = outer.event
            with _http.cancel_scope(inner) if inner is not None else _no_scope():
                created = self._gw.request(
                    "POST",
                    f"/sessions/{session_id}/models",
                    {"lora": lora},
                    pause_on_billing=False,
                    ride_out=True,  # a busy gateway at startup pauses, as training does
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

        # The create job's result, kept: the gateway removes a finished job shortly
        # after it is read, so waiting again (to retry the model's info) can't.
        read: Dict[str, Any] = {}
        started = time.monotonic()
        # When the next notice is due, when the last one went out and the place it said.
        told: Dict[str, Any] = {
            "next": started + CREATE_NOTICE_AFTER_S,
            "last": None,
            "where": None,
        }

        def tell_waiting(job: Any) -> None:
            now = time.monotonic()
            where = job_phase(job) or told["where"]
            moved = (
                told["last"] is not None
                and where != told["where"]
                and now - told["last"] >= CREATE_NOTICE_AFTER_S
            )
            if now < told["next"] and not moved:
                return
            told.update(next=now + CREATE_NOTICE_EVERY_S, last=now, where=where)
            if where is None:  # a gateway that doesn't say where it is
                logger.warning(
                    "session %s: creating the LoRA on %s has waited %.0fs, usually for "
                    "a trainer GPU to be free or to start. Still waiting.",
                    session_id,
                    base_model,
                    now - started,
                )
                return
            logger.warning(
                "session %s: creating the LoRA on %s has waited %.0fs so far: %s.",
                session_id,
                base_model,
                now - started,
                where,
            )

        def resolve(timeout: Optional[float]) -> TrainingClient:
            limit = DEFAULT_TRAIN_TIMEOUT_S if timeout is None else timeout
            deadline = time.monotonic() + limit
            try:
                if "result" not in read:
                    read["result"] = wait_for_job(
                        self._gw,
                        created["handle"],
                        limit,
                        what=f"creating the LoRA on {base_model}",
                        on_wait=tell_waiting,
                    )
                result = read["result"]
            except _TRANSIENT:
                raise  # wait again to retry
            except BaseException:  # failed for good (the job, or a 404 on it)
                self._release(session_id)
                raise
            try:
                # Ridden out like a training call, but within the caller's time.
                info = fetch_model_info(
                    self._gw,
                    created["model_id"],
                    ride_out=True,
                    deadline=deadline,
                )
            except _TRANSIENT as e:
                if time.monotonic() >= deadline and not isinstance(e, APITimeoutError):
                    # The job's answer is kept: waiting again reads only the info.
                    raise APITimeoutError(
                        f"creating the LoRA on {base_model}: not finished after "
                        f"{limit:g}s (the gateway is busy: {e})"
                    ) from e
                raise  # wait again to retry
            except BaseException:
                self._release(session_id)
                raise
            trainer = TrainingClient(
                self._gw, session_id, info, step=result.get("step") or 0
            )
            self._trainers[trainer.model_id] = trainer
            return trainer

        future = ClientFuture(
            resolve, label=f"create_lora_training_client({base_model})"
        )
        future._session_id = session_id  # type: ignore[attr-defined]

        def abandon() -> None:
            """No one can get this trainer any more (an async caller that failed
            or was cancelled): close the session it opened, whatever became of
            the model, rather than leave it holding a GPU."""
            try:
                _WAITERS.submit(self._release, session_id)
            except RuntimeError:  # the interpreter is shutting down: close it now
                self._release(session_id)

        future._abandon = abandon  # type: ignore[attr-defined]
        return future

    def create_sampling_client(
        self,
        model_path: Optional[str] = None,
        base_model: Optional[str] = None,
        retry_config: Any = None,
        record_stability_info: bool = False,
    ) -> SamplingClient:
        """A sampler for one of your saved adapters (`model_path`, as
        `save_weights_for_sampler()` returns it: any of your runs', open or
        closed, kept 7 days), sampled on this client's open training session on
        the save's base model, or a sampling session of its own; or for a base
        model (`base_model`). `retry_config` and `record_stability_info` aren't
        supported yet.

        A base-model sampler shares this client's newest open training session on
        the same base model, if it has one, rather than open a session of its own:
        distillation's teacher, on one session with its student. It samples the
        base model, never the session's adapter, is billed to that session, and
        stops working when it closes. A sampler of another model (an eval, or a
        bigger teacher) opens its own session, so it neither dies with a training
        session nor is billed to one.

        As on Tinker, `.result()` and `await` on it give the sampler itself."""
        refuse_options(
            "create_sampling_client",
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )
        if model_path is not None:
            return self._sampler_for_save(model_path, base_model)
        if base_model is None:
            raise ValueError("pass model_path= or base_model=")
        trainer = self._teacher_session(base_model)
        if trainer is not None:
            return SamplingClient(
                self._gw,
                trainer.session_id,
                base_model=base_model,
                version=BASE_VERSION,
                tokenizer_id=trainer.get_info().model_data.tokenizer_id,
            )
        session_id = self._open_session(base_model)
        return SamplingClient(
            self._gw, session_id, base_model=base_model, model_path=model_path
        )

    async def create_lora_training_client_async(
        self, base_model: str, rank: int = DEFAULT_LORA_RANK, **kw: Any
    ) -> TrainingClient:
        return await _owned_async(
            self.create_lora_training_client, base_model, rank=rank, **kw
        )

    async def create_sampling_client_async(
        self,
        model_path: Optional[str] = None,
        base_model: Optional[str] = None,
        **kw: Any,
    ) -> SamplingClient:
        return await run_in(
            _WAITERS, self.create_sampling_client, model_path, base_model, **kw
        )

    def get_server_capabilities(self) -> GetServerCapabilitiesResponse:
        """The base models a session can be opened on: each one's `model_name`
        is a `base_model` for `create_lora_training_client`."""
        return fetch_capabilities(self._gw)

    async def get_server_capabilities_async(self) -> GetServerCapabilitiesResponse:
        return await run_in(_WAITERS, self.get_server_capabilities)

    copy_weights = unsupported("copying weights between accounts")
    create_custom_loss = unsupported("custom loss functions")
    get_console_url = unsupported("a web console for training runs")

    def get_telemetry(self) -> None:
        """None: this client sends no telemetry."""
        return None

    def create_training_client_from_state(
        self,
        path: str,
        base_model: Optional[str] = None,
        user_metadata: Optional[Dict[str, str]] = None,
        weights_access_token: Optional[str] = None,
        optimizer: Any = None,
    ) -> APIFuture[TrainingClient]:
        """A new training session from a saved state (`save_state`'s path, or
        `mc://{model_id}/latest`): on the state's base model and LoRA rank, with
        its weights and step; AdamW starts fresh.

        `base_model`, if given, must be the state's. `user_metadata` is accepted,
        as on Tinker, and not stored. `optimizer` may only be Adam. Loading
        another account's state (`weights_access_token`) isn't supported yet."""
        if optimizer is not None:
            adam_settings(optimizer, "create_training_client_from_state")
        base_model = _model_name(base_model)
        return self._from_state(
            path, optimizer=False, base_model=base_model, token=weights_access_token
        )

    def create_training_client_from_state_with_optimizer(
        self,
        path: str,
        base_model: Optional[str] = None,
        user_metadata: Optional[Dict[str, str]] = None,
        weights_access_token: Optional[str] = None,
    ) -> APIFuture[TrainingClient]:
        """As `create_training_client_from_state`, with AdamW's moments too: the
        run resumes exactly where the state was saved."""
        base_model = _model_name(base_model)
        return self._from_state(
            path, optimizer=True, base_model=base_model, token=weights_access_token
        )

    def _from_state(
        self,
        path: str,
        *,
        optimizer: bool,
        base_model: Optional[str],
        token: Optional[str],
    ) -> APIFuture[TrainingClient]:
        refuse_options("create_training_client_from_state", weights_access_token=token)
        try:
            source = fetch_model_info(self._gw, parse_state_path(path), ride_out=True)
        except NotFoundError as e:
            raise NotFoundError(
                f"{e} (resuming from {path})", status_code=404, body=e.body
            ) from None
        trained_on = source.model_data.model_name or source.model_name or ""
        if base_model is not None and base_model != trained_on:
            raise ValueError(
                f"{path!r} was trained on {trained_on!r}, not {base_model!r}"
            )
        created = self.create_lora_training_client(
            trained_on, rank=source.lora_rank or DEFAULT_LORA_RANK
        )

        job: Dict[str, Any] = {}  # the load, once sent: a later wait polls it again

        def resolve(timeout: Optional[float]) -> TrainingClient:
            deadline = None if timeout is None else time.monotonic() + timeout
            trainer = created.result(timeout)
            left = None if deadline is None else max(deadline - time.monotonic(), 0.0)
            try:
                trainer._load_state(path, optimizer=optimizer, job=job, timeout=left)
            except _TRANSIENT:
                raise  # not final: waiting again tries the load again
            except Exception:
                # A resume that can't load keeps nothing: close the session it
                # opened, so it doesn't hold a GPU until the idle timeout.
                self._release(trainer.session_id)
                raise
            return trainer

        future = ClientFuture(
            resolve, label=f"create_training_client_from_state({path})"
        )

        # The caller can't get this resume any more: close the session it opened.
        future._abandon = created._abandon  # type: ignore[attr-defined]
        return future

    async def create_training_client_from_state_async(
        self, path: str, **kw: Any
    ) -> TrainingClient:
        return await _owned_async(self.create_training_client_from_state, path, **kw)

    async def create_training_client_from_state_with_optimizer_async(
        self, path: str, **kw: Any
    ) -> TrainingClient:
        return await _owned_async(
            self.create_training_client_from_state_with_optimizer, path, **kw
        )

    def create_rest_client(self) -> RestClient:
        """Tinker's `RestClient`: sessions, training runs, checkpoints and their
        download URLs, and moving sessions between projects."""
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
        with self._opened:
            self._closing = True
            while self._opening:
                self._opened.wait()
            still_open = [s for s in self._sessions if s not in self._closed]
            strays = list(self._strays)
        errors = []
        for session_id in still_open:
            try:
                self._close_session(session_id)
            except Exception as e:  # noqa: BLE001 - try every session, then report
                errors.append(f"{session_id}: {e}")
        for session_id in strays:
            try:
                self._close_stray(session_id)
            except Exception as e:  # noqa: BLE001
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

    def _teacher_session(self, base_model: str) -> Optional[TrainingClient]:
        """The training session a sampler of `base_model` shares: this client's
        newest open one on `base_model`. None when it has none, or the gateway
        can't sample a base model on a session."""
        with self._lock:
            trainers = list(self._trainers.values())
        open_ = [t for t in reversed(trainers) if t.session_id not in self._closed]
        same = [t for t in open_ if t.get_info().model_data.model_name == base_model]
        found = (same or [None])[0]
        return found if found and self._gw.supports("sample_base_version") else None

    def _sampler_for_save(
        self, model_path: str, base_model: Optional[str]
    ) -> SamplingClient:
        model_id, checkpoint_id = parse_path(model_path)
        if not re.fullmatch(r"adapters/(rollout-\d+|named/[^/]+)", checkpoint_id):
            raise ValueError(
                f"{model_path!r} is not a sampler save: a teacher must be one. Make "
                "one from a state with create_training_client_from_state(...), then "
                "save_weights_for_sampler()"
            )
        trainer = self._trainers.get(model_id)
        if (trainer is None or trainer.session_id in self._closed) and (
            self._gw.supports("sample_saved_adapter")
        ):
            return self._sampler_for_other_save(
                model_path, model_id, checkpoint_id, base_model
            )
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

    def _sampler_for_other_save(
        self,
        model_path: str,
        model_id: str,
        checkpoint_id: str,
        base_model: Optional[str],
    ) -> SamplingClient:
        """A sampler of one of the caller's saves outside this client's open
        training sessions (a closed run's, another client's): the gateway loads
        it by `model_path`, on the save's own base model."""
        try:
            info = fetch_model_info(self._gw, model_id, ride_out=True)
            trained_on = info.model_data.model_name
        except NotFoundError as e:
            raise NotFoundError(
                f"{model_path!r}: not one of your runs",
                status_code=e.status_code,
                body=e.body,
            ) from e
        if base_model is not None and base_model != trained_on:
            raise ValueError(
                f"{model_path!r} was trained on {trained_on!r}, not {base_model!r}"
            )
        # The list, not the save's own route: that one is the save poll, and counts
        # as activity of the run's session, keeping it open if it still is.
        saves = self._gw.request(
            "GET",
            f"/models/{urllib.parse.quote(model_id, safe='')}/checkpoints",
            ride_out=True,
        )
        if not any(
            c.get("checkpoint_id") == checkpoint_id
            for c in saves.get("checkpoints", [])
        ):
            raise NotFoundError(
                f"{model_path!r}: no such save, or it expired: saves are kept 7 days",
                status_code=404,
            )
        # A training session on the save's own model; else a session of its own,
        # whose open waits for a sampler of that model.
        trainer = self._teacher_session(trained_on)
        session_id = trainer.session_id if trainer else self._open_session(trained_on)
        return SamplingClient(
            self._gw,
            session_id,
            base_model=trained_on,
            model_path=model_path,
            tokenizer_id=info.model_data.tokenizer_id,
            saved_adapter=model_path,
        )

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
        body = {"base_model": base_model, "requirements": requirements, **self._project}
        # When the gateway takes the client's `session_id`, the open names its
        # session, so it is retried like any idempotent call: one sent again
        # after a lost reply gets the session the first one opened. Otherwise it
        # is not retried blindly, since a retry could open a second session: if
        # the connection drops after sending, the session may exist anyway, and
        # the gateway's idle timeout closes it.
        named = self._gw.supports("client_session_id")
        named_id: Optional[str] = None
        if named:
            named_id = body["session_id"] = f"pts-{secrets.token_hex(12)}"
        # The id a send may have opened a session under without its reply
        # arriving; only then is there anything to clean up after a failure.
        candidate: Optional[str] = None

        def maybe_taken() -> None:
            nonlocal candidate
            candidate = body.get("session_id")

        with self._opened:
            if self._closing:
                raise PostTrainingError("this client is closed")
            self._opening += 1
            # Registered before sending, so exit waits for this open and closes it.
            _OPEN_CLIENTS.add(self)
        session: Optional[Dict[str, Any]] = None
        try:
            # Out of credit fails at once, as on Tinker: only work in a running
            # session pauses until credit is added.
            reply: Any = None
            try:
                try:
                    reply = self._gw.request(
                        "POST",
                        "/sessions",
                        body,
                        idempotent=named,
                        pause_on_billing=False,
                        maybe_taken=maybe_taken,
                        # A busy gateway (503, 429) is waited out as for training;
                        # resends are safe under the client's session id.
                        ride_out=True,
                    )
                except UnprocessableEntityError as e:
                    # Only the gateway's own "unknown field" refusal means an older
                    # build; the text of other 422s can name anything (a project).
                    if any(_refused_field(e, f) for f in self._project):
                        raise NotSupportedError(
                            "this gateway can't open sessions in a project yet; leave "
                            "project_id/project_name (and their environment variables) "
                            "unset to use the Default project"
                        ) from e
                    if not (named and _refused_field(e, "session_id")):
                        raise
                    # A replica on an older build refuses the field: open without
                    # it, as before (not retried blindly), and stop sending it.
                    self._gw.turn_off("client_session_id", str(e)[:200])
                    del body["session_id"]
                    reply = self._gw.request(
                        "POST",
                        "/sessions",
                        body,
                        idempotent=False,
                        pause_on_billing=False,
                        ride_out=True,  # only 503/429 ("not taken") are retried
                    )
                # A 2xx that isn't the session asked for (unreadable, cut short,
                # another id) may have opened it all the same: only the id this
                # client sent is closed, never one the reply names.
                if not _is_session(reply) or reply["session_id"] != body.get(
                    "session_id", reply["session_id"]
                ):
                    raise PostTrainingError(
                        "the gateway's reply to opening a session isn't that session"
                    )
            except ConflictError:
                # The id is another open's, or names a session now closed: never
                # this client's to close.
                raise
            except Exception:
                # A send whose reply was lost may have opened it before this
                # failure (a resend is checked again, and can be refused).
                if candidate is not None:
                    self._release_stray(candidate)
                raise
            except BaseException:
                # Ctrl-C mid-send: the gateway may have opened it. Not closed now,
                # while the caller is stopping; close() and exit close it (a 404
                # if it never opened).
                if named_id is not None:
                    with self._lock:
                        self._strays.add(named_id)
                raise
            session = reply
            if candidate is not None and session["session_id"] != candidate:
                # Opened by the older-replica fallback: an earlier send with the
                # id may still have opened a session on a newer replica.
                self._release_stray(candidate)
        finally:
            with self._opened:
                self._opening -= 1
                if session is not None:
                    self._sessions.append(session["session_id"])
                elif not self._sessions and not self._opening and not self._strays:
                    _OPEN_CLIENTS.discard(self)  # nothing of this client to close
                self._opened.notify_all()
        return session["session_id"]

    def _close_session(self, session_id: str) -> None:
        # Short and retried once: this runs on Ctrl-C and at exit, where waiting
        # minutes would be worse than leaving it to the gateway's idle timeout.
        # Never cancelled: a cancelled await mustn't stop a cleanup.
        with _http.cancel_scope(None):
            self._gw.request(
                "POST", f"/sessions/{session_id}/close", retries=1, timeout=10.0
            )
        with self._lock:
            self._closed.add(session_id)

    def _close_stray(self, session_id: str) -> None:
        """Close a session a failed open may have made. A 404 means it never opened."""
        try:
            self._close_session(session_id)
        except NotFoundError:
            pass
        with self._lock:
            self._strays.discard(session_id)

    def _release_stray(self, session_id: str) -> None:
        """`_close_stray` on an error path: if it fails, the id is kept for
        close() and exit to try again; never raises over the original error."""
        with self._lock:
            self._strays.add(session_id)
        try:
            self._close_stray(session_id)
        except Exception:  # noqa: BLE001 - close() and exit try again
            pass

    def _release(self, session_id: str) -> None:
        """Close a session now, on an error path: never raises over the original error."""
        try:
            self._close_session(session_id)
        except Exception:  # noqa: BLE001 - close() and exit try again
            pass


def _model_name(base_model: Any) -> Optional[str]:
    """`base_model` as passed to the from-state calls. Before Tinker's
    `base_model` was taken, their second argument was `user_metadata`: a dict
    there is still that, accepted and not stored."""
    return None if isinstance(base_model, dict) else base_model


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
except (AttributeError, RuntimeError):  # pragma: no cover - a Python without it
    atexit.register(_close_open_clients)


async def _owned_async(start: Any, *args: Any, **kw: Any) -> Any:
    """An async create or resume. It owns what it starts until the caller has the
    trainer: cancelled while the session is still being opened, it closes that
    session once the opening finishes; cancelled or failed later, it closes it then.
    Cancelled before the gateway took any of it, nothing is sent (`run_in`'s scope)."""
    scope = _http.CancelScope()

    def call() -> Any:
        with _http.cancel_scope(scope):
            return start(*args, **kw)

    started = _WAITERS.submit(call)
    try:
        future = await asyncio.wrap_future(started)
    except BaseException:
        scope.event.set()  # stops it if nothing was taken yet

        def abandon_when_opened(f: "concurrent.futures.Future[Any]") -> None:
            if not f.cancelled() and f.exception() is None:
                f.result()._abandon()

        started.add_done_callback(abandon_when_opened)
        raise
    return await _awaited_or_abandoned(future)


async def _awaited_or_abandoned(future: Any) -> Any:
    """A create's or resume's trainer, awaited. An async caller keeps no future to wait on
    again, so if it doesn't get the trainer (an error, a cancellation), the
    session the resume opened is closed rather than left holding a GPU."""
    try:
        return await future
    except BaseException:
        future._abandon()
        raise


_TINKER_ORDER = (
    "PostTrainingClient's positional arguments are (api_key, base_url); "
    "Tinker's ServiceClient takes (user_metadata, project_id). "
    "Pass those by keyword: user_metadata=..., project_id=..."
)


@contextlib.contextmanager
def _no_scope() -> Iterator[None]:
    yield


def _check_positional(api_key: Any, base_url: Any) -> None:
    """Refuse arguments in Tinker's positional order before any request is made:
    a project id used as the gateway URL would only fail later, as a connection error."""
    if api_key is not None and not isinstance(api_key, str):
        raise TypeError(
            f"api_key must be a string, got {type(api_key).__name__}. {_TINKER_ORDER}"
        )
    if base_url is None:
        return
    if not isinstance(base_url, str):
        raise TypeError(
            f"base_url must be a string, got {type(base_url).__name__}. {_TINKER_ORDER}"
        )
    if not base_url.strip():
        return  # empty means not given: the environment's or the default gateway
    parsed = urllib.parse.urlsplit(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(
            f"base_url must be an http:// or https:// URL, got {base_url!r}. {_TINKER_ORDER}"
        )


def _project(project_id: Optional[str], project_name: Optional[str]) -> Dict[str, str]:
    """The session-open fields that choose a project: the arguments, else the
    environment, else none (the organization's Default). One of id or name."""
    from ._http import PROJECT_ID_ENV, PROJECT_NAME_ENV

    if project_id is None and project_name is None:
        project_id = os.environ.get(PROJECT_ID_ENV, "").strip() or None
        project_name = os.environ.get(PROJECT_NAME_ENV, "").strip() or None
        where = f"{PROJECT_ID_ENV} and {PROJECT_NAME_ENV} are"
    else:
        where = "project_id= and project_name= are"
    if project_id is not None and project_name is not None:
        raise ValueError(f"{where} both set: choose a project by id or by name")
    if project_id is not None:
        return {"project_id": project_id}
    if project_name is not None:
        return {"project_name": project_name}
    return {}


def _is_session(reply: Any) -> bool:
    session_id = reply.get("session_id") if isinstance(reply, dict) else None
    return isinstance(session_id, str) and bool(session_id.strip())


def _refused_field(e: Any, field: str) -> bool:
    """Whether a 422 is the gateway refusing `field` as unknown (an older build):
    FastAPI's structured `extra_forbidden` for exactly that field."""
    body = getattr(e, "body", None)
    detail = body.get("detail") if isinstance(body, dict) else None
    return isinstance(detail, list) and any(
        isinstance(d, dict)
        and d.get("type") == "extra_forbidden"
        and list(d.get("loc") or [])[-1:] == [field]
        for d in detail
    )
