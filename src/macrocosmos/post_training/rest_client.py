"""Tinker's `RestClient`, for what Macrocosmos supports: sessions, training runs
(models), their saved adapters (checkpoints), and getting the adapters' files out."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, NoReturn, Optional, Tuple, TypeVar
from urllib.parse import quote

from ._http import Gateway
from .errors import NotSupportedError
from .futures import _WAITERS, APIFuture, run_in
from .types import (
    Checkpoint,
    CheckpointsListResponse,
    ExternalWeightsUrlsResponse,
    GetInfoResponse,
    GetSessionResponse,
    ListSessionsResponse,
    ModelData,
    TrainingRun,
)

T = TypeVar("T")

MC_SCHEME = "mc://"
MODEL_ID_SUFFIX = "-m0"  # a session's one model: f"{session_id}-m0"


class RestClient:
    """Made by `PostTrainingClient.create_rest_client()`."""

    def __init__(self, gateway: Gateway) -> None:
        self._gw = gateway

    def list_checkpoints(
        self, training_run_id: str
    ) -> APIFuture[CheckpointsListResponse]:
        """A model's saved adapters, oldest first. `training_run_id` is the model id
        (`TrainingClient.model_id`); still readable after the session closes."""
        response = self._checkpoints(training_run_id)
        return APIFuture.completed(response, label="list_checkpoints")

    def get_external_weights_urls(
        self, tinker_path: str
    ) -> APIFuture[ExternalWeightsUrlsResponse]:
        """Signed download URLs, one per file, for a saved adapter's `mc://` path."""
        model_id, checkpoint_id = parse_path(tinker_path)
        reply = self._get(
            f"/models/{quote(model_id, safe='')}/checkpoints/{quote(checkpoint_id, safe='/')}/download_urls"
        )
        response = ExternalWeightsUrlsResponse(
            urls=dict(reply["urls"]),
            expires=_when(reply.get("expires")),
            sha256=dict(reply.get("sha256") or {}),
        )
        return APIFuture.completed(response, label="get_external_weights_urls")

    def list_sessions(
        self, limit: int = 20, offset: int = 0, access_scope: str = "owned"
    ) -> APIFuture[ListSessionsResponse]:
        """Your sessions in your active org, open and closed, newest first."""
        sessions = self._get("/sessions?state=all")[offset : offset + limit]
        return APIFuture.completed(
            ListSessionsResponse(sessions=[s["session_id"] for s in sessions]),
            label="list_sessions",
        )

    def get_session(
        self, session_id: str, access_scope: str = "owned"
    ) -> APIFuture[GetSessionResponse]:
        """A session and its state. `training_run_ids` names the model a training
        session is for (it may not be built yet); a sampling-only session has none."""
        raw = self._session(session_id)
        trains = (raw.get("requirements") or {}).get("max_lora_rank") is not None
        response = GetSessionResponse(
            training_run_ids=[model_id_of(session_id)] if trains else [],
            state=raw.get("state"),
            base_model=raw.get("base_model"),
            opened_at=_when(raw.get("opened_at")),
            closed_at=_when(raw.get("closed_at")),
        )
        return APIFuture.completed(response, label="get_session")

    def get_training_run(
        self, training_run_id: str, access_scope: str = "owned"
    ) -> APIFuture[TrainingRun]:
        """A model (`TrainingClient.model_id`) and its newest saves; still readable
        after its session closes."""
        info = fetch_model_info(self._gw, training_run_id)
        saves = self._checkpoints(training_run_id).checkpoints
        session_id = session_id_of(training_run_id)
        session = self._session(session_id) if session_id else {}
        run = TrainingRun(
            training_run_id=info.model_id,
            base_model=info.model_data.model_name or session.get("base_model", ""),
            model_owner=session.get("org_id") or "",
            is_lora=info.is_lora,
            lora_rank=info.lora_rank,
            last_request_time=_newest([c.time for c in saves])
            or _when(session.get("opened_at")),
            last_checkpoint=_last(saves, "training"),
            last_sampler_checkpoint=_last(saves, "sampler"),
            session_id=session_id,
            state=session.get("state"),
        )
        return APIFuture.completed(run, label="get_training_run")

    def get_training_run_by_tinker_path(
        self, tinker_path: str, access_scope: str = "owned"
    ) -> APIFuture[TrainingRun]:
        """The training run a saved adapter's `mc://` path belongs to."""
        model_id, _ = parse_path(tinker_path)
        return self.get_training_run(model_id)

    def _checkpoints(self, model_id: str) -> CheckpointsListResponse:
        reply = self._get(f"/models/{quote(model_id, safe='')}/checkpoints")
        return CheckpointsListResponse(
            checkpoints=[_checkpoint(c) for c in reply.get("checkpoints", [])],
            cursor=reply.get("cursor"),
        )

    def _session(self, session_id: str) -> Dict[str, Any]:
        return self._get(f"/sessions/{quote(session_id, safe='')}")

    # Async forms: the request runs in a worker thread, off the event loop.

    async def list_checkpoints_async(
        self, training_run_id: str
    ) -> CheckpointsListResponse:
        return await self._off_loop(self.list_checkpoints, training_run_id)

    async def get_external_weights_urls_async(
        self, tinker_path: str
    ) -> ExternalWeightsUrlsResponse:
        return await self._off_loop(self.get_external_weights_urls, tinker_path)

    async def list_sessions_async(
        self, limit: int = 20, offset: int = 0, **kw: Any
    ) -> ListSessionsResponse:
        return await self._off_loop(self.list_sessions, limit, offset, **kw)

    async def get_session_async(self, session_id: str, **kw: Any) -> GetSessionResponse:
        return await self._off_loop(self.get_session, session_id, **kw)

    async def get_training_run_async(
        self, training_run_id: str, **kw: Any
    ) -> TrainingRun:
        return await self._off_loop(self.get_training_run, training_run_id, **kw)

    @staticmethod
    async def _off_loop(
        call: Callable[..., "APIFuture[T]"], *args: Any, **kw: Any
    ) -> T:
        future = await run_in(_WAITERS, call, *args, **kw)
        return future.result()

    # The rest of Tinker's RestClient (publishing, deleting).

    def list_user_checkpoints(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(
            "listing all your checkpoints is not supported yet; use list_checkpoints(model_id)"
        )

    def delete_checkpoint_from_tinker_path(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(
            "deleting checkpoints is not supported yet; saved adapters expire on their own"
        )

    def publish_checkpoint_from_tinker_path(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError("publishing checkpoints is not supported yet")

    def _get(self, path: str) -> Any:
        return self._gw.request("GET", path)


def parse_path(path: str) -> Tuple[str, str]:
    """`mc://{model_id}/{checkpoint_id}` → (model_id, checkpoint_id)."""
    if not path.startswith(MC_SCHEME) or "/" not in path[len(MC_SCHEME) :]:
        raise ValueError(
            f"not a saved adapter's path: {path!r} (expected mc://<model_id>/adapters/...)"
        )
    model_id, _, checkpoint_id = path[len(MC_SCHEME) :].partition("/")
    return model_id, checkpoint_id


def _checkpoint(raw: Dict[str, Any]) -> Checkpoint:
    return Checkpoint(
        checkpoint_id=raw["checkpoint_id"],
        checkpoint_type=raw.get("checkpoint_type", "sampler"),
        time=_when(raw.get("time")),
        tinker_path=raw["tinker_path"],
        size_bytes=raw.get("size_bytes"),
        public=bool(raw.get("public", False)),
        user_metadata=raw.get("user_metadata"),
        expires_at=_when(raw.get("expires_at")),
        base_model=raw.get("base_model"),
    )


def model_id_of(session_id: str) -> str:
    """A session's model: a model id is `{session_id}-m0`."""
    return session_id + MODEL_ID_SUFFIX


def session_id_of(model_id: str) -> Optional[str]:
    """The session a model belongs to: a model id is `{session_id}-m0`."""
    if model_id.endswith(MODEL_ID_SUFFIX) and len(model_id) > len(MODEL_ID_SUFFIX):
        return model_id[: -len(MODEL_ID_SUFFIX)]
    return None


def fetch_model_info(gateway: Gateway, model_id: str) -> GetInfoResponse:
    """`GET /v1/models/{model_id}`, as Tinker's `GetInfoResponse`."""
    reply = gateway.request("GET", f"/models/{quote(model_id, safe='')}")
    data = reply.get("model_data") or {}
    return GetInfoResponse(
        model_id=reply["model_id"],
        model_data=ModelData(
            model_name=data.get("model_name") or reply.get("model_name"),
            tokenizer_id=data.get("tokenizer_id"),
        ),
        is_lora=reply.get("is_lora", True),
        lora_rank=reply.get("lora_rank"),
        model_name=reply.get("model_name"),
    )


def _last(saves: List[Checkpoint], kind: str) -> Optional[Checkpoint]:
    """The newest save of a kind: by time, else the gateway's (oldest-first) order."""
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    of_kind = [c for c in saves if c.checkpoint_type == kind]
    # `max` keeps the first of equal keys: reversed, that's the later one.
    return max(reversed(of_kind), key=lambda c: c.time or oldest, default=None)


def _newest(times: List[Optional[datetime]]) -> Optional[datetime]:
    known = [t for t in times if t is not None]
    return max(known) if known else None


_FRACTION = re.compile(r"\.(\d+)")


def _when(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, timezone.utc)
    text = str(value).replace("Z", "+00:00")
    # Python before 3.11 parses only 3 or 6 fractional digits: make it 6.
    text = _FRACTION.sub(lambda m: "." + m.group(1)[:6].ljust(6, "0"), text, count=1)
    when = datetime.fromisoformat(text)
    # One kind of datetime, so any two compare: a time without a zone is UTC.
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)
