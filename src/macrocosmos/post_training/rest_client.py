"""Tinker's `RestClient`, for what Macrocosmos supports: sessions, training runs
(models), their saved adapters (checkpoints), and getting the adapters' files out."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NoReturn,
    Optional,
    Tuple,
    TypeVar,
    Union,
)
from urllib.parse import quote

from ._http import Gateway
from .errors import (
    APIStatusError,
    NotSupportedError,
    no_tokenizer,
    unsupported,
    unsupported_async,
)
from .futures import _WAITERS, APIFuture, run_in
from .types import (
    BaseModelPrice,
    BaseModelPrices,
    Checkpoint,
    CheckpointsListResponse,
    Cursor,
    ExternalWeightsUrlsResponse,
    GetInfoResponse,
    GetServerCapabilitiesResponse,
    GetSessionResponse,
    ListSessionsResponse,
    ModelData,
    SupportedModel,
    TrainingRun,
    TrainingRunsResponse,
)

T = TypeVar("T")

MC_SCHEME = "mc://"
MODEL_ID_SUFFIX = "-m0"  # a session's one model: f"{session_id}-m0"


class RestClient:
    """Made by `PostTrainingClient.create_rest_client()`, or on its own as on
    Tinker: `RestClient()` takes its key and gateway from `api_key=` /
    `base_url=`, the environment, or the key `mc auth login` saved."""

    def __init__(
        self,
        gateway: Optional[Gateway] = None,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self._own_gw = gateway is None
        self._gw = gateway if gateway is not None else Gateway(api_key, base_url)

    def close(self) -> None:
        """Close a client made on its own; one from a service client is the
        service client's to close."""
        if self._own_gw:
            self._gw.close()

    def list_checkpoints(
        self, training_run_id: str
    ) -> APIFuture[CheckpointsListResponse]:
        """A model's saves, oldest first: its adapters (`checkpoint_type`
        `sampler`) and its states (`training`, `latest` included), each with the
        `mc://` path that loads it. `training_run_id` is the model id
        (`TrainingClient.model_id`); still readable after the session closes."""
        response = self._checkpoints(training_run_id)
        return APIFuture.completed(response, label="list_checkpoints")

    def get_external_weights_urls(
        self, tinker_path: str
    ) -> APIFuture[ExternalWeightsUrlsResponse]:
        """Signed download URLs, one per file, for a saved adapter's `mc://` path.
        A state's path raises ValueError: states don't download."""
        if _STATE_PATH.fullmatch(tinker_path):
            raise ValueError(
                f"{tinker_path} is a saved training state, and only adapters download:"
                " resume from it with load_state"
            )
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

    def list_prices(self) -> APIFuture[BaseModelPrices]:
        """What the base models cost, per token kind (prefill, cached prefill,
        sampling, training), as `GET /v1/base_models/prices` states it. Not part of
        Tinker's API: `get_server_capabilities` stays Tinker-shaped."""
        return APIFuture.completed(fetch_prices(self._gw), label="list_prices")

    def list_sessions(
        self, limit: int = 20, offset: int = 0, access_scope: str = "owned"
    ) -> APIFuture[ListSessionsResponse]:
        """Your sessions in your active org, open and closed, newest first."""
        sessions = self._get("/sessions?state=all")[offset : offset + limit]
        return APIFuture.completed(
            ListSessionsResponse(sessions=[s["session_id"] for s in sessions]),
            label="list_sessions",
        )

    def list_training_runs(
        self,
        limit: int = 20,
        offset: int = 0,
        access_scope: str = "owned",
        project_id: Optional[str] = None,
    ) -> APIFuture[TrainingRunsResponse]:
        """Your training runs, open and closed, newest first, a page at a time.
        With `project_id`, only those in that project. Sessions in your
        organization's Default project have no project id, so they match no
        `project_id`; leave it out to list every run.

        `access_scope` is accepted, as on Tinker, and changes nothing: the list is
        every run the gateway shows this key.

        Each run comes from its session: its id, base model, LoRA rank, owner
        organization and state. Its saves (`last_checkpoint`,
        `last_sampler_checkpoint`) and `last_request_time` are left out, as one
        request per run would be; `get_training_run` has them."""
        runs = [
            s
            for s in self._get("/sessions?state=all")
            if (s.get("requirements") or {}).get("max_lora_rank") is not None
            and (project_id is None or s.get("project_id") == project_id)
        ]
        page = [
            TrainingRun(
                training_run_id=model_id_of(s["session_id"]),
                base_model=s.get("base_model", ""),
                model_owner=s.get("org_id") or "",
                lora_rank=(s.get("requirements") or {}).get("max_lora_rank"),
                session_id=s["session_id"],
                state=s.get("state"),
            )
            for s in runs[offset : offset + limit]
        ]
        return APIFuture.completed(
            TrainingRunsResponse(
                training_runs=page,
                cursor=Cursor(offset=offset, limit=limit, total_count=len(runs)),
            ),
            label="list_training_runs",
        )

    def assign_session_project(
        self, session_id: str, project_id: str
    ) -> APIFuture[None]:
        """Move a session, with its training run and samplers, into the project
        `project_id` of your organization. Open or closed sessions both move."""
        try:
            self._gw.request(
                "PATCH",
                f"/sessions/{quote(session_id, safe='')}",
                {"project_id": project_id},
            )
        except APIStatusError as e:
            if e.status_code == 405:  # a gateway from before the route
                raise NotSupportedError(
                    "this gateway can't move sessions between projects yet"
                ) from None
            raise
        return APIFuture.completed(None, label="assign_session_project")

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

    async def list_prices_async(self) -> BaseModelPrices:
        return await self._off_loop(self.list_prices)

    async def list_sessions_async(
        self, limit: int = 20, offset: int = 0, **kw: Any
    ) -> ListSessionsResponse:
        return await self._off_loop(self.list_sessions, limit, offset, **kw)

    async def list_training_runs_async(
        self,
        limit: int = 20,
        offset: int = 0,
        access_scope: str = "owned",
        project_id: Optional[str] = None,
    ) -> TrainingRunsResponse:
        return await self._off_loop(
            self.list_training_runs, limit, offset, access_scope, project_id
        )

    async def assign_session_project_async(
        self, session_id: str, project_id: str
    ) -> None:
        return await self._off_loop(self.assign_session_project, session_id, project_id)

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

    async def get_training_run_by_tinker_path_async(
        self, *args: Any, **kw: Any
    ) -> TrainingRun:
        return await self._off_loop(self.get_training_run_by_tinker_path, *args, **kw)

    async def list_user_checkpoints_async(self, *args: Any, **kw: Any) -> NoReturn:
        self.list_user_checkpoints(*args, **kw)

    async def delete_checkpoint_from_tinker_path_async(
        self, *args: Any, **kw: Any
    ) -> NoReturn:
        self.delete_checkpoint_from_tinker_path(*args, **kw)

    async def publish_checkpoint_from_tinker_path_async(
        self, *args: Any, **kw: Any
    ) -> NoReturn:
        self.publish_checkpoint_from_tinker_path(*args, **kw)

    def get_server_capabilities(self) -> APIFuture[GetServerCapabilitiesResponse]:
        """The base models sessions can be opened on (`GET /v1/base_models`).
        A retired one is listed as neither trainable nor sampleable.

        Fetched when called, like the other REST calls here, so the future is
        already done. From async code, `await
        service_client.get_server_capabilities_async()` keeps the event loop free
        and honours `asyncio` deadlines."""
        # Fetched now, like the other REST calls here: the future is already
        # done, with the result or the request's own error.
        return APIFuture.completed(
            fetch_capabilities(self._gw), label="get_server_capabilities"
        )

    def get_telemetry(self) -> None:
        """None: this client sends no telemetry."""
        return None

    # Checkpoints: saved adapters are kept for 7 days and listed per model.
    delete_checkpoint = unsupported("deleting checkpoints")
    delete_checkpoint_async = unsupported_async("deleting checkpoints")
    set_checkpoint_ttl_from_tinker_path = unsupported("setting a checkpoint's TTL")
    set_checkpoint_ttl_from_tinker_path_async = unsupported_async(
        "setting a checkpoint's TTL"
    )
    unpublish_checkpoint_from_tinker_path = unsupported("publishing checkpoints")
    unpublish_checkpoint_from_tinker_path_async = unsupported_async(
        "publishing checkpoints"
    )
    copy_weights = unsupported("copying weights between accounts")
    copy_weights_async = unsupported_async("copying weights between accounts")
    get_weights_info_by_tinker_path = unsupported(
        "weights info; use get_training_run_by_tinker_path"
    )
    search_checkpoints = unsupported(
        "searching checkpoints; use list_checkpoints(model_id)"
    )
    external_weights_upload_start = unsupported("uploading external weights")
    external_weights_upload_finish = unsupported("uploading external weights")
    get_current_checkpoint_storage_usage = unsupported("checkpoint storage usage")
    get_current_checkpoint_storage_usage_async = unsupported_async(
        "checkpoint storage usage"
    )

    # Runs and sessions.
    search_sessions = unsupported("searching sessions; use list_sessions")
    export_session_trace = unsupported("exporting session traces")
    export_session_trace_async = unsupported_async("exporting session traces")
    get_sampler = unsupported("looking up samplers")
    get_sampler_async = unsupported_async("looking up samplers")

    # Account and platform.
    whoami = unsupported("whoami")
    get_billing_usage = unsupported("billing usage from the SDK")
    get_billing_usage_async = unsupported_async("billing usage from the SDK")
    get_audit_log = unsupported("the audit log")
    get_audit_log_async = unsupported_async("the audit log")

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


# A saved state's path, exactly as the gateway parses it (`parse_state_path` in
# the gateway): a model id and a state name are each one segment.
_SEGMENT = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
_STATE_PATH = re.compile(rf"mc://(?P<model_id>{_SEGMENT})/(?:latest|states/{_SEGMENT})")


def parse_state_path(path: str) -> str:
    """The model id of a saved state's path: `mc://{model_id}/states/{name}`
    (from `save_state`) or `mc://{model_id}/latest`. Anything else, an
    adapter's path included, raises ValueError."""
    m = _STATE_PATH.fullmatch(path)
    if m is None:
        raise ValueError(
            f"not a saved state's path: {path!r} (expected mc://<model_id>/states/"
            "<name> from save_state, or mc://<model_id>/latest)"
        )
    return m["model_id"]


_UPLOAD_PATH = re.compile(r"mc://uploads/(upl-[0-9a-f]{24})")


def parse_upload_path(path: str, *, optimizer: bool) -> Optional[str]:
    """The id in an uploaded adapter's path (from `upload`), else None. An adapter
    has no optimizer state: loading one with `optimizer` raises ValueError."""
    m = _UPLOAD_PATH.fullmatch(path)
    if m is not None and optimizer:
        raise ValueError(
            f"{path!r} is an uploaded adapter, which has no optimizer state: load it "
            "without the optimizer (load_state, create_training_client_from_state)"
        )
    return None if m is None else m[1]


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


def fetch_prices(gateway: Gateway) -> BaseModelPrices:
    """`GET /v1/base_models/prices`, as `BaseModelPrices`."""
    reply = gateway.request("GET", "/base_models/prices")
    return BaseModelPrices(
        unit=reply.get("unit") or "",
        models=[
            BaseModelPrice(model_id=m["model_id"], prices=dict(m.get("prices") or {}))
            for m in reply.get("models") or []
        ],
        as_of=_when(reply.get("as_of")),
    )


def fetch_capabilities(gateway: Gateway) -> GetServerCapabilitiesResponse:
    """Tinker's capabilities from the gateway's base models: every model is
    trainable and sampleable unless retired; its context length is the samplers'."""
    return GetServerCapabilitiesResponse(
        supported_models=[
            SupportedModel(
                model_name=m["model_id"],
                max_context_length=m.get("max_context_length"),
                trainable=bool(m.get("available", True)),
                sampleable=bool(m.get("available", True)),
            )
            for m in gateway.request("GET", "/base_models")
        ]
    )


def fetch_tokenizer_source(
    gateway: Gateway, base_model: str
) -> Tuple[str, Optional[str]]:
    """The Hub repo and revision `base_model`'s tokenizer loads from, as
    `GET /v1/base_models` names them. Not on `SupportedModel`, which keeps to
    Tinker's fields. A gateway from before per-model tokenizers sends no
    `tokenizer_id` at all: then it's the model's own repo, as it was. A field
    that's there but empty, or a model the gateway doesn't list, is an error."""
    for m in gateway.base_models():
        if m["model_id"] != base_model:
            continue
        if "tokenizer_id" not in m:
            return base_model, None
        if m["tokenizer_id"]:
            return m["tokenizer_id"], m.get("tokenizer_revision")
        break
    raise no_tokenizer(base_model)


def fetch_model_info(
    gateway: Gateway,
    model_id: str,
    ride_out: Union[bool, float] = False,
    deadline: Optional[float] = None,
) -> GetInfoResponse:
    """`GET /v1/models/{model_id}`, as Tinker's `GetInfoResponse`. `ride_out`
    (a create or resume reading it at startup) waits out a busy gateway as a
    training call does; a plain lookup keeps the usual few retries."""
    reply = gateway.request(
        "GET",
        f"/models/{quote(model_id, safe='')}",
        ride_out=ride_out,
        deadline=deadline,
    )
    data = reply.get("model_data") or {}
    return GetInfoResponse(
        model_id=reply["model_id"],
        model_data=ModelData(
            model_name=data.get("model_name") or reply.get("model_name"),
            tokenizer_id=data.get("tokenizer_id"),
            tokenizer_revision=data.get("tokenizer_revision"),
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
