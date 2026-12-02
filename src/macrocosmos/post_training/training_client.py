from __future__ import annotations

import dataclasses
import json
import re
import threading
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Mapping, NoReturn, Optional, Sequence, Tuple

from ._http import _ENVELOPE_BYTES, Gateway, encode
from .errors import NotSupportedError, PayloadTooLargeError, RequestFailedError
from .futures import APIFuture, ClientFuture, fetch_job, run_in, wait_for_job
from .sampling_client import SamplingClient
from .tokenizer import Tokenizer, load_tokenizer
from .types import (
    AdamParams,
    ForwardBackwardOutput,
    GetInfoResponse,
    LossFnType,
    OptimStepResponse,
    SaveWeightsForSamplerResponse,
    SaveWeightsExternalResponse,
    SaveWeightsResponse,
    TensorData,
    datum_to_wire,
)

#: How long `.result()` waits for a training op when no timeout is given.
DEFAULT_TRAIN_TIMEOUT_S = 1800.0
_MAX_REPLAYS = 3
_ROLLOUT_PATH = re.compile(r"mc://(?P<model_id>[^/]+)/adapters/rollout-(?P<n>\d+)")


class TrainingClient:
    """Trains a LoRA adapter on Macrocosmos trainer GPUs. Tinker's `TrainingClient`.

    Made by `PostTrainingClient.create_lora_training_client()`. Every method returns
    an `APIFuture`. Calls are sent in the order they're made, so you can queue
    `forward_backward` and `optim_step` before waiting on either.
    """

    def __init__(
        self, gateway: Gateway, session_id: str, info: GetInfoResponse, *, step: int = 0
    ) -> None:
        self._gw = gateway
        self.session_id = session_id
        self._info = info
        self._lock = threading.Lock()
        self._seq = 0  # 0 was the create job; ops count from 1 and never reuse a number
        self._step = step  # the optimizer step the next optim_step applies at
        self._unstepped: List[
            _Call
        ] = []  # forward_backward requests since the last step
        self._last_step: Optional[APIFuture[OptimStepResponse]] = None
        # forward_backward requests on the gateway, oldest first: handle -> bytes.
        self._inflight: "OrderedDict[str, int]" = OrderedDict()
        # Results fetched while waiting for room, until their future reads them.
        self._finished: Dict[str, Dict[str, Any]] = {}
        self._inflight_lock = threading.Lock()
        self._submitter = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="macrocosmos-post-training-submit"
        )
        self._warned_state = False

    @property
    def model_id(self) -> str:
        return self._info.model_id

    # --- training -------------------------------------------------------------------

    def forward_backward(
        self,
        data: Sequence[Any],
        loss_fn: LossFnType,
        loss_fn_config: Optional[Mapping[str, Any]] = None,
    ) -> APIFuture[ForwardBackwardOutput]:
        """Compute the loss on `data` and accumulate gradients.

        `data` holds `Datum`s, ours or Tinker's. A batch too big for one request
        is split across several; the output is the same as for a single call.
        While more than the client's `max_inflight_bytes` of training data is
        queued on the gateway, this waits for earlier requests to finish
        before sending more.

        If this raises partway through a split batch, part of it may already be
        with the trainer. Don't send it again: the next `optim_step` reconciles
        with the trainer and resends the step's data if needed.
        """
        if not data:
            raise ValueError("forward_backward needs at least one Datum")
        batches = _split([datum_to_wire(d) for d in data], self._gw.max_request_bytes)
        config = dict(loss_fn_config) if loss_fn_config else None
        with self._lock:
            calls = []
            for batch, size in batches:
                # Recorded before sending: if the send fails after reaching the
                # trainer, the step's count still matches; if it never reached it,
                # optim_step's replay sends it.
                request = _Call(
                    {"data": batch, "loss_fn": loss_fn, "loss_fn_config": config}, calls
                )
                calls.append(request)
                self._unstepped.append(request)
                request.handle = self._submit_data(request.body, size)

        def resolve(timeout: Optional[float]) -> ForwardBackwardOutput:
            deadline = _deadline(timeout)
            try:
                results = [self._wait(c.handle, _remaining(deadline)) for c in calls]
            except RequestFailedError:
                # The trainer turned (part of) it down: the call fails as a whole, as
                # on Tinker, so no part of it belongs to the step. Parts it accepted
                # make the trainer's count differ; the step's replay drops them.
                calls[0].fail()
                raise
            results = [self._with_logprobs(r) for r in results]
            return _merge(results, batches=[b for b, _ in batches], loss_fn=loss_fn)

        return APIFuture(resolve, label=f"forward_backward({len(data)} datums)")

    def optim_step(
        self,
        optim_params: Optional[AdamParams] = None,
        *,
        adam_params: Optional[AdamParams] = None,
    ) -> APIFuture[OptimStepResponse]:
        """Apply the accumulated gradients with Adam.

        Steps apply in order: each one waits for the step before it. If the
        trainer lost a step's gradients, they're sent again; when later steps'
        `forward_backward` calls were already queued, those reach the trainer
        first, so for reliable recovery wait for each `optim_step` before
        queuing the next step's data.
        """
        params = _asdict(adam_params or optim_params or AdamParams())
        with self._lock:
            at_step, step_data = self._step, list(self._unstepped)
            handle = self._submit_step(params, at_step, _live(step_data))
            # Only now has the trainer got the step, so only now move on.
            self._step, self._unstepped = at_step + 1, []
            previous = self._last_step

        # Kept across calls, so waiting again after a timeout picks up where it stopped.
        replays = 0
        resent: Optional[List[str]] = None

        def resolve(timeout: Optional[float]) -> OptimStepResponse:
            nonlocal handle, replays, resent, previous
            deadline = _deadline(timeout)
            if previous is not None:
                try:  # steps apply in order; an earlier step's error belongs to its own caller
                    previous.result(_remaining(deadline))
                except Exception:  # noqa: BLE001
                    pass
                if (
                    previous.done()
                ):  # settled: don't keep the chain of earlier steps alive
                    previous = None
            while True:
                if resent is not None:
                    for h in resent:
                        self._wait(h, _remaining(deadline))
                    with self._lock:
                        handle = self._submit_step(params, at_step, _live(step_data))
                    resent = None
                result = self._wait(handle, _remaining(deadline))
                if not result.get("replay"):
                    return OptimStepResponse(
                        metrics=_optim_metrics(result.get("metrics")),
                        step=result.get("step"),
                    )
                # The trainer restarted and lost this step's gradients: send them again.
                replays += 1
                if replays > _MAX_REPLAYS:
                    raise RequestFailedError(
                        f"optim_step at step {at_step}: the trainer asked for the step's data {replays} times",
                        handle=handle,
                    )
                for request in step_data:  # turned down, even if nobody read the error
                    if not request.failed and self._job_failed(request.handle):
                        request.fail()
                with self._lock:
                    resent = [
                        self._submit_data(body, len(encode(body)))
                        for body in _live(step_data)
                    ]

        future: APIFuture[OptimStepResponse] = APIFuture(
            resolve, label=f"optim_step(step {at_step})"
        )
        self._last_step = future
        return future

    # --- weights --------------------------------------------------------------------

    def save_weights_for_sampler(
        self, name: Optional[str] = None, **_: Any
    ) -> APIFuture[SaveWeightsForSamplerResponse]:
        """Save the adapter so it can be sampled from. Resolves to its `mc://` path."""
        with self._lock:
            handle = self._submit("save_weights_for_sampler", {"name": name})

        def resolve(timeout: Optional[float]) -> SaveWeightsForSamplerResponse:
            result = self._wait(handle, timeout)
            return SaveWeightsForSamplerResponse(
                path=result["path"], version=result.get("version")
            )

        return APIFuture(resolve, label=f"save_weights_for_sampler({name or ''})")

    def save_weights_and_get_sampling_client(
        self, name: Optional[str] = None, **_: Any
    ) -> APIFuture[SamplingClient]:
        """Save the adapter and return a sampler for exactly that save.

        Samplers find a session's adapters by save (`adapters/rollout-{n}`), so
        this save is always unnamed: `name` is accepted, as on Tinker, but not
        used. To keep a named copy too, call `save_weights_for_sampler(name)`.
        """
        saved = self.save_weights_for_sampler()
        return ClientFuture(
            lambda timeout: self.create_sampling_client(saved.result(timeout).path),
            label="save_weights_and_get_sampling_client",
        )

    def create_sampling_client(
        self, model_path: Optional[str] = None, **_: Any
    ) -> SamplingClient:
        """A sampler for one of this session's unnamed saves (`model_path`, as
        `save_weights_for_sampler()` returns it), or for its newest save."""
        return SamplingClient(
            self._gw,
            self.session_id,
            base_model=self._info.model_data.model_name,
            model_path=model_path,
            version=None if model_path is None else self._save_number(model_path),
            tokenizer_id=self._info.model_data.tokenizer_id,
        )

    def _save_number(self, model_path: str) -> int:
        """`n` from `mc://{model_id}/adapters/rollout-{n}`, the save a sampler loads."""
        match = _ROLLOUT_PATH.fullmatch(model_path)
        if match is None or match["model_id"] != self.model_id:
            raise NotSupportedError(
                f"can't sample {model_path!r}: samplers load this session's unnamed "
                "saves (mc://<model_id>/adapters/rollout-<n>), from "
                "save_weights_for_sampler() without a name"
            )
        return int(match["n"])

    def save_weights_external(
        self, name: str, ttl_seconds: Optional[float] = None, **_: Any
    ) -> APIFuture[SaveWeightsExternalResponse]:
        """Save the adapter to download it. Every saved adapter is already a
        standard PEFT adapter, so this is `save_weights_for_sampler` under
        Tinker's name; download it with `post_training.download(path, dir)`."""
        return self.save_weights_for_sampler(name).then(
            lambda saved: SaveWeightsExternalResponse(path=saved.path),
            label=f"save_weights_external({name})",
        )

    async def save_weights_external_async(
        self, name: str, **kw: Any
    ) -> APIFuture[SaveWeightsExternalResponse]:
        return await run_in(self._submitter, self.save_weights_external, name, **kw)

    def save_state(self, name: str, **_: Any) -> APIFuture[SaveWeightsResponse]:
        """Save the adapter's weights. The optimizer's state isn't saved yet, so a
        run can't be resumed from this; it's here so checkpointing code runs."""
        if not self._warned_state:
            self._warned_state = True
            warnings.warn(
                "save_state saves the adapter weights only; resuming from a checkpoint is not supported yet",
                stacklevel=2,
            )
        return self.save_weights_for_sampler(f"state-{name}").then(
            lambda saved: SaveWeightsResponse(path=saved.path),
            label=f"save_state({name})",
        )

    # --- async variants, shaped like Tinker's: await once to submit, again for the result
    # Submits go through one worker thread, so they reach the gateway in call order.

    async def forward_backward_async(
        self,
        data: Sequence[Any],
        loss_fn: LossFnType,
        loss_fn_config: Optional[Mapping[str, Any]] = None,
    ) -> APIFuture[ForwardBackwardOutput]:
        return await run_in(
            self._submitter, self.forward_backward, data, loss_fn, loss_fn_config
        )

    async def optim_step_async(
        self,
        optim_params: Optional[AdamParams] = None,
        *,
        adam_params: Optional[AdamParams] = None,
    ) -> APIFuture[OptimStepResponse]:
        return await run_in(
            self._submitter, self.optim_step, optim_params, adam_params=adam_params
        )

    async def save_weights_for_sampler_async(
        self, name: Optional[str] = None, **kw: Any
    ) -> APIFuture[SaveWeightsForSamplerResponse]:
        return await run_in(self._submitter, self.save_weights_for_sampler, name, **kw)

    async def save_state_async(
        self, name: str, **kw: Any
    ) -> APIFuture[SaveWeightsResponse]:
        return await run_in(self._submitter, self.save_state, name, **kw)

    async def save_weights_and_get_sampling_client_async(
        self, name: Optional[str] = None, **kw: Any
    ) -> SamplingClient:
        future = await run_in(
            self._submitter, self.save_weights_and_get_sampling_client, name, **kw
        )
        return await future

    # --- info -----------------------------------------------------------------------

    def get_info(self) -> GetInfoResponse:
        return self._info

    def get_tokenizer(self) -> Tokenizer:
        """The base model's tokenizer, loaded locally from the Hugging Face Hub."""
        return load_tokenizer(
            self._info.model_data.tokenizer_id or self._info.model_data.model_name
        )

    # --- not on Macrocosmos yet -----------------------------------------------------

    def forward(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(
            "forward (loss without gradients) is not supported yet; use forward_backward"
        )

    def forward_backward_custom(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(
            "custom loss functions are not supported yet; pick a built-in loss_fn"
        )

    def load_state(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError("loading a checkpoint is not supported yet")

    load_state_with_optimizer = load_state

    def __repr__(self) -> str:
        return f"TrainingClient(model_id={self.model_id!r}, step={self._step})"

    # --- plumbing -------------------------------------------------------------------

    def _submit(self, op: str, body: Dict[str, Any]) -> str:
        """Queue one op. Call with the lock held, so `seq_id`s go out in order."""
        self._seq += 1
        reply = self._gw.request(
            "POST",
            f"/models/{self.model_id}/{op}",
            {"seq_id": self._seq, **body},
        )
        return reply["handle"]

    def _submit_data(self, body: Dict[str, Any], size: int) -> str:
        """Queue one forward_backward request of `size` bytes, first waiting for
        room under the in-flight limit. Call with the lock held."""
        self._make_room(size)
        handle = self._submit("forward_backward", body)
        with self._inflight_lock:
            self._inflight[handle] = size
        return handle

    def _make_room(self, size: int) -> None:
        """Wait for the oldest requests to finish until `size` more bytes fit.
        A request bigger than the whole limit goes out once nothing else is queued."""
        limit = self._gw.max_inflight_bytes
        while limit:
            with self._inflight_lock:
                if not self._inflight or sum(self._inflight.values()) + size <= limit:
                    return
                oldest = next(iter(self._inflight))
            try:
                result = wait_for_job(self._gw, oldest, DEFAULT_TRAIN_TIMEOUT_S)
            except RequestFailedError:  # finished all the same; its future reports it
                result = None
            with self._inflight_lock:
                # Not if its own future already read it meanwhile.
                if self._inflight.pop(oldest, None) is not None and result is not None:
                    self._finished[oldest] = result

    def _submit_step(
        self, params: Dict[str, float], at_step: int, step_data: List[Any]
    ) -> str:
        return self._submit(
            "optim_step",
            {"adam_params": params, "at_step": at_step, "pending": len(step_data)},
        )

    def _wait(self, handle: str, timeout: Optional[float]) -> Dict[str, Any]:
        with self._inflight_lock:
            if handle in self._finished:
                return self._finished.pop(handle)
        try:
            result = wait_for_job(
                self._gw,
                handle,
                DEFAULT_TRAIN_TIMEOUT_S if timeout is None else timeout,
            )
        except RequestFailedError:
            self._done(handle)
            raise
        self._done(handle)
        return result

    def _job_failed(self, handle: Optional[str]) -> bool:
        """Whether a training job has finished as failed, from one look (no waiting:
        a call lost with a trainer may never finish). Best effort: a job not yet
        final, or a failed look, counts as not failed, and is resent."""
        if handle is None:
            return False
        try:
            return fetch_job(self._gw, handle).get("state") == "failed"
        except Exception:  # noqa: BLE001
            return False

    def _with_logprobs(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """A forward_backward result with its log-probs. Over the trainer's inline
        limit (5 MB) they come as `logprobs_url`, a signed link valid for an hour."""
        url = result.get("logprobs_url")
        if result.get("logprobs") is not None or not url:
            return result
        return {**result, "logprobs": json.loads(self._gw.fetch(url))}

    def _done(self, handle: str) -> None:
        with self._inflight_lock:
            self._inflight.pop(handle, None)
            self._finished.pop(handle, None)


def _deadline(timeout: Optional[float]) -> Optional[float]:
    return None if timeout is None else time.monotonic() + timeout


def _remaining(deadline: Optional[float]) -> Optional[float]:
    return None if deadline is None else max(deadline - time.monotonic(), 0.0)


def _asdict(params: Any) -> Dict[str, float]:
    check_adam(params, "optim_step")
    if dataclasses.is_dataclass(params):
        return dataclasses.asdict(params)
    return params.model_dump(exclude_none=True)  # Tinker's pydantic AdamParams


def check_adam(params: Any, where: str) -> None:
    """Refuse optimizers other than Adam (Tinker's `DimuonParams`, a Dimuon
    `OptimizerConfig`) rather than train with Adam without saying so."""
    kind = getattr(params, "type", None)
    if kind not in (None, "adam", "adamw"):
        raise NotSupportedError(
            f"{where}: only Adam is supported, not {kind!r} ({type(params).__name__})"
        )


def _split(
    data: List[Dict[str, Any]], max_bytes: int
) -> List[Tuple[List[Dict[str, Any]], int]]:
    """Pack datums into as few requests as fit under `max_bytes`, keeping their
    order. Returns each request's datums and its approximate size in bytes."""
    budget = max_bytes - _ENVELOPE_BYTES
    batches: List[Tuple[List[Dict[str, Any]], int]] = []
    batch: List[Dict[str, Any]] = []
    size = 0
    for datum in data:
        n = len(encode(datum)) + 1
        if n > budget:
            raise PayloadTooLargeError(
                f"one datum of {len(datum['tokens'])} tokens is {n:,} bytes, over the "
                f"{max_bytes:,}-byte request limit (max_request_bytes=)",
                status_code=413,
            )
        if size + n > budget and batch:
            batches.append((batch, size + _ENVELOPE_BYTES))
            batch, size = [], 0
        batch.append(datum)
        size += n
    batches.append((batch, size + _ENVELOPE_BYTES))
    return batches


@dataclasses.dataclass
class _Call:
    """One request of a forward_backward call. `failed`: the trainer turned it, or
    another request of the same call, down, so it isn't part of the step."""

    body: Dict[str, Any]
    call: List["_Call"] = dataclasses.field(repr=False, compare=False)
    """Every request of the same forward_backward call, this one included."""
    handle: Optional[str] = None
    failed: bool = False

    def fail(self) -> None:
        for request in self.call:
            request.failed = True


def _live(step_data: List[_Call]) -> List[Dict[str, Any]]:
    """The bodies of a step's forward_backward requests, less those turned down."""
    return [request.body for request in step_data if not request.failed]


def _optim_metrics(raw: Optional[Dict[str, float]]) -> Dict[str, float]:
    """The trainer's optim_step metrics, with the gradient norm also under
    Tinker's name for it."""
    metrics = dict(raw or {})
    if "grad_norm:mean" in metrics:
        metrics.setdefault("unclipped_grad_l2:mean", metrics["grad_norm:mean"])
    return metrics


_OUTPUT_TYPE = {"cross_entropy": "CrossEntropyLossReturn"}  # Tinker's names


def _merge(
    results: List[Dict[str, Any]], *, batches: List[List[Dict[str, Any]]], loss_fn: str
) -> ForwardBackwardOutput:
    """One `ForwardBackwardOutput` from the results of a split batch."""
    sizes = [len(b) for b in batches]
    metrics: Dict[str, float] = {}
    total = sum(sizes)
    for result, n in zip(results, sizes):
        for key, value in (result.get("metrics") or {}).items():
            if key.endswith(":mean"):  # weight each request's mean by its datums
                metrics[key] = metrics.get(key, 0.0) + value * n / total
            elif key.endswith(":max"):
                metrics[key] = max(metrics.get(key, value), value)
            elif key.endswith(":min"):
                metrics[key] = min(metrics.get(key, value), value)
            else:  # ":sum" and counts add up
                metrics[key] = metrics.get(key, 0.0) + value
    outputs: List[Dict[str, TensorData]] = []
    for result, batch in zip(results, batches):
        rows = result.get("logprobs") or [None] * len(batch)
        for row, datum in zip(rows, batch):
            out: Dict[str, TensorData] = {}
            if row is not None:
                out["logprobs"] = TensorData(row, "float32")
                weights = datum["inputs"].get("weights")
                if loss_fn == "cross_entropy" and weights and len(weights) == len(row):
                    # Tinker's per-token cross-entropy loss: -logprob * weight
                    out["elementwise_loss"] = TensorData(
                        [-lp * w for lp, w in zip(row, weights)], "float32"
                    )
            outputs.append(out)
    return ForwardBackwardOutput(
        loss_fn_output_type=_OUTPUT_TYPE.get(loss_fn, "TorchLossReturn"),
        loss_fn_outputs=outputs,
        metrics=metrics,
    )
