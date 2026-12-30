from __future__ import annotations

import dataclasses
import functools
import json
import logging
import math
import re
import threading
import time
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
)

from ._http import Gateway, encode
from .errors import (
    APIStatusError,
    APITimeoutError,
    NotFoundError,
    NotSupportedError,
    PayloadTooLargeError,
    PostTrainingError,
    RequestFailedError,
    refuse_options,
    refused_field,
    unsupported,
)
from . import futures
from .futures import APIFuture, ClientFuture, fetch_job, run_in, wait_for_job
from .images import IMAGE_TOKEN, image_chunk
from .sampling_client import SamplingClient
from .tokenizer import Tokenizer, load_tokenizer, token_id
from .types import (
    AdamParams,
    ForwardBackwardOutput,
    GetInfoResponse,
    ImageChunk,
    LossFnType,
    OptimStepResponse,
    SaveWeightsForSamplerResponse,
    SaveWeightsExternalResponse,
    LoadWeightsResponse,
    SaveWeightsResponse,
    TensorData,
    datum_to_wire,
    _OptimizerConfig,
)

#: How long `.result()` waits for a training op when no timeout is given.
DEFAULT_TRAIN_TIMEOUT_S = 1800.0
_MAX_REPLAYS = 3
#: The losses the trainer has. Tinker's dro, gspo and stable_reinforce aren't yet.
SUPPORTED_LOSSES = frozenset({"cross_entropy", "importance_sampling", "ppo", "cispo"})
logger = logging.getLogger(__name__)

_ROLLOUT_PATH = re.compile(r"mc://(?P<model_id>[^/]+)/adapters/rollout-(?P<n>\d+)")

# `overwrite` left out: told apart from an explicit `overwrite=False`.
_UNSET: Any = object()
_told_ttl = threading.Event()


# How long the platform keeps a saved adapter (7 days by
# default); states are kept until the model is deleted.
ADAPTER_RETENTION_S = 7 * 24 * 3600


def _ttl_not_applied(ttl_seconds: Optional[float], adapter: bool = False) -> None:
    """Tinker's checkpoint TTL, which Macrocosmos doesn't apply: saved adapters
    are kept 7 days and states until the model is deleted. A TTL is accepted when
    nothing is deleted sooner than it asks (the cookbook's periodic checkpoints
    pass 7 days), said once per process; a longer one on an adapter raises."""
    if ttl_seconds is None:
        return
    if adapter and ttl_seconds > ADAPTER_RETENTION_S:
        raise NotSupportedError(
            f"ttl_seconds={ttl_seconds}: saved adapters are kept for 7 days "
            f"({ADAPTER_RETENTION_S} s), so a longer TTL can't be honoured; pass at "
            "most that, or None"
        )
    if not _told_ttl.is_set():
        _told_ttl.set()
        logger.warning(
            "ttl_seconds=%s isn't applied: Macrocosmos keeps saved adapters for 7 days "
            "and states until the model is deleted",
            ttl_seconds,
        )


class TrainingClient:
    """Trains a LoRA adapter on Macrocosmos trainer GPUs. Tinker's `TrainingClient`.

    Made by `PostTrainingClient.create_lora_training_client()`. The training and
    saving calls return an `APIFuture`. Calls are sent in the order they're made, so you can queue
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
        # The forward_backward calls since the last step.
        self._unstepped: List[_Call] = []
        self._last_step: Optional[APIFuture[OptimStepResponse]] = None
        # forward_backward requests on the gateway, oldest first: handle -> bytes.
        self._inflight: "OrderedDict[str, int]" = OrderedDict()
        # Where a result fetched while making room goes: the slot its future reads.
        # Weak, so a future nobody kept doesn't keep its result.
        self._slots: "weakref.WeakValueDictionary[str, _Slot]" = (
            weakref.WeakValueDictionary()
        )
        self._inflight_lock = threading.Lock()
        self._submitter = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="macrocosmos-post-training-submit"
        )
        # Settles each optim_step in the background, in order, so a step nobody
        # waits on is still replayed if needed and then lets go of its data.
        self._settler = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="macrocosmos-post-training-steps"
        )
        # Named saves, by path, and the step each was made at: sampled through an
        # unnamed save of the same weights (samplers load unnamed saves only).
        # Named saves: their path -> (step, generation) when they were sent. A
        # named save is sampled through a fresh unnamed save of the same weights,
        # so only while both still match.
        # The third number is the save's seq_id: of two saves under one name, the
        # later one's registration stands, whichever resolves last.
        self._named_saves: Dict[str, Tuple[int, int, int]] = {}
        # Goes up with every load_state, and with one whose outcome isn't known:
        # the step number alone can't tell two checkpoints at the same step apart.
        self._generation = 0
        # A load_state that may have been applied without the client knowing its
        # outcome (its wait failed, or its POST's reply was lost): its path, body,
        # seq_id and job handle (None if the reply was lost). Nothing else is sent
        # until its outcome is known (`_settle_load`).
        self._unsettled_load: Optional[Dict[str, Any]] = None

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

        `data` holds `Datum`s, ours or Tinker's, with images or without. An image
        counts as its `expected_tokens` positions, and each loss input needs a value
        for every one: 0 for its targets and weights. A batch too big for one request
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
        if loss_fn not in SUPPORTED_LOSSES:
            raise NotSupportedError(
                f"loss_fn {loss_fn!r} is not supported yet; "
                f"use one of {', '.join(sorted(SUPPORTED_LOSSES))}"
            )
        config = dict(loss_fn_config) if loss_fn_config else None
        # The request around the datums, as sent (seq_id at its widest).
        envelope = len(
            encode(
                {
                    "seq_id": 2**53,
                    "data": [],
                    "loss_fn": loss_fn,
                    "loss_fn_config": config,
                }
            )
        )
        batches = _split(
            [datum_to_wire(d, self._image_token) for d in data],
            self._gw.max_request_bytes,
            envelope,
        )
        call = _Call()

        def resolve(timeout: Optional[float]) -> ForwardBackwardOutput:
            deadline = time.monotonic() + (
                DEFAULT_TRAIN_TIMEOUT_S if timeout is None else timeout
            )
            while True:
                with self._inflight_lock:
                    before = list(call.handles)
                try:
                    results, used = self._wait_call(call, deadline)
                except APIStatusError:
                    if self._replaced(call, before):
                        continue  # e.g. a retired job's status is gone (404)
                    raise
                except RequestFailedError:
                    if self._replaced(call, before):
                        continue  # a retired job's failure: read the current ones
                    # The trainer turned (part of) it down: the call fails as a
                    # whole, as on Tinker, so no part of it belongs to the step.
                    # Parts it accepted make the trainer's count differ; the step's
                    # replay drops them.
                    call.fail(partial=len(call.handles) > 1)
                    raise
                try:
                    results = [self._with_logprobs(r) for r in results]
                except PostTrainingError:
                    if self._replaced(call, used):
                        continue  # e.g. a retired job's logprobs are gone (404)
                    raise
                output = _merge(
                    results, batches=[b for b, _ in batches], loss_fn=loss_fn
                )
                # Decided under the lock a replay records with: a rejection raises,
                # and results from jobs a replay has since replaced are read again.
                with self._inflight_lock:
                    if call.error is not None:  # turned down when a replay resent it
                        raise call.error
                    if call.superseded(used):
                        continue
                    call.reported = True
                    for slot in call.slots:  # the output has them now
                        slot.result = None
                return output

        future = APIFuture(resolve, label=f"forward_backward({len(data)} datums)")
        # Results are kept for a job only while this future exists to read them.
        # Set before sending: making room for a later request can fetch an earlier
        # one's result, which the gateway won't answer for long once it's read.
        call.owner = weakref.ref(
            future, functools.partial(_forget_results, weakref.ref(call))
        )
        with self._lock:
            self._settle_load()
            self._unstepped.append(call)
            try:
                for batch, size in batches:
                    # Making room may read an earlier part: if the trainer turned
                    # it down, the call fails as a whole, so the rest isn't sent.
                    # Its future raises the trainer's error.
                    self._make_room(size)
                    if any(slot.error is not None for slot in call.slots):
                        call.fail(partial=len(call.handles) > 1)
                        break
                    body = {"data": batch, "loss_fn": loss_fn, "loss_fn_config": config}
                    call.bodies.append(body)
                    handle, slot = self._submit_data(body, size, call.owner)
                    call.handles.append(handle)
                    call.slots.append(slot)
            except BaseException:
                # Not sent whole: the call fails, as on Tinker, and none of it is
                # part of the step (the step drops any part that reached the trainer).
                call.fail(partial=True)
                raise
        return future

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
        if optim_params is not None and adam_params is not None:
            raise ValueError("pass optim_params or adam_params, not both")
        if optim_params is None and adam_params is None:
            raise TypeError("optim_step needs optim_params or adam_params")
        params = adam_settings(adam_params or optim_params, "optim_step")
        at_step: int = 0
        step_data: List[_Call] = []
        handle = ""
        previous: Optional[APIFuture[OptimStepResponse]] = None

        # Kept across calls, so waiting again after a timeout picks up where it stopped.
        replays = 0
        resent: Optional[List[Tuple[str, _Call]]] = None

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
                    for h, call in resent:
                        try:
                            self._wait_data(h, _remaining(deadline))
                        except RequestFailedError as e:
                            # Turned down this time: the call fails, its future says
                            # so, and the step's count makes the trainer drop any
                            # part it kept.
                            with self._inflight_lock:
                                call.fail(partial=len(call.bodies) > 1, error=e)
                                told = call.reported
                            if told:  # too late for its future to raise
                                # Logged, not warned: `-W error` would turn a
                                # warning into an exception mid-replay.
                                logger.warning(
                                    "a forward_backward whose result was already "
                                    "returned was turned down when a trainer restart "
                                    "replayed step %d; its gradients aren't in this "
                                    "step: %s",
                                    at_step,
                                    e,
                                )
                    with self._lock:
                        handle = self._submit_step(params, at_step, step_data)
                    resent = None
                result = self._wait(handle, _remaining(deadline), "optim_step")
                if not result.get("replay"):
                    return OptimStepResponse(
                        metrics=_optim_metrics(result.get("metrics"))
                    )
                # The trainer restarted and lost this step's gradients: send them again.
                replays += 1
                if replays > _MAX_REPLAYS:
                    raise RequestFailedError(
                        f"optim_step at step {at_step}: the trainer asked for the step's data {replays} times",
                        handle=handle,
                    )
                # Until each call's resent jobs are in, its future waits: its old
                # jobs' results are about to be read, and are lost.
                try:
                    with self._inflight_lock:
                        for call in step_data:
                            call.replaying = not call.failed
                    for call in step_data:
                        if not call.failed and any(map(self._job_failed, call.handles)):
                            # Turned down, even if nobody read the error.
                            call.fail(partial=len(call.handles) > 1)
                        # The trainer dropped what it had of the step; its original
                        # requests no longer count towards the in-flight limit.
                        call.on_trainer = False
                        for h in call.handles:
                            self._done(h)
                except BaseException as e:  # a Ctrl-C too: don't leave them waiting
                    self._abandon(step_data, at_step, e)
                    raise
                with self._lock:
                    resent = []
                    for i, call in enumerate(step_data):
                        if call.failed:
                            continue
                        call.on_trainer = True
                        # Its future waits on these now: the old jobs went with
                        # the trainer and may never finish.
                        sent: List[Tuple[str, _Slot]] = []
                        try:
                            for body in call.bodies:
                                size = len(encode(body))
                                self._make_room(size)
                                sent.append(self._submit_data(body, size, call.owner))
                        except BaseException as e:
                            # The replay stops here. This call and those not yet
                            # resent fail for good (a network error alone would
                            # leave their futures unsettled), so they don't wait
                            # on it or return a lost result. The step goes on
                            # without them: a part of this one that reached the
                            # trainer makes its count one the trainer can't hold,
                            # so it drops the step's data and asks again, and
                            # only the calls above are resent. A Ctrl-C fails
                            # them the same way, then stops the step.
                            self._abandon(
                                step_data[i:],
                                at_step,
                                e,
                                partial=call if sent else None,
                            )
                            if not isinstance(e, Exception):
                                raise
                            break
                        handles, slots = map(list, zip(*sent))
                        # New slots too: an old one may hold a lost job's result.
                        # All change at once, under the lock readers take, so no
                        # one sees a new job with an old slot.
                        with self._inflight_lock:
                            call.handles, call.slots = handles, slots
                            call.replaying = False
                        resent += [(h, call) for h in handles]

        with self._lock:
            self._settle_load()
            at_step, step_data = self._step, list(self._unstepped)
            handle = self._submit_step(params, at_step, step_data)
            # Only now has the trainer got the step, so only now move on.
            self._step, self._unstepped = at_step + 1, []
            # Read and replaced under one hold: a step made on another thread
            # meanwhile chains behind this one.
            previous = self._last_step
            future: APIFuture[OptimStepResponse] = APIFuture(
                resolve, label=f"optim_step(step {at_step})"
            )
            self._last_step = future
        self._settler.submit(_settle, future)
        return future

    # --- weights --------------------------------------------------------------------

    def save_weights_for_sampler(
        self,
        name: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
        user_metadata: Optional[Dict[str, str]] = None,
    ) -> APIFuture[SaveWeightsForSamplerResponse]:
        """Save the adapter so it can be sampled from. Resolves to its `mc://` path.

        Saved adapters are kept for 7 days: a `ttl_seconds` up to that is
        accepted and not applied (logged once); a longer one raises
        `NotSupportedError`. So does `user_metadata`, not supported yet."""
        refuse_options("save_weights_for_sampler", user_metadata=user_metadata)
        _ttl_not_applied(ttl_seconds, adapter=True)
        with self._lock:
            self._settle_load()
            handle = self._submit("save_weights_for_sampler", {"name": name})
            sent_at = (self._step, self._generation, self._seq)

        def resolve(timeout: Optional[float]) -> SaveWeightsForSamplerResponse:
            result = self._wait(handle, timeout, "save_weights_for_sampler")
            if name is not None:
                # The weights as sent: a load since then shows in the generation,
                # so a late result can't vouch for the loaded weights. A later save
                # under the same name replaced this one on the trainer: its
                # registration stands.
                with self._inflight_lock:
                    kept = self._named_saves.get(result["path"])
                    if kept is None or kept[2] < sent_at[2]:
                        self._named_saves[result["path"]] = sent_at
            return SaveWeightsForSamplerResponse(
                path=result["path"], version=result.get("version")
            )

        return APIFuture(resolve, label=f"save_weights_for_sampler({name or ''})")

    def save_weights_and_get_sampling_client(
        self,
        name: Optional[str] = None,
        retry_config: Any = None,
        record_stability_info: bool = False,
        kind: str = "snapshot",
    ) -> APIFuture[SamplingClient]:
        """Save the adapter and return a sampler for exactly that save.

        Samplers find a session's adapters by save (`adapters/rollout-{n}`), so
        this save is always unnamed: `name` is accepted, as on Tinker, but not
        used. To keep a named copy too, call `save_weights_for_sampler(name)`.
        Only `kind="snapshot"` is supported, not an `inflight` sampler that
        follows later saves. `retry_config` and `record_stability_info` aren't
        supported yet.
        """
        refuse_options(
            "save_weights_and_get_sampling_client",
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )
        if kind != "snapshot":
            raise NotSupportedError(
                f"kind={kind!r} samplers aren't supported yet; use kind='snapshot'"
            )
        saved = self.save_weights_for_sampler()
        return ClientFuture(
            lambda timeout: self.create_sampling_client(saved.result(timeout).path),
            label="save_weights_and_get_sampling_client",
        )

    def create_sampling_client(
        self,
        model_path: Optional[str] = None,
        retry_config: Any = None,
        record_stability_info: bool = False,
    ) -> SamplingClient:
        """A sampler for one of this session's saves (`model_path`, as
        `save_weights_for_sampler()` returns it), or for its newest save.

        Samplers load unnamed saves only. A named save of this client is sampled
        through an unnamed save of the same weights, made now, if no
        `optim_step` was sent since; otherwise this raises `NotSupportedError`.
        `retry_config` and `record_stability_info` aren't supported yet.
        """
        refuse_options(
            "create_sampling_client",
            retry_config=retry_config,
            record_stability_info=record_stability_info,
        )
        if model_path in self._named_saves:
            with self._lock:  # no optim_step or load between the check and the copy
                self._settle_load()
                if self._named_saves.get(model_path, ())[:2] != (
                    self._step,
                    self._generation,
                ):
                    raise NotSupportedError(
                        f"can't sample {model_path!r}: it's a named save, and the "
                        "weights have changed since (a step or a load); sample an "
                        "unnamed save instead"
                    )
                handle = self._submit("save_weights_for_sampler", {"name": None})
            model_path = self._wait(handle, None, "save_weights_for_sampler")["path"]
        return SamplingClient(
            self._gw,
            self.session_id,
            base_model=self._info.model_data.model_name,
            model_path=model_path,
            version=None if model_path is None else self._save_number(model_path),
            tokenizer_id=self._info.model_data.tokenizer_id,
            tokenizer_revision=self._info.model_data.tokenizer_revision,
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
        self,
        name: str,
        ttl_seconds: Optional[float] = None,
        age_encryption_recipients: Optional[List[str]] = None,
    ) -> APIFuture[SaveWeightsExternalResponse]:
        """Save the adapter to download it. Every saved adapter is already a
        standard PEFT adapter, so this is `save_weights_for_sampler` under
        Tinker's name; download it with `post_training.download(path, dir)`.
        Encrypted exports (`age_encryption_recipients`) aren't supported yet.
        Saved adapters are kept for 7 days: a `ttl_seconds` up to that is
        accepted and not applied; a longer one raises `NotSupportedError`."""
        if age_encryption_recipients:
            raise NotSupportedError(
                "encrypted exports (age_encryption_recipients) are not supported yet"
            )
        _ttl_not_applied(ttl_seconds, adapter=True)
        return self.save_weights_for_sampler(name).then(
            lambda saved: SaveWeightsExternalResponse(path=saved.path),
            label=f"save_weights_external({name})",
        )

    async def save_weights_external_async(
        self, name: str, **kw: Any
    ) -> APIFuture[SaveWeightsExternalResponse]:
        return await run_in(self._submitter, self.save_weights_external, name, **kw)

    def save_state(
        self,
        name: str,
        ttl_seconds: Optional[int] = None,
        overwrite: bool = _UNSET,
        user_metadata: Optional[Dict[str, str]] = None,
    ) -> APIFuture[SaveWeightsResponse]:
        """Save the trainer's state: the LoRA's weights, AdamW's moments and the
        step. Resolves to its path, `mc://{model_id}/states/{name}`, which
        `load_state` and `create_training_client_from_state` take.

        A state saved under a name already used replaces it, as Tinker's
        `overwrite=True` does. An explicit `overwrite=False` (keep the old one,
        fail instead) isn't supported yet and raises `NotSupportedError`; left
        out, the state is replaced. `ttl_seconds` is accepted and not applied:
        states are kept until the model is deleted. `user_metadata` isn't
        supported yet.

        The trainer also keeps one after every step and when the session closes,
        at `mc://{model_id}/latest`, so a run that stopped can resume without one."""
        if overwrite is False:
            raise NotSupportedError(
                "save_state(overwrite=False) is not supported yet: a state saved "
                "under a name already used replaces it; pass overwrite=True or use "
                "a new name"
            )
        refuse_options("save_state", user_metadata=user_metadata)
        _ttl_not_applied(ttl_seconds)
        with self._lock:
            self._settle_load()
            handle = self._submit("save_state", {"name": name})

        def resolve(timeout: Optional[float]) -> SaveWeightsResponse:
            return SaveWeightsResponse(
                path=self._wait(handle, timeout, "save_state")["path"]
            )

        return APIFuture(resolve, label=f"save_state({name})")

    def load_state(self, path: str) -> APIFuture[LoadWeightsResponse]:
        """Load a saved state's weights; AdamW starts fresh. `path` is one
        `save_state` returned, or `mc://{model_id}/latest`, of this model or of
        another session's (open or closed) on the same base model and LoRA rank.
        Or an adapter's of yours, from `upload`: its weights, at step 0."""
        return self._load_state(path, optimizer=False)

    def load_state_with_optimizer(self, path: str) -> APIFuture[LoadWeightsResponse]:
        """Load a saved state exactly: weights and AdamW's moments."""
        return self._load_state(path, optimizer=True)

    def _load_state(
        self,
        path: str,
        *,
        optimizer: bool,
        job: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> APIFuture[LoadWeightsResponse]:
        """Load a saved state and wait for it. With `job`, the load it submits is
        kept there, so waiting again (after a network error) polls that same load
        rather than sending another, which could load a newer `latest`."""
        from .rest_client import parse_state_path, parse_upload_path

        if parse_upload_path(path, optimizer=optimizer) is None:
            parse_state_path(path)  # a saved adapter's, or a typo, fails here
        # The model's step becomes the state's, and each optim_step says which step
        # it applies at: so the load is waited on here, and the step taken from it.
        previous = self._last_step
        if previous is not None:
            try:  # a step still settling could replay over the loaded state
                previous.result()
            except Exception:
                # Failed for good, its error is its caller's and loading recovers
                # from it. Not settled (a timeout, a network error), it could still
                # replay over the loaded weights: wait for it before loading.
                if not previous.done():
                    raise
        with self._lock:
            if self._unstepped:
                raise ValueError(
                    "load_state would drop the gradients of the forward_backward calls "
                    "sent since the last optim_step; call optim_step first"
                )
            handle = (job or {}).get("handle")
            body = {"path": path, "optimizer": optimizer}
            seq = (job or {}).get("seq")
            if handle is None:
                # Taken once: if every reply to the POST is lost, a resend under
                # it gets that same load back, not a new one of a `latest` that
                # may have moved since.
                if seq is None:
                    self._seq += 1
                    seq = self._seq
                    if job is not None:
                        job["seq"] = seq
                taken: List[bool] = []
                try:
                    handle = self._submit(
                        "load_state", body, seq, lambda: taken.append(True)
                    )
                except BaseException as e:
                    # A send of it may have been carried out (its reply lost, a 5xx
                    # other than 503): the gateway may have taken the load. Turned
                    # away every time (a 4xx, a 503, no connection), nothing was
                    # loaded, and an earlier unsettled load stays as it was.
                    if taken:
                        self._unsure_of_load(path, body, seq, None)
                    if isinstance(e, NotFoundError):
                        # The gateway's 404 names this model (the route's): say the path.
                        raise NotFoundError(
                            f"no saved state at {path} ({e})"
                            if "state not found" in str(e)
                            else f"{e} (loading {path})",
                            status_code=404,
                            body=e.body,
                        ) from None
                    raise
                if job is not None:
                    job["handle"] = handle
            try:
                result = self._wait(handle, timeout, "load_state")
            except RequestFailedError as e:  # the job failed: say what it loaded
                raise RequestFailedError(
                    f"loading {path}: {e}", handle=e.handle, retryable=e.retryable
                ) from None
            except BaseException:
                self._unsure_of_load(path, body, seq, handle)
                raise
            self._loaded(result)
        return APIFuture.completed(
            LoadWeightsResponse(path=path), label=f"load_state({path})"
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

    async def load_state_async(self, path: str) -> APIFuture[LoadWeightsResponse]:
        return await run_in(self._submitter, self.load_state, path)

    async def load_state_with_optimizer_async(
        self, path: str
    ) -> APIFuture[LoadWeightsResponse]:
        return await run_in(self._submitter, self.load_state_with_optimizer, path)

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
        """The base model's tokenizer, loaded locally from the Hugging Face Hub:
        the repo and revision `get_info().model_data` names, else (an older
        gateway's model info names none) the model's own repo."""
        data = self._info.model_data
        return load_tokenizer(
            data.tokenizer_id or data.model_name, data.tokenizer_revision
        )

    def image_chunk(self, image: Any) -> ImageChunk:
        """An image for a prompt or a datum: a PNG or JPEG file's bytes or path, or a
        Pillow image. Its `expected_tokens` is what the base model reads it as, worked
        out from the image's size and the model's settings on the Hugging Face Hub.

        In a prompt it goes where the model's chat format puts images, on Qwen between
        `<|vision_start|>` and `<|vision_end|>`; `utils.render_prompt` does that."""
        return image_chunk(image, self._info.model_data.model_name)

    def _image_token(self) -> int:
        """The placeholder token an image's place in a prompt is filled with."""
        return token_id(
            self.get_tokenizer(),
            IMAGE_TOKEN,
            f"{self._info.model_data.model_name} doesn't take images",
        )

    async def get_info_async(self) -> GetInfoResponse:
        return self.get_info()

    async def create_sampling_client_async(
        self, *args: Any, **kw: Any
    ) -> SamplingClient:
        return await run_in(self._submitter, self.create_sampling_client, *args, **kw)

    def get_telemetry(self) -> None:
        """None: this client sends no telemetry."""
        return None

    # --- not on Macrocosmos yet -----------------------------------------------------

    get_console_url = unsupported("a web console for training runs")

    def forward(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(
            "forward (loss without gradients) is not supported yet; use forward_backward"
        )

    def forward_backward_custom(self, *_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(
            "custom loss functions are not supported yet; pick a built-in loss_fn"
        )

    async def forward_async(self, *args: Any, **kwargs: Any) -> NoReturn:
        self.forward(*args, **kwargs)

    async def forward_backward_custom_async(
        self, *args: Any, **kwargs: Any
    ) -> NoReturn:
        self.forward_backward_custom(*args, **kwargs)

    def __repr__(self) -> str:
        return f"TrainingClient(model_id={self.model_id!r}, step={self._step})"

    # --- plumbing -------------------------------------------------------------------

    def _loaded(self, result: Dict[str, Any]) -> None:
        """A load finished: the trainer's step is the state's. Call with the lock held."""
        self._step = int(result["step"])
        self._generation += 1
        self._named_saves.clear()  # their step numbers no longer mean these weights
        self._unsettled_load = None

    def _unsure_of_load(
        self, path: str, body: Dict[str, Any], seq: Any, handle: Optional[str]
    ) -> None:
        """A load may have been applied, and its outcome isn't known: the weights
        may have changed (named saves no longer vouch for them), and nothing else
        is sent until it's settled. Call with the lock held."""
        self._unsettled_load = {
            "path": path,
            "body": body,
            "seq": seq,
            "handle": handle,
        }
        self._generation += 1

    def _settle_load(self) -> None:
        """Before anything is sent: the outcome of a load_state that may have been
        applied, from one look at its job (found again under its seq_id if its
        POST's reply was lost: the gateway answers with that same load, never a
        new one). Loaded, the step is the state's; failed or refused, nothing
        changed. Still running or unreadable, this raises rather than send a step
        the trainer would refuse. Call with the lock held."""
        pending = self._unsettled_load
        if pending is None:
            return
        path, handle = pending["path"], pending["handle"]
        try:
            if handle is None:
                # A refusal of this resend says nothing of the first send, which
                # may have been taken: the load stays unsettled until a job says.
                handle = self._submit("load_state", pending["body"], pending["seq"])
                pending["handle"] = handle
            job = fetch_job(self._gw, handle)
        except Exception as e:  # noqa: BLE001 - not known: say how to recover
            raise PostTrainingError(
                f"load_state({path}) didn't finish and its job ({handle}) can't be "
                f"read ({e}); call load_state again before training"
            ) from None
        state = job.get("state") if isinstance(job, dict) else None
        if state == "done":
            self._loaded(job.get("result") or {})
        elif state == "failed":
            self._unsettled_load = None  # the trainer kept the state it had
        else:
            raise PostTrainingError(
                f"load_state({path}) hasn't finished on the trainer yet ({handle}); "
                "try again shortly, or call load_state again"
            )

    def _submit(
        self,
        op: str,
        body: Dict[str, Any],
        seq: Optional[int] = None,
        maybe_taken: Optional[Callable[[], None]] = None,
    ) -> str:
        """Queue one op. Call with the lock held, so `seq_id`s go out in order.
        `seq` resends an op under the `seq_id` it was first sent with: the
        gateway answers with that op's job rather than starting another."""
        if seq is None:
            self._seq += 1
            seq = self._seq
        reply = self._gw.request(
            "POST",
            f"/models/{self.model_id}/{op}",
            {"seq_id": seq, **body},
            ride_out=True,  # deduped by seq_id: a resend can't apply twice
            maybe_taken=maybe_taken,
        )
        return _handle_of(reply, op)

    def _submit_data(
        self, body: Dict[str, Any], size: int, owner: Any
    ) -> Tuple[str, "_Slot"]:
        """Queue one forward_backward request of `size` bytes, once `_make_room`
        has made room for it, and return its job and the slot its result is kept
        in for `owner` (a weak reference to the future that reads it), made
        before the job counts as in flight. Call with the lock held."""
        try:
            handle = self._submit("forward_backward", body)
        except APIStatusError as e:
            if refused_field(e, "images"):
                raise NotSupportedError(f"images need a newer gateway: {e}") from e
            raise
        slot = self._slot_of(handle, owner)
        if self._gw.max_inflight_bytes:
            with self._inflight_lock:
                self._inflight[handle] = size
        return handle, slot

    def _make_room(self, size: int) -> None:
        """Wait for the oldest requests to finish until `size` more bytes fit.
        A request bigger than the whole limit goes out once nothing else is queued."""
        limit = self._gw.max_inflight_bytes
        while limit:
            with self._inflight_lock:
                if not self._inflight or sum(self._inflight.values()) + size <= limit:
                    return
                oldest = next(iter(self._inflight))
            self._wait_for_room(oldest)
            self._done(oldest)  # also when it timed out, was retired or is gone

    def _wait_for_room(self, oldest: str) -> None:
        """Wait until the oldest request finishes (its outcome is kept in its slot
        for its future), a replay retires it (a lost job), or
        DEFAULT_TRAIN_TIMEOUT_S passes."""
        slot = self._slot_of(oldest)

        def finished() -> bool:
            with self._inflight_lock:
                if oldest not in self._inflight:  # retired
                    return True
            return self._read(oldest, slot)

        try:
            futures.poll(finished, bool, timeout=DEFAULT_TRAIN_TIMEOUT_S, what=oldest)
        except (APITimeoutError, APIStatusError):
            return  # e.g. lost with a trainer (404): its own future reports it
        self._fetch_logprobs(slot)

    def _replaced(self, call: "_Call", handles: List[str]) -> bool:
        """Whether a replay has given the call new jobs since `handles`, or is
        about to."""
        with self._inflight_lock:
            return call.superseded(handles)

    def _slot_of(self, handle: str, owner: Any = None) -> "_Slot":
        """The job's slot, made if none is kept (as for a job no future reads any
        more), so its one read is shared by its readers."""
        with self._inflight_lock:
            slot = self._slots.get(handle)
            if slot is None:
                slot = self._slots[handle] = _Slot()
            if owner is not None:
                slot.owner = owner
        return slot

    def _wait_call(
        self, call: "_Call", deadline: float
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """A call's results and the jobs they came from: its current jobs, looked
        at again before each poll, so a replay that resends the call (new jobs)
        is followed mid-wait. One deadline, and the poll backoff, for the whole
        wait."""
        delay = 0.2
        outage = futures.Outage(deadline)
        while True:
            with self._inflight_lock:  # a job and its slot, as a replay left them
                if call.error is not None:  # failed by a replay; its jobs may be lost
                    raise call.error
                handles, slots = list(call.handles), list(call.slots)
                replaying = call.replaying  # its jobs are lost: wait for the new ones
            results: List[Dict[str, Any]] = []
            try:
                for handle, slot in zip(handles, slots):
                    if replaying or not self._read(handle, slot):
                        break
                    _raise_if_failed(handle, slot)
                    results.append(slot.result or {})
                else:
                    return results, handles
            except futures._HICCUPS as e:
                # A busy gateway: keep reading the same jobs until the deadline.
                delay = max(delay, outage.failed(e))
            else:
                outage.over()
            if time.monotonic() + delay > deadline:
                raise APITimeoutError(
                    f"forward_backward ({handle}): not finished in time; wait again"
                )
            time.sleep(delay)
            delay = min(delay * 1.5, futures.MAX_POLL_DELAY_S)

    def _abandon(
        self,
        calls: List["_Call"],
        at_step: int,
        e: BaseException,
        partial: Optional["_Call"] = None,
    ) -> None:
        """Fail for good the calls a step's replay didn't resend, because of `e`, so
        their futures raise instead of waiting on jobs the trainer lost. `partial`
        is one that got part of itself onto the trainer."""
        failure = RequestFailedError(
            f"forward_backward: not resent when a trainer restart "
            f"replayed step {at_step}: {type(e).__name__}: {e}",
            retryable=isinstance(e, futures._TRANSIENT),
        )
        failure.__cause__ = e
        with self._inflight_lock:
            for call in calls:
                if not call.failed:
                    call.fail(partial=call is partial, error=failure)

    def _submit_step(
        self, params: Dict[str, float], at_step: int, step_data: List["_Call"]
    ) -> str:
        """Submit the step with the number of forward_backward requests it holds.
        When a failed call may have left part of itself on the trainer, the number
        sent can't match the trainer's, so it asks for the step's data again,
        dropping what it had, and only the calls that didn't fail are resent."""
        pending = len(_live(step_data))
        stray = [c for c in step_data if c.failed and c.partial and c.on_trainer]
        if stray:
            pending += sum(len(c.bodies) for c in stray) + 1
        return self._submit(
            "optim_step",
            {"adam_params": params, "at_step": at_step, "pending": pending},
        )

    def _wait(self, handle: str, timeout: Optional[float], op: str) -> Dict[str, Any]:
        """Wait for a job its own future reads once (not a forward_backward)."""
        return wait_for_job(
            self._gw,
            handle,
            DEFAULT_TRAIN_TIMEOUT_S if timeout is None else timeout,
            what=f"{op} ({handle})",
        )

    def _job_failed(self, handle: str) -> bool:
        """Whether a forward_backward job has finished as failed, from one look (no
        waiting: a call lost with a trainer may never finish). Best effort: a job
        not yet final, or a failed look, counts as not failed, and is resent."""
        slot = self._slot_of(handle)
        for attempt in range(3):
            try:
                return self._read(handle, slot, wait=False) and slot.error is not None
            except Exception:  # noqa: BLE001 - try again, then count it as not failed
                time.sleep(0.5 * 2**attempt)
        return False

    def _read(self, handle: str, slot: "_Slot", wait: bool = True) -> bool:
        """Whether a forward_backward job has finished. The gateway removes a
        finished job shortly after it is read, so it is read once, by one reader
        at a time, into `slot`. With `wait=False`, a job another reader is
        looking at counts as not finished yet."""
        if slot.done:
            return True
        if not slot.lock.acquire(blocking=wait):
            return False
        try:
            if slot.done:
                return True
            job = fetch_job(self._gw, handle)
            if job.get("state") not in ("done", "failed"):
                return False
            kept = slot.owner is not None and slot.owner() is not None
            with self._inflight_lock:
                self._inflight.pop(handle, None)
                if job["state"] == "failed":
                    slot.error = job.get("error") or "no reason given"
                elif kept:
                    slot.result = job.get("result") or {}
                slot.done = True
        finally:
            slot.lock.release()
        return True

    def _fetch_logprobs(self, slot: "_Slot") -> None:
        """Fetch a kept result's log-probs now: their link lasts an hour, and the
        future may read the result later than that. Its future tries again if
        this fails."""
        result = slot.result
        if result is None:
            return
        try:
            fetched = self._with_logprobs(result)
        except PostTrainingError:
            return
        # Kept only if no one dropped the result meanwhile (its future reported
        # it, under this lock, or was garbage-collected): else it would stay in
        # memory for nothing.
        with self._inflight_lock:
            alive = slot.owner is not None and slot.owner() is not None
            if slot.result is result and alive:
                slot.result = fetched

    def _wait_data(self, handle: str, timeout: Optional[float]) -> None:
        """Wait for a forward_backward job; RequestFailedError if it failed."""
        slot = self._slot_of(handle)
        futures.poll(
            lambda: self._read(handle, slot),
            bool,
            timeout=DEFAULT_TRAIN_TIMEOUT_S if timeout is None else timeout,
            what=handle,
        )
        _raise_if_failed(handle, slot)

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


def _handle_of(reply: Any, what: str) -> str:
    """The job handle a submission's reply carries; an SDK error if it has none
    (the request isn't sent again: it may have been taken)."""
    if isinstance(reply, dict) and isinstance(reply.get("handle"), str):
        return reply["handle"]
    raise PostTrainingError(
        f"{what}: the gateway's reply has no job handle: {reply!r:.200}"
    )


def _raise_if_failed(handle: str, slot: "_Slot") -> None:
    if slot.error is not None:
        raise RequestFailedError(
            f"forward_backward ({handle}) failed: {slot.error}", handle=handle
        )


def _forget_results(call_ref: "weakref.ref[_Call]", _dead: Any) -> None:
    """A call's future is gone: drop the results kept for it to read."""
    call = call_ref()
    if call is not None:
        for slot in call.slots:
            slot.result = None


def _deadline(timeout: Optional[float]) -> Optional[float]:
    return None if timeout is None else time.monotonic() + timeout


def _remaining(deadline: Optional[float]) -> Optional[float]:
    return None if deadline is None else max(deadline - time.monotonic(), 0.0)


def adam_settings(params: Any, where: str) -> Dict[str, float]:
    """Adam's settings as the trainer takes them, from our AdamParams, Tinker's
    (pydantic) AdamParams, a dict, or Tinker's AdamOptimizerConfig. Anything else,
    or a field Adam doesn't have, is refused rather than trained as Adam."""
    check_adam(params, where)
    if isinstance(params, AdamParams):
        return dataclasses.asdict(params)
    if isinstance(params, Mapping):
        fields = dict(params)
    elif (
        isinstance(params, _OptimizerConfig)
        or getattr(params, "type", None) in ("adam", "adamw")  # says it's Adam
        or (
            hasattr(params, "model_dump")
            and type(params).__name__ in ("AdamParams", "AdamOptimizerConfig")
        )
    ):
        fields = (
            params.model_dump(exclude_none=True)
            if hasattr(params, "model_dump")
            else dict(getattr(params, "__dict__", {}))
        )
    else:
        raise NotSupportedError(
            f"{where}: only Adam is supported, not {type(params).__name__}; "
            "pass AdamParams"
        )
    adam = dataclasses.asdict(AdamParams())
    fields.pop("type", None)
    unknown = sorted(set(fields) - set(adam))
    if unknown:
        raise NotSupportedError(
            f"{where}: Adam has no {', '.join(unknown)} (it takes {', '.join(adam)})"
        )
    return {**adam, **fields}


def check_adam(params: Any, where: str) -> None:
    """Refuse optimizers other than Adam (Tinker's `DimuonParams`, a Dimuon
    `OptimizerConfig`, or a dict saying so) rather than train with Adam without
    saying so."""
    if isinstance(params, Mapping):
        kind = params.get("type")
    else:
        kind = getattr(params, "type", None)
    if kind not in (None, "adam", "adamw"):
        raise NotSupportedError(
            f"{where}: only Adam is supported, not {kind!r} ({type(params).__name__})"
        )


def _split(
    data: List[Dict[str, Any]], max_bytes: int, envelope: int
) -> List[Tuple[List[Dict[str, Any]], int]]:
    """Pack datums into as few requests as fit under `max_bytes`, keeping their
    order; `envelope` is the size of a request around its datums. Returns each
    request's datums and its size in bytes."""
    budget = max_bytes - envelope
    batches: List[Tuple[List[Dict[str, Any]], int]] = []
    batch: List[Dict[str, Any]] = []
    size = 0
    for datum in data:
        n = len(encode(datum)) + 1
        if n > budget:
            raise PayloadTooLargeError(
                f"one datum of {len(datum['tokens'])} tokens, images included, is "
                f"{n:,} bytes, over the request limit of {max_bytes:,} bytes "
                "(max_request_bytes); a datum can't be split across requests, so make "
                "it smaller",
                status_code=413,
            )
        if size + n > budget and batch:
            batches.append((batch, size + envelope))
            batch, size = [], 0
        batch.append(datum)
        size += n
    batches.append((batch, size + envelope))
    return batches


@dataclasses.dataclass
class _Call:
    """One forward_backward call: its requests (a big batch is split into several)
    and their jobs. `failed`: it wasn't sent whole, or the trainer turned part of it
    down, so none of it is part of the step. `partial`: part of it may still be on
    the trainer. `on_trainer`: sent since the trainer last dropped the step's data."""

    bodies: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    handles: List[str] = dataclasses.field(default_factory=list)
    slots: List["_Slot"] = dataclasses.field(default_factory=list)
    """Where each job's result goes if it's fetched before the future reads it."""
    owner: Any = dataclasses.field(default=None, repr=False)
    """A weak reference to the call's future."""
    failed: bool = False
    partial: bool = False
    on_trainer: bool = True
    error: Optional[BaseException] = None
    """Why a step's replay turned it down: what its future raises."""
    reported: bool = False
    """Its future has returned its output."""
    replaying: bool = False
    """A step's replay is replacing its jobs: its future waits for the new ones."""

    def superseded(self, handles: List[str]) -> bool:
        """Whether a replay has replaced `handles`, or is about to. Call under
        the client's `_inflight_lock`."""
        return self.handles != handles or self.replaying

    def fail(self, *, partial: bool, error: Optional[BaseException] = None) -> None:
        self.failed = True
        self.replaying = False
        self.partial = self.partial or partial
        self.error = self.error or error


class _Slot:
    """A forward_backward request's outcome, kept from the one read of its job."""

    __slots__ = ("done", "result", "error", "owner", "lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()  # held while its job is read
        self.done = False  # its job has finished and been read
        self.result: Optional[Dict[str, Any]] = None  # kept while `owner` lives
        self.error: Optional[str] = None  # why it failed
        self.owner: Any = None  # a weak reference to the future that reads it


def _settle(future: "APIFuture[Any]") -> None:
    """Resolve a future in the background; its caller still sees the outcome."""
    try:
        future.result()
    except Exception:  # noqa: BLE001
        pass


def _live(step_data: List[_Call]) -> List[Dict[str, Any]]:
    """The bodies of a step's forward_backward requests, less the failed calls'."""
    return [body for call in step_data if not call.failed for body in call.bodies]


def _optim_metrics(raw: Optional[Dict[str, float]]) -> Dict[str, float]:
    """The trainer's optim_step metrics, with the gradient norm also under
    Tinker's name for it."""
    # The trainer sends a non-finite value as null.
    metrics = {k: math.nan if v is None else v for k, v in (raw or {}).items()}
    if "grad_norm:mean" in metrics:
        metrics.setdefault("unclipped_grad_l2:mean", metrics["grad_norm:mean"])
    return metrics


_OUTPUT_TYPE = {"cross_entropy": "CrossEntropyLossReturn"}  # Tinker's names


def _merge(
    results: List[Dict[str, Any]], *, batches: List[List[Dict[str, Any]]], loss_fn: str
) -> ForwardBackwardOutput:
    """One `ForwardBackwardOutput` from the results of a split batch."""
    # The trainer's means are per trained token: weight each request's by its
    # `weight:sum`, or by its datums when it doesn't say.
    shares = [(r.get("metrics") or {}).get("weight:sum") for r in results]
    shares = [None if w is None or math.isnan(w) else w for w in shares]
    if any(w is None for w in shares) or not sum(shares):
        shares = [len(b) for b in batches]
    total = sum(shares)
    metrics: Dict[str, float] = {}
    for result, share in zip(results, shares):
        for key, value in (result.get("metrics") or {}).items():
            if value is None:  # the trainer sends a non-finite value as null
                value = math.nan
            if key.endswith(":mean"):
                metrics[key] = metrics.get(key, 0.0) + value * share / total
            elif key.endswith((":max", ":min")):
                best = max if key.endswith(":max") else min
                seen = metrics.get(key, value)
                # NaN wins whichever request it came in, as for :sum and :mean.
                nan = math.isnan(seen) or math.isnan(value)
                metrics[key] = math.nan if nan else best(seen, value)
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
