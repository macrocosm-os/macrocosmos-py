"""Tinker's types, with Tinker's names and fields, and no numpy or torch needed.

`ModelInput`, `Datum`, `TensorData` and friends behave like `tinker.types`. The
clients also accept Tinker's own objects (and numpy arrays or torch tensors),
so code built for Tinker, the cookbook included, can pass what it already has.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .errors import NotSupportedError

LossFnType = Literal[
    "cross_entropy",
    "importance_sampling",
    "ppo",
    "cispo",
    "dro",
    "gspo",
    "stable_reinforce",
]
StopReason = Literal["stop", "length"]
SamplingClientKind = Literal["snapshot", "inflight"]
TensorDtype = Literal["int64", "float32"]


# --- inputs -------------------------------------------------------------------


@dataclass(frozen=True)
class EncodedTextChunk:
    tokens: List[int]
    type: Literal["encoded_text"] = "encoded_text"

    def __post_init__(self) -> None:
        # A copy, as Tinker's pydantic model makes: callers reuse and clear the
        # list they passed (the cookbook's `_flat_ob_to_model_input` does).
        object.__setattr__(self, "tokens", list(token_ids(self.tokens)))

    @property
    def length(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class ImageChunk:
    """An image in a prompt: a PNG or JPEG file (`data`), which the model reads as
    `expected_tokens` tokens. The clients' `image_chunk()` makes one with the count
    filled in. A wrong count fails the call; none raises before anything is sent."""

    data: bytes = field(repr=False)
    format: Literal["png", "jpeg"]
    expected_tokens: Optional[int] = None
    type: Literal["image"] = "image"

    def __post_init__(self) -> None:
        if self.format not in ("png", "jpeg"):
            raise ValueError(
                f"an image's format is 'png' or 'jpeg', not {self.format!r}"
            )

    @property
    def length(self) -> int:
        return _image_length(self)


class ImageAssetPointerChunk:
    """Tinker's pointer to a stored image, by name only: the cookbook refers to it."""

    def __init__(self, *_: Any, **__: Any) -> None:
        raise NotSupportedError(
            "ImageAssetPointerChunk is not supported: send the file in an ImageChunk"
        )


ModelInputChunk = Union[EncodedTextChunk, ImageChunk]


@dataclass(frozen=True)
class ModelInput:
    """A prompt: a list of chunks, token ids and images."""

    chunks: List[ModelInputChunk] = field(default_factory=list)

    @classmethod
    def from_ints(cls, tokens: Sequence[int]) -> "ModelInput":
        return cls([EncodedTextChunk(tokens)])  # the chunk copies them

    @classmethod
    def empty(cls) -> "ModelInput":
        return cls([])

    def to_ints(self) -> List[int]:
        """The token ids of a text prompt. An image has none, so a prompt with one
        raises `ValueError`, as on Tinker."""
        if any(is_image(chunk) for chunk in self.chunks):
            raise ValueError("to_ints() is for text only: this ModelInput has an image")
        return [t for chunk in self.chunks for t in chunk.tokens]

    def append(self, chunk: ModelInputChunk) -> "ModelInput":
        return ModelInput([*self.chunks, chunk])

    def append_int(self, token: int) -> "ModelInput":
        return self.append(EncodedTextChunk([token]))

    @property
    def length(self) -> int:
        return sum(chunk.length for chunk in self.chunks)


@dataclass(frozen=True)
class TensorData:
    """A flat list of numbers, with Tinker's `from_numpy` / `from_torch` / `tolist`."""

    data: List[Union[int, float]]
    dtype: TensorDtype = "float32"
    shape: Optional[List[int]] = None

    @classmethod
    def from_numpy(cls, array: Any) -> "TensorData":
        return cls(
            array.reshape(-1).tolist(), _dtype_of(str(array.dtype)), list(array.shape)
        )

    @classmethod
    def from_torch(cls, tensor: Any) -> "TensorData":
        t = tensor.detach().cpu()
        return cls(t.reshape(-1).tolist(), _dtype_of(str(t.dtype)), list(t.shape))

    def tolist(self) -> List[Union[int, float]]:
        return list(self.data)

    def to_numpy(self) -> Any:
        import numpy as np

        array = np.asarray(self.data, dtype=self.dtype)
        return array.reshape(self.shape) if self.shape else array

    def to_torch(self) -> Any:
        import torch

        return torch.as_tensor(self.to_numpy())


LossFnInputs = Dict[str, TensorData]


@dataclass(frozen=True)
class PromptProvenanceSpan:
    """Positions that came from the prompt of sampled sequence `sequence_id`."""

    sequence_id: str
    length: int
    offset: int = 0


@dataclass(frozen=True)
class SampledProvenanceSpan:
    """Positions that were sampled as part of sequence `sequence_id`."""

    sequence_id: str
    length: int
    offset: int = 0


ProvenanceSpan = Union[PromptProvenanceSpan, SampledProvenanceSpan]


@dataclass(frozen=True)
class Datum:
    """One training example: the input tokens and the loss function's inputs."""

    model_input: ModelInput
    loss_fn_inputs: Mapping[str, Any]
    model_input_spans: Optional[List[ProvenanceSpan]] = None
    loss_fn_input_spans: Optional[List[ProvenanceSpan]] = None

    def with_provenance(
        self,
        *,
        model_input: Optional[List[ProvenanceSpan]] = None,
        loss_fn_inputs: Optional[List[ProvenanceSpan]] = None,
    ) -> "Datum":
        """Record which sampled sequence each position came from (for `stable_reinforce`).

        Kept on the datum; the gateway doesn't take provenance yet.
        """
        return replace(
            self, model_input_spans=model_input, loss_fn_input_spans=loss_fn_inputs
        )


# --- options ------------------------------------------------------------------


@dataclass(frozen=True)
class AdamParams:
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-12
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0


class _OptimizerConfig:
    """Tinker's optimizer configs, by name. Only Adam trains here; a Dimuon one is
    refused with `NotSupportedError` where it's used."""

    type: str = ""

    def __init__(self, **fields: Any) -> None:
        self.__dict__.update(fields)


class AdamOptimizerConfig(_OptimizerConfig):
    type = "adamw"


class DimuonOptimizerConfig(_OptimizerConfig):
    type = "dimuon"


class DimuonParams(_OptimizerConfig):
    type = "dimuon"


OptimizerConfig = Union[AdamOptimizerConfig, DimuonOptimizerConfig]


@dataclass(frozen=True)
class SamplingParams:
    """How a prompt is sampled.

    `max_context_length` bounds prompt plus completion, in tokens: the gateway lets
    the completion take `max_context_length - len(prompt)` tokens at most, or
    `max_tokens` if that is fewer. It must leave room after the prompt, and be no
    longer than the model's own (`get_server_capabilities()`'s
    `max_context_length`): one with no room raises `ValueError` before it is
    sent, one too long fails with a 422, and a gateway that doesn't take the
    field yet raises `NotSupportedError`."""

    max_tokens: Optional[int] = None
    seed: Optional[int] = None
    stop: Union[str, Sequence[str], Sequence[int], None] = None
    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    max_context_length: Optional[int] = None


# --- results ------------------------------------------------------------------


@dataclass(frozen=True)
class SampledSequence:
    stop_reason: StopReason
    tokens: List[int]
    logprobs: Optional[List[float]] = None
    sequence_id: Optional[str] = None


@dataclass(frozen=True)
class SampleResponse:
    sequences: List[SampledSequence]
    policy_version: Optional[int] = None
    """The adapter version that produced the samples; -1 is the base model."""
    prompt_cache_hit_tokens: int = 0
    """Prompt tokens the sampler served from its prefix cache."""
    prompt_logprobs: Optional[List[Optional[float]]] = None
    """With `include_prompt_logprobs=True`: each prompt token's logprob given the
    ones before it, None for the first. Otherwise None."""
    topk_prompt_logprobs: Optional[List[Any]] = None


@dataclass(frozen=True)
class ForwardBackwardOutput:
    loss_fn_output_type: str
    loss_fn_outputs: List[Dict[str, TensorData]]
    metrics: Dict[str, float]


@dataclass(frozen=True)
class OptimStepResponse:
    metrics: Optional[Dict[str, float]] = None


@dataclass(frozen=True)
class SaveWeightsForSamplerResponse:
    path: str
    """An `mc://` path to the saved adapter."""
    version: Optional[int] = None


@dataclass(frozen=True)
class SaveWeightsResponse:
    path: str


@dataclass(frozen=True)
class LoadWeightsResponse:
    path: Optional[str] = None
    """The `mc://` state that was loaded."""


@dataclass(frozen=True)
class SaveWeightsExternalResponse:
    path: str
    """An `mc://` path; download its files with `download()`."""


@dataclass(frozen=True)
class ExternalWeightsUrlsResponse:
    urls: Dict[str, str] = field(repr=False)
    """Each file of the adapter (relative path) and a signed URL to download it.
    Left out of the repr: anyone with a URL can download until it expires."""
    expires: Optional[datetime] = None
    """When the URLs stop working."""
    sha256: Dict[str, str] = field(default_factory=dict)
    """Each file's hash, to check the download (not on Tinker's response)."""


@dataclass(frozen=True)
class Checkpoint:
    """A saved adapter (`checkpoint_type` `sampler`) or state (`training`), in
    Tinker's shape. `tinker_path` is its `mc://` path."""

    checkpoint_id: str
    checkpoint_type: str
    time: Optional[datetime]
    tinker_path: str
    size_bytes: Optional[int] = None
    public: bool = False
    user_metadata: Optional[Dict[str, str]] = None
    expires_at: Optional[datetime] = None
    base_model: Optional[str] = None


@dataclass(frozen=True)
class CheckpointsListResponse:
    checkpoints: List[Checkpoint]
    cursor: Any = None


@dataclass(frozen=True)
class Cursor:
    """Where a page of a list sits, as on Tinker."""

    offset: int
    limit: int
    total_count: int


@dataclass(frozen=True)
class TrainingRunsResponse:
    """A page of training runs, newest first (`RestClient.list_training_runs`)."""

    training_runs: List["TrainingRun"]
    cursor: Cursor


@dataclass(frozen=True)
class ListSessionsResponse:
    """Session ids, newest first."""

    sessions: List[str]


@dataclass(frozen=True)
class GetSessionResponse:
    """A session's training runs (model ids). Tinker's fields, then ours."""

    training_run_ids: List[str]
    sampler_ids: List[str] = field(default_factory=list)
    user_metadata: Optional[Dict[str, str]] = None
    display_name: Optional[str] = None
    state: Optional[str] = None
    """`open` or `closed`."""
    base_model: Optional[str] = None
    opened_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None


@dataclass(frozen=True)
class SupportedModel:
    """A base model sessions can be opened on, in Tinker's fields.
    `max_context_length` is prompt plus completion, in tokens: the samplers'
    limit (None from a gateway that doesn't report it)."""

    model_name: Optional[str] = None
    max_context_length: Optional[int] = None
    trainable: Optional[bool] = None
    sampleable: Optional[bool] = None


@dataclass(frozen=True)
class GetServerCapabilitiesResponse:
    supported_models: List[SupportedModel]


@dataclass(frozen=True)
class BaseModelPrice:
    """What each token kind of one base model costs, in `BaseModelPrices.unit`.
    Kinds: `prefill`, `prefill_cached`, `sample`, `training`. A price is a
    decimal string as the platform states it; None means that kind isn't billable."""

    model_id: str
    prices: Dict[str, Optional[str]]


@dataclass(frozen=True)
class BaseModelPrices:
    """The base models' prices at `as_of` (not part of Tinker's API)."""

    unit: str
    models: List[BaseModelPrice]
    as_of: Optional[datetime] = None


@dataclass(frozen=True)
class TrainingRun:
    """A model (LoRA) and its newest saves. Tinker's fields, then ours."""

    training_run_id: str
    base_model: str
    model_owner: str = ""
    is_lora: bool = True
    corrupted: bool = False
    lora_rank: Optional[int] = None
    last_request_time: Optional[datetime] = None
    last_checkpoint: Optional["Checkpoint"] = None
    last_sampler_checkpoint: Optional["Checkpoint"] = None
    user_metadata: Optional[Dict[str, str]] = None
    session_id: Optional[str] = None
    state: Optional[str] = None
    """The session's: `open` or `closed`."""


@dataclass(frozen=True)
class ModelData:
    model_name: str
    tokenizer_id: Optional[str] = None
    arch: Optional[str] = None
    tokenizer_revision: Optional[str] = None
    """A branch, tag or commit of the `tokenizer_id` repo; None: its default branch.
    Not part of Tinker's API."""


@dataclass(frozen=True)
class GetInfoResponse:
    model_id: str
    model_data: ModelData
    is_lora: bool = True
    lora_rank: Optional[int] = None
    model_name: Optional[str] = None


# --- conversion to the wire format ------------------------------------------------


def _dtype_of(name: str) -> TensorDtype:
    return "int64" if "int" in name else "float32"


def token_ids(tokens: Any) -> Any:
    """A tokenizer's output as one prompt's ids. `transformers` 5's
    `apply_chat_template(tokenize=True)` returns a `BatchEncoding` (`input_ids`,
    `attention_mask`), where 4 returned the list; with `return_tensors` its ids
    are an array of one row per chat. A batch of one is unwrapped; a batch of
    several is refused, so prompts are never run together into one."""
    if hasattr(tokens, "keys") and "input_ids" in tokens:
        tokens = tokens["input_ids"]
    if hasattr(tokens, "tolist") and not hasattr(tokens, "to_ints"):
        tokens = tokens.tolist()  # numpy array, torch tensor, TensorData
    if isinstance(tokens, list) and tokens and isinstance(tokens[0], (list, tuple)):
        if len(tokens) != 1:
            raise ValueError(
                f"got a batch of {len(tokens)} prompts; pass one prompt at a time"
            )
        tokens = tokens[0]
    return tokens


def is_image(chunk: Any) -> bool:
    """Whether a chunk, ours or Tinker's, is an image."""
    return getattr(chunk, "type", None) == "image"


def _image_length(chunk: Any) -> int:
    if not chunk.expected_tokens or chunk.expected_tokens < 1:
        raise ValueError(
            "an ImageChunk needs expected_tokens, how many tokens the model reads it "
            "as: make it with a client's image_chunk()"
        )
    return int(chunk.expected_tokens)


def to_wire(
    model_input: Any, image_token: Callable[[], int]
) -> Tuple[List[int], List[Dict[str, Any]]]:
    """A prompt's token ids and its images, as the gateway takes them. An image fills
    a run of the model's image placeholder token, one per token it is read as, and
    names that run. `image_token` gives the placeholder, asked only for an image."""
    chunks = getattr(model_input, "chunks", None) or []
    if not any(is_image(chunk) for chunk in chunks):
        return to_ints(model_input), []
    tokens: List[int] = []
    images: List[Dict[str, Any]] = []
    for chunk in chunks:
        if is_image(chunk):
            length = _image_length(chunk)
            images.append(
                {
                    "offset": len(tokens),
                    "length": length,
                    "format": chunk.format,
                    "data": base64.b64encode(chunk.data).decode("ascii"),
                }
            )
            tokens += [image_token()] * length
        else:
            tokens += to_ints(chunk.tokens)
    return tokens, images


def _no_image_token() -> int:
    raise NotSupportedError("this datum has an image: send it with forward_backward()")


def to_ints(model_input: Any) -> List[int]:
    """Tokens of a `ModelInput` (ours or Tinker's), or of a plain list of ints."""
    model_input = token_ids(model_input)
    if hasattr(model_input, "to_ints"):
        return [int(t) for t in model_input.to_ints()]
    return [int(t) for t in model_input]


def to_list(value: Any) -> List[Union[int, float]]:
    """A loss input as a flat list: ours or Tinker's `TensorData`, numpy, torch, or a list."""
    if hasattr(
        value, "tolist"
    ):  # TensorData (ours or Tinker's), numpy array, torch tensor
        out = value.tolist()
    elif hasattr(value, "data"):
        out = list(value.data)
    else:
        out = list(value)
    while out and isinstance(out[0], list):  # flatten nested lists
        out = [x for row in out for x in row]
    # float32 values round-trip through Python as e.g. 0.30000001192092896. Seven
    # significant digits is all float32 holds, and the shorter JSON lets about
    # twice as many tokens fit in each request.
    return [x if isinstance(x, int) else float(f"{x:.7g}") for x in out]


def datum_to_wire(
    datum: Any, image_token: Callable[[], int] = _no_image_token
) -> Dict[str, Any]:
    """The gateway's compact datum: `{"tokens": [...], "inputs": {name: [...]}}`, and
    `images` when it has some. `image_token` is as in `to_wire`."""
    if isinstance(datum, Mapping):  # already a dict, either form
        if "tokens" in datum:
            wire = {
                "tokens": to_ints(datum["tokens"]),
                "inputs": {
                    k: to_list(v) for k, v in datum["inputs"].items() if k != "mask"
                },
            }
            if datum.get("images"):
                wire["images"] = list(datum["images"])
            return wire
        model_input, inputs = datum["model_input"], datum["loss_fn_inputs"]
    else:
        model_input, inputs = datum.model_input, datum.loss_fn_inputs
    try:
        tokens, images = to_wire(model_input, image_token)
    except ValueError as e:
        raise ValueError(
            f"a datum's model_input can't be read as tokens and images: {e}"
        ) from e
    wire = {
        "tokens": tokens,
        "inputs": {
            name: to_list(value) for name, value in inputs.items() if name != "mask"
        },
    }
    if images:
        wire["images"] = images
    return wire
