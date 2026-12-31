"""Upload a LoRA adapter trained elsewhere, to start training sessions from it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple, Union
from urllib.parse import quote

from .errors import APIStatusError, NotSupportedError, PostTrainingError
from .service_client import PostTrainingClient

CONFIG_FILE = "adapter_config.json"
_MAX_HEADER_BYTES = 1 << 20  # the gateway's own limit


def upload(
    adapter_dir: Union[str, Path, None] = None,
    base_model: Optional[str] = None,
    *,
    weights: Union[str, Path, None] = None,
    config: Union[str, Path, None] = None,
    client: Optional[PostTrainingClient] = None,
) -> str:
    """Upload a PEFT LoRA adapter and return its path (`mc://uploads/...`), kept for 7
    days. `create_training_client_from_state(path)` starts a session from it, and
    `load_state(path)` loads it into one.

    Give either `adapter_dir`, a folder with that one adapter in it, as `download`,
    Tinker's `weights.download` and PEFT's `save_pretrained` write it; or `weights` and
    `config`, its `.safetensors` file and its adapter config, whatever their names.
    `base_model` is the model it was trained on; if not given, the one its config
    names (Tinker's names none). `client` is a `PostTrainingClient`; one is made from
    the environment if not given.
    """
    weights_file, config_file = adapter_files(adapter_dir, weights, config)
    settings = json.loads(config_file.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError(f"{config_file} is not a JSON object")
    base_model = base_model or settings.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(
            f"{config_file} doesn't name the base model the adapter was "
            "trained on: pass base_model= (--base-model from `mc`)"
        )
    own = client is None
    client = client or PostTrainingClient()
    try:
        with open(weights_file, "rb") as file:
            header, sha256 = _describe(file)
            body: Dict[str, Any] = {
                "base_model": base_model,
                "adapter_config": settings,
                "header": header,
                "sha256": sha256,
            }
            gw = client._gw
            # Sent again after a lost reply, it starts another upload; the first
            # one's URL is never used.
            try:
                put = gw.request("POST", "/adapters", body, pause_on_billing=False)
            except APIStatusError as e:
                if e.status_code in (404, 405):  # a gateway from before uploads
                    raise NotSupportedError(
                        "this gateway can't take uploaded adapters yet"
                    ) from e
                raise
            gw.put_file(put["url"], put["headers"], file)
        done = f"/adapters/{quote(put['upload_id'], safe='')}/finish"
        return gw.request("POST", done, body)["path"]
    finally:
        if own:
            client.close()


def adapter_files(
    adapter_dir: Union[str, Path, None] = None,
    weights: Union[str, Path, None] = None,
    config: Union[str, Path, None] = None,
) -> Tuple[Path, Path]:
    """The weights file and config `upload` sends: the only ones in `adapter_dir`, or
    the two given. Never a guess between several."""
    if adapter_dir is None:
        if weights is None or config is None:
            raise ValueError("give the adapter's folder, or both weights= and config=")
        for path in (Path(weights), Path(config)):
            if not path.is_file():
                raise FileNotFoundError(f"{path} is not a file")
        return Path(weights), Path(config)
    if weights is not None or config is not None:
        raise ValueError("give the adapter's folder, or weights= and config=, not both")
    folder = Path(adapter_dir)
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a folder")
    # Hidden files too are left out: macOS writes a `._` copy of each file on some disks.
    files = sorted(
        p for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    return (
        _only(folder, ".safetensors file", [p for p in files if _is_weights(p)]),
        _only(folder, "adapter config", [p for p in files if _is_config(p)]),
    )


def _is_weights(path: Path) -> bool:
    return path.suffix == ".safetensors"


def _is_config(path: Path) -> bool:
    """Whether it is an adapter's config, not a tokenizer's or another JSON file."""
    return path.name == CONFIG_FILE or (
        path.suffix == ".json" and b'"peft_type"' in path.read_bytes()
    )


def _only(folder: Path, what: str, found: List[Path]) -> Path:
    if not found:
        raise FileNotFoundError(f"{folder} has no {what}: not a PEFT adapter")
    if len(found) > 1:
        names = ", ".join(p.name for p in found)
        raise ValueError(
            f"{folder} has more than one {what} ({names}): give the two files of the "
            "adapter you want with weights= and config= (--weights and --config "
            "from `mc`)"
        )
    return found[0]


def _describe(weights: BinaryIO) -> Tuple[str, str]:
    """A safetensors file's header, as it is in the file, and the file's sha256."""
    start = weights.read(8)
    size = int.from_bytes(start, "little")
    if len(start) < 8 or not 2 <= size <= _MAX_HEADER_BYTES:
        raise PostTrainingError(f"{weights.name} is not a LoRA adapter's safetensors")
    raw = weights.read(size)
    digest = hashlib.sha256(start + raw)
    for chunk in iter(lambda: weights.read(1 << 20), b""):
        digest.update(chunk)
    try:
        return raw.decode("utf-8"), digest.hexdigest()
    except UnicodeDecodeError:
        raise PostTrainingError(f"{weights.name} is not a safetensors file") from None
