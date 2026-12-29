"""Upload a LoRA adapter trained elsewhere, to start training sessions from it."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Tuple, Union
from urllib.parse import quote

from .errors import PostTrainingError
from .service_client import PostTrainingClient

CONFIG_FILE = "adapter_config.json"
WEIGHTS_FILE = "adapter_model.safetensors"
_MAX_HEADER_BYTES = 1 << 20  # the gateway's own limit


def upload(
    adapter_dir: Union[str, Path],
    base_model: Optional[str] = None,
    *,
    client: Optional[PostTrainingClient] = None,
) -> str:
    """Upload the PEFT LoRA adapter in `adapter_dir` and return its path
    (`mc://uploads/...`), kept for 7 days. `create_training_client_from_state(path)`
    starts a session from it, and `load_state(path)` loads it into one.

    `adapter_dir` holds `adapter_config.json` and `adapter_model.safetensors`, as
    `download`, Tinker's `weights.download` and PEFT's `save_pretrained` write them.
    `base_model` is the model it was trained on; if not given, the one its config
    names (Tinker's names none). `client` is a `PostTrainingClient`; one is made from
    the environment if not given.
    """
    folder = Path(adapter_dir)
    for name in (CONFIG_FILE, WEIGHTS_FILE):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder} has no {name}: not a PEFT adapter")
    config = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{folder / CONFIG_FILE} is not a JSON object")
    base_model = base_model or config.get("base_model_name_or_path")
    if not base_model:
        raise ValueError(
            f"{folder / CONFIG_FILE} doesn't name the base model the adapter was "
            "trained on: pass base_model= (--base-model from `mc`)"
        )
    own = client is None
    client = client or PostTrainingClient()
    try:
        with open(folder / WEIGHTS_FILE, "rb") as weights:
            header, sha256 = _describe(weights)
            body: Dict[str, Any] = {
                "base_model": base_model,
                "adapter_config": config,
                "header": header,
                "sha256": sha256,
            }
            gw = client._gw
            # Sent again after a lost reply, it starts another upload; the first
            # one's URL is never used.
            put = gw.request("POST", "/adapters", body, pause_on_billing=False)
            gw.put_file(put["url"], put["headers"], weights)
        done = f"/adapters/{quote(put['upload_id'], safe='')}/finish"
        return gw.request("POST", done, body)["path"]
    finally:
        if own:
            client.close()


def _describe(weights: BinaryIO) -> Tuple[str, str]:
    """A safetensors file's header, as it is in the file, and the file's sha256."""
    start = weights.read(8)
    size = int.from_bytes(start, "little")
    if len(start) < 8 or not 2 <= size <= _MAX_HEADER_BYTES:
        raise PostTrainingError(f"{WEIGHTS_FILE} is not a LoRA adapter's safetensors")
    raw = weights.read(size)
    digest = hashlib.sha256(start + raw)
    for chunk in iter(lambda: weights.read(1 << 20), b""):
        digest.update(chunk)
    try:
        return raw.decode("utf-8"), digest.hexdigest()
    except UnicodeDecodeError:
        raise PostTrainingError(f"{WEIGHTS_FILE} is not a safetensors file") from None
