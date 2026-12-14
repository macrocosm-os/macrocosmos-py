"""Download a saved adapter's files, as Tinker's cookbook does with `weights.download`."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

from .errors import PostTrainingError
from .service_client import PostTrainingClient

# The files of a saved adapter (a PEFT LoRA directory): nothing else is written.
ADAPTER_FILES = frozenset({"adapter_config.json", "adapter_model.safetensors"})


def download(
    path: str, output_dir: str, *, client: Optional[PostTrainingClient] = None
) -> str:
    """Download the adapter saved at `path` (an `mc://` path) into `output_dir`.

    Writes its PEFT files (`adapter_config.json`, `adapter_model.safetensors`),
    each checked against the sha256 the gateway reports before anything is
    written. Returns `output_dir`. `client` is a `PostTrainingClient`; one is made
    from the environment if not given.
    """
    download_files(path, output_dir, client=client)
    return str(output_dir)


def download_files(
    path: str,
    output_dir: str,
    *,
    client: Optional[PostTrainingClient] = None,
    overwrite: bool = True,
) -> Dict[str, int]:
    """`download`, returning each file it wrote and its size: only the adapter's
    own files, never others already in `output_dir`. With `overwrite=False`, a
    file that already exists (even one written meanwhile by another process)
    raises FileExistsError, and nothing of it is replaced."""
    own = client is None
    client = client or PostTrainingClient()
    try:
        response = client.create_rest_client().get_external_weights_urls(path).result()
        files: Dict[str, bytes] = {}
        for name, url in response.urls.items():
            if name not in ADAPTER_FILES:  # so never a path, ".." or a .pth
                raise PostTrainingError(f"refusing to write a file named {name!r}")
            files[name] = client._gw.fetch(url)
    finally:
        if own:
            client.close()

    for name, data in files.items():
        expected = response.sha256.get(name)
        if not expected:
            raise PostTrainingError(f"{path}: the gateway gave no sha256 for {name}")
        if hashlib.sha256(data).hexdigest() != expected:
            raise PostTrainingError(f"{path}: {name} doesn't match its sha256")
    missing = set(response.sha256) - set(files)
    if missing:
        raise PostTrainingError(
            f"{path}: no download URL for {', '.join(sorted(missing))}"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        # A fresh file of our own (created exclusively: never another download's,
        # never through a symlink), then committed under its name.
        fd, part = tempfile.mkstemp(dir=str(out), prefix=f".{name}.", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            if overwrite:
                os.replace(part, out / name)
            else:
                _commit_new(part, out / name)
        finally:
            if os.path.exists(part):
                os.unlink(part)
    return {name: len(data) for name, data in sorted(files.items())}


def _commit_new(part: str, final: Path) -> None:
    """Put `part` at `final` only if nothing is there, even if another process
    writes it meanwhile: a hard link refuses an existing name; where links aren't
    supported (exFAT), `final` is created exclusively and filled from `part`."""
    try:
        os.link(part, final)
        return
    except FileExistsError:
        raise
    except OSError:
        pass
    fd = os.open(final, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(fd, "wb") as dst, open(part, "rb") as src:
            shutil.copyfileobj(src, dst)
    except BaseException:
        os.unlink(final)  # ours, half written: a retry starts clean
        raise
