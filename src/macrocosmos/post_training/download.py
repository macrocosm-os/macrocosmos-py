"""Download a saved adapter's files, as Tinker's cookbook does with `weights.download`."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

from .errors import PostTrainingError
from .service_client import PostTrainingClient

logger = logging.getLogger(__name__)

# The files of a saved adapter (a PEFT LoRA directory): nothing else is written.
ADAPTER_FILES = frozenset({"adapter_config.json", "adapter_model.safetensors"})


def download(
    path: str, output_dir: str, *, client: Optional[PostTrainingClient] = None
) -> str:
    """Download the adapter saved at `path` (an `mc://` path) into `output_dir`.

    Writes its PEFT files (`adapter_config.json`, `adapter_model.safetensors`),
    each streamed to a temporary file and checked against the sha256 the gateway
    reports; they take their names only once all of them match. Returns `output_dir`. `client` is a `PostTrainingClient`; one is made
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
    out = Path(output_dir)
    parts: Dict[str, str] = {}  # name -> its verified download, not yet committed
    created = False  # the output directory, by this call: removed again on a failure
    done = False
    try:
        response = client.create_rest_client().get_external_weights_urls(path).result()
        unknown = sorted(set(response.urls) - ADAPTER_FILES)
        if unknown:  # a file a newer gateway adds: not this version's to write
            logger.warning("%s: skipping files it doesn't know: %s", path, unknown)
        names = sorted(set(response.urls) & ADAPTER_FILES)
        missing = ADAPTER_FILES - set(names)
        if missing:
            raise PostTrainingError(
                f"{path}: no download URL for {', '.join(sorted(missing))}"
            )
        for name in names:
            if not response.sha256.get(name):
                raise PostTrainingError(
                    f"{path}: the gateway gave no sha256 for {name}"
                )
        created = not out.exists()
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            expected = response.sha256[name]
            # Streamed to a fresh file of our own (created exclusively: never
            # another download's, never through a symlink), never held in memory.
            fd, part = tempfile.mkstemp(
                dir=str(out), prefix=f".{name}.", suffix=".part"
            )
            parts[name] = part
            with os.fdopen(fd, "wb") as f:
                digest = client._gw.fetch_into(response.urls[name], f)
            if digest != expected:
                raise PostTrainingError(f"{path}: {name} doesn't match its sha256")
        sizes = {name: os.path.getsize(part) for name, part in parts.items()}
        # Every file checked: only now do they take their names.
        for name, part in parts.items():
            if overwrite:
                os.replace(part, out / name)
            else:
                _commit_new(part, out / name)
        done = True
        return sizes
    finally:
        for part in parts.values():
            if os.path.exists(part):
                os.unlink(part)
        if created and not done:
            try:
                out.rmdir()  # only if empty: nothing of ours is left in it
            except OSError:
                pass
        if own:
            client.close()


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
