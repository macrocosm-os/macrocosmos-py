"""API keys saved by `mc auth login`, read by the SDK and the CLI.

One file, `~/.macrocosmos/sdk/credentials.json` (or `MACROCOSMOS_CREDENTIALS_FILE`),
a key per gateway URL, so a key saved for one gateway is never sent to another.
The SDK looks here last: `api_key=`, then `MACROCOSMOS_POST_TRAINING_API_KEY`,
then this file. The key is stored as plain text, readable only by you (0600),
as Tinker and Hugging Face store theirs. On Windows, file modes don't restrict
access: keep the file in your own profile (the default), not a shared directory.

Changes (save, remove) hold a lock on the file for the whole read, change and
replace, so two processes can't undo each other; a file that exists but can't
be read is an error then, never taken as empty.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

CREDENTIALS_FILE_ENV = "MACROCOSMOS_CREDENTIALS_FILE"
_VERSION = 1


class CredentialsFileError(Exception):
    """The credentials file exists but can't be read or written."""


class KeyAlreadySaved(Exception):
    """A key is saved for this gateway, and replacing it wasn't asked for."""


def credentials_path() -> Path:
    override = os.environ.get(CREDENTIALS_FILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".macrocosmos" / "sdk" / "credentials.json"


def stored_key(base_url: str) -> Optional[str]:
    """The key saved for `base_url`, or None (no file, no entry, or a file that
    can't be read: the SDK then asks for a key as if none were saved)."""
    try:
        data = _read()
    except CredentialsFileError:
        return None
    entry = data.get("post_training", {}).get(_url(base_url))
    key = entry.get("api_key") if isinstance(entry, dict) else None
    if not isinstance(key, str):
        return None
    return key.strip() or None


def store_key(base_url: str, api_key: str, *, replace: bool = True) -> Path:
    """Save `api_key` for `base_url`. With `replace=False`, a key already saved
    for it (even one another process saved a moment ago) raises KeyAlreadySaved."""
    with _locked():
        data = _read()
        keys = data.setdefault("post_training", {})
        if not replace and _url(base_url) in keys:
            raise KeyAlreadySaved(base_url)
        keys[_url(base_url)] = {
            "api_key": api_key,
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return _write(data)


def forget_key(base_url: str) -> bool:
    """Remove the key saved for `base_url`; False if there was none."""
    with _locked():
        data = _read()
        keys = data.get("post_training", {})
        if _url(base_url) not in keys:
            return False
        del keys[_url(base_url)]
        _write(data)
        return True


def _url(base_url: str) -> str:
    return base_url.strip().rstrip("/")


def _read() -> Dict[str, Any]:
    """The file's contents; a missing file is empty, one that can't be read raises."""
    path = credentials_path()
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {"version": _VERSION}
    except (OSError, ValueError) as e:
        raise CredentialsFileError(
            f"can't read {path} ({type(e).__name__}); fix or remove it"
        ) from None
    if not isinstance(data, dict) or not isinstance(
        data.get("post_training", {}), dict
    ):
        raise CredentialsFileError(f"{path} isn't a credentials file; fix or remove it")
    return data


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """An exclusive lock on the credentials file, across processes."""
    path = credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = path.with_name(path.name + ".lock")
    with open(lock, "a") as f:
        if os.name == "nt":  # pragma: no cover - Windows
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":  # pragma: no cover - Windows
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _write(data: Dict[str, Any]) -> Path:
    path = credentials_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    data["version"] = _VERSION
    # Written whole to a temp file in the same directory, then renamed over the
    # old one: a crash leaves the old file or the new one, never half of each.
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".credentials-")
    try:
        os.chmod(tmp, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path
