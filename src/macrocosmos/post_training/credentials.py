"""API keys saved by `macrocosmos auth login`, read by the SDK and the CLI.

One file, `~/.macrocosmos/sdk/credentials.json` (or `MACROCOSMOS_CREDENTIALS_FILE`),
a key per gateway URL, so a key saved for one gateway is never sent to another.
The SDK looks here last: `api_key=`, then `MACROCOSMOS_POST_TRAINING_API_KEY`,
then this file. The key is stored as plain text, readable only by you (0600),
as Tinker and Hugging Face store theirs.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

CREDENTIALS_FILE_ENV = "MACROCOSMOS_CREDENTIALS_FILE"
_VERSION = 1


def credentials_path() -> Path:
    override = os.environ.get(CREDENTIALS_FILE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".macrocosmos" / "sdk" / "credentials.json"


def stored_key(base_url: str) -> Optional[str]:
    """The key saved for `base_url`, or None (no file, no entry, or a file that
    can't be read: the SDK then asks for a key as if none were saved)."""
    entry = _read().get("post_training", {}).get(_url(base_url))
    key = entry.get("api_key") if isinstance(entry, dict) else None
    if not isinstance(key, str):
        return None
    return key.strip() or None


def store_key(base_url: str, api_key: str) -> Path:
    """Save `api_key` for `base_url`, replacing any key saved for it."""
    data = _read()
    keys = data.setdefault("post_training", {})
    keys[_url(base_url)] = {
        "api_key": api_key,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return _write(data)


def forget_key(base_url: str) -> bool:
    """Remove the key saved for `base_url`; False if there was none."""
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
    try:
        data = json.loads(credentials_path().read_text())
    except (OSError, ValueError):
        return {"version": _VERSION}
    return data if isinstance(data, dict) else {"version": _VERSION}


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
