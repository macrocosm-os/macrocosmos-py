"""`mc update`: upgrade the macrocosmos package to the newest release on PyPI.

It runs the upgrade itself only where the way it was installed is known and safe
to change: a virtual environment (pip, or uv's pip when the environment has no
pip), a `uv tool` or a `pipx` install. Anywhere else (a uv project, conda, a
source checkout, a system Python) it prints the command to run instead, so it
never rewrites a project's lockfile or a Python it doesn't own.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PACKAGE = "macrocosmos"
PYPI_URL = f"https://pypi.org/pypi/{PACKAGE}/json"


@dataclass(frozen=True)
class Install:
    """How this copy of the package was installed, and how to upgrade it.

    `command` is run by `mc update` (None: it can't be, safely); `advice` is
    what to tell the user instead, or as well."""

    kind: str
    command: Optional[List[str]]
    advice: str


def fetch_releases(url: str = PYPI_URL, timeout: float = 10.0) -> Dict[str, Any]:
    """PyPI's JSON for the package: its releases, by version."""
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - a fixed https URL
        return json.load(resp)


def newest(data: Dict[str, Any], pre: bool) -> Optional[str]:
    """The newest release with files that aren't all yanked; pre-releases only
    with `pre`."""
    from packaging.version import InvalidVersion, Version

    found = []
    for text, files in (data.get("releases") or {}).items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if version.is_prerelease and not pre:
            continue
        if not files or all(f.get("yanked") for f in files):
            continue
        found.append(version)
    return str(max(found)) if found else None


def release(data: Dict[str, Any], wanted: str) -> Optional[str]:
    """`wanted` as PyPI spells it (3.2.0b9 for 3.2.0-beta.9), if it has files
    there; None if it doesn't."""
    from packaging.version import InvalidVersion, Version

    try:
        version = Version(wanted)
    except InvalidVersion:
        return None
    for text, files in (data.get("releases") or {}).items():
        try:
            if Version(text) == version and files:
                return text
        except InvalidVersion:
            continue
    return None


def same(a: str, b: str) -> bool:
    from packaging.version import Version

    return Version(a) == Version(b)


def is_newer(candidate: str, current: str) -> bool:
    from packaging.version import Version

    return Version(candidate) > Version(current)


def is_prerelease(version: str) -> bool:
    from packaging.version import Version

    return Version(version).is_prerelease


def _editable() -> bool:
    """Installed from a source checkout (`pip install -e .`, `uv sync` in this repo)."""
    from importlib import metadata

    try:
        raw = metadata.distribution(PACKAGE).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return False
    try:
        return bool(json.loads(raw or "{}").get("dir_info", {}).get("editable"))
    except ValueError:
        return False


def detect(
    target: str,
    pre: bool,
    *,
    prefix: Optional[Path] = None,
    base_prefix: Optional[Path] = None,
    executable: Optional[str] = None,
    which: Callable[[str], Optional[str]] = shutil.which,
    editable: Optional[bool] = None,
    has_pip: Optional[bool] = None,
    newest: bool = True,
) -> Install:
    """How to upgrade this install to `target` (`newest`: the newest release,
    not a version asked for). The keyword arguments default to this
    interpreter's own (tests pass their own)."""
    prefix = Path(sys.prefix if prefix is None else prefix)
    base_prefix = Path(sys.base_prefix if base_prefix is None else base_prefix)
    executable = executable or sys.executable
    pin = f"{PACKAGE}=={target}"

    if _editable() if editable is None else editable:
        return Install(
            "source",
            None,
            "installed from a source checkout: update it with git (git pull), not mc update",
        )
    if any(part.startswith("archive-v") for part in prefix.parts):
        # A uvx run: a cached environment uv treats as read-only, never changed here.
        return Install(
            "uvx",
            None,
            f'uvx runs a cached copy: use uvx --from "{PACKAGE}@latest" mc'
            + (" --prerelease allow" if pre else "")
            + f', or uvx --from "{pin}" mc',
        )
    if (prefix / "uv-receipt.toml").exists():
        # `upgrade` keeps how the tool was installed (its --with packages, its
        # version range); a given version has to be installed over it.
        command = (
            ["uv", "tool", "upgrade", PACKAGE]
            + (["--prerelease", "allow"] if pre else [])
            if newest
            else ["uv", "tool", "install", "--reinstall", pin]
        )
        return Install("uv tool", command if which("uv") else None, " ".join(command))
    if (prefix / "pipx_metadata.json").exists():
        command = (
            ["pipx", "upgrade", PACKAGE] + (["--pip-args=--pre"] if pre else [])
            if newest
            else ["pipx", "install", "--force", pin]
        )
        return Install("pipx", command if which("pipx") else None, " ".join(command))
    if (prefix / "conda-meta").exists():
        return Install(
            "conda",
            None,
            f'in this conda environment: python -m pip install -U "{pin}"',
        )
    if prefix == base_prefix:
        return Install(
            "system",
            None,
            "not in a virtual environment, so mc update leaves this Python alone: "
            f'python -m pip install --user -U "{pin}", or use a virtual environment',
        )
    for parent in (prefix.parent, prefix.parent.parent):
        if (parent / "uv.lock").exists():
            return Install(
                "uv project",
                None,
                f'in a uv project ({parent}): uv add "{pin}"'
                + (" --prerelease allow" if pre else "")
                + ", so its lockfile records the version",
            )
    if has_pip is None:
        has_pip = (
            subprocess.run(
                [executable, "-m", "pip", "--version"], capture_output=True
            ).returncode
            == 0
        )
    if has_pip:
        command = [executable, "-m", "pip", "install", "-U", pin]
        return Install("pip", command, " ".join(command))
    if which("uv"):
        command = ["uv", "pip", "install", "--python", executable, "-U", pin]
        return Install("uv pip", command, " ".join(command))
    return Install(
        "venv without pip",
        None,
        f'this environment has no pip: install it, then python -m pip install -U "{pin}"',
    )


def run(command: List[str], quiet: bool) -> int:
    """Run the upgrade. With `quiet` (--json), its output goes to stderr, so
    stdout stays JSON."""
    if quiet:
        done = subprocess.run(command, stdout=sys.stderr, stderr=sys.stderr)
    else:
        done = subprocess.run(command)
    return done.returncode


def installed_version(executable: Optional[str] = None) -> Optional[str]:
    """The version this environment has now, read by a new process (this one
    still has the old version loaded); None if it can't be read."""
    done = subprocess.run(
        [
            executable or sys.executable,
            "-c",
            f"import importlib.metadata as m; print(m.version({PACKAGE!r}))",
        ],
        capture_output=True,
        text=True,
    )
    return done.stdout.strip() or None if done.returncode == 0 else None


def wants_pre(current: str, asked: bool) -> bool:
    """Pre-releases when asked, or when this copy already is one (a beta tester
    gets the next beta, or the release that follows it)."""
    return asked or is_prerelease(current)
