"""Fail unless VERSION is new on PyPI and higher than every release there.

PyPI refuses a re-upload only at the upload step, after the build, and it
accepts a version lower than the latest (3.0.9 after 3.1.0). This stops both
before anything is built.

    python .github/scripts/check_pypi_version.py 3.2.0
"""

import json
import sys
import urllib.request

from packaging.version import InvalidVersion, Version

PROJECT_URL = "https://pypi.org/pypi/macrocosmos/json"


def main(raw: str) -> None:
    new = Version(raw)
    with urllib.request.urlopen(PROJECT_URL, timeout=30) as response:
        releases = json.load(response)["releases"]
    released = set()
    for name in releases:
        try:
            released.add(Version(name))
        except InvalidVersion:  # an old, non-PEP 440 release: not comparable
            continue
    if new in released:
        sys.exit(f"{new} is already on PyPI; bump the version in pyproject.toml")
    latest = max(released)
    if new <= latest:
        sys.exit(f"{new} isn't higher than the latest release on PyPI, {latest}")
    print(f"{new} is new on PyPI (latest is {latest})")


if __name__ == "__main__":
    main(sys.argv[1])
