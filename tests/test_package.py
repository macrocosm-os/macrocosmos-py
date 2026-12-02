"""The installed package imports and reports the version in pyproject.toml."""

import re
from pathlib import Path

import macrocosmos

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_the_package_imports_with_its_clients():
    for name in ("GravityClient", "BillingClient", "Sn13Client", "LoggerClient"):
        assert hasattr(macrocosmos, name), name


def test_version_matches_pyproject():
    match = re.search(r'^version = "([^"]+)"', PYPROJECT.read_text(), re.M)
    assert match, "no version in pyproject.toml"
    assert macrocosmos.__version__ == match.group(1)
