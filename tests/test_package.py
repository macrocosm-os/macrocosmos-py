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


def test_post_training_needs_no_extra():
    """`pip install macrocosmos` brings everything post-training imports."""
    import re
    from importlib.metadata import requires

    base = {
        re.match(r"[A-Za-z0-9_.-]+", r).group(0).lower()
        for r in requires("macrocosmos") or []
        if "extra ==" not in r
    }
    assert {"httpx", "transformers", "jinja2"} <= base
