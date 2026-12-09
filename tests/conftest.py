import pytest


@pytest.fixture(autouse=True)
def no_saved_keys(tmp_path, monkeypatch):
    """Every test sees its own empty credentials file, never the developer's
    (`macrocosmos auth login` saves keys the SDK then uses)."""
    monkeypatch.setenv(
        "MACROCOSMOS_CREDENTIALS_FILE", str(tmp_path / "credentials.json")
    )
