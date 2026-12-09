"""How the CLI reaches the gateway: one place, so tests can point it elsewhere."""

from __future__ import annotations

from typing import Any, Optional

APP_NAME = "macrocosmos-cli"  # sent as x-source, so the gateway can tell CLI traffic


def make_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> Any:
    """A `PostTrainingClient`: the key from `api_key`, else the environment, else
    the one `macrocosmos auth login` saved for this gateway."""
    from macrocosmos.post_training import PostTrainingClient

    return PostTrainingClient(api_key=api_key, base_url=base_url, app_name=APP_NAME)
