"""How the CLI reaches the gateway: one place, so tests can point it elsewhere."""

from __future__ import annotations

from typing import Any, Optional

APP_NAME = "macrocosmos-cli"  # sent as x-source, so the gateway can tell CLI traffic


def make_client(base_url: Optional[str] = None, api_key: Optional[str] = None) -> Any:
    """A `PostTrainingClient`: the key from `api_key`, else the environment, else
    the one `mc auth login` saved for this gateway."""
    from macrocosmos.post_training import PostTrainingClient

    return PostTrainingClient(api_key=api_key, base_url=base_url, app_name=APP_NAME)


# Liquid Compute's public API behind each Macrocosmos gateway. `mc auth whoami`
# asks it who a key belongs to, as the gateway itself does on every request, so
# the key goes nowhere it doesn't already. Only these hosts: never one taken
# from the user's input.
LC_FOR_GATEWAY = {
    "https://iota-post-training-gateway.api.macrocosmos.ai": (
        "https://liquid-compute.api.macrocosmos.ai"
    ),
    "https://iota-post-training-gateway-staging.api.macrocosmos.ai": (
        "https://liquid-compute-staging.api.macrocosmos.ai"
    ),
}


def lc_get(lc_url: str, path: str, api_key: str) -> Any:
    """`GET` a Liquid Compute route with the key; the `httpx.Response`."""
    import httpx

    with httpx.Client(timeout=15.0) as http:
        return http.get(
            lc_url + path, headers={"x-api-key": api_key, "x-source": APP_NAME}
        )
