"""Official Python SDK for Macrocosmos"""

__package_name__ = "macrocosmos-py-sdk"

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("macrocosmos")
except PackageNotFoundError:
    __version__ = "unknown"

# Import clients from separate files
from .gravity_client import AsyncGravityClient, GravityClient
from .billing_client import BillingClient, AsyncBillingClient
from .sn13_client import Sn13Client, AsyncSn13Client
from .logger_client import LoggerClient, AsyncLoggerClient

__all__ = [
    "__package_name__",
    "GravityClient",
    "AsyncGravityClient",
    "BillingClient",
    "AsyncBillingClient",
    "Sn13Client",
    "AsyncSn13Client",
    "LoggerClient",
    "AsyncLoggerClient",
    "PostTrainingClient",
]


def __getattr__(name: str):
    # Post-training loads on first use, so `import macrocosmos` stays quick for
    # the other clients.
    if name in ("PostTrainingClient", "post_training"):
        import importlib

        module = importlib.import_module(".post_training", __name__)
        return module if name == "post_training" else module.PostTrainingClient
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | {"PostTrainingClient", "post_training"})
