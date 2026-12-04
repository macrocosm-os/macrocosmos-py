"""Shared test helpers (fixtures are in conftest.py)."""

from macrocosmos import post_training
from macrocosmos.post_training import types

MODEL = "Qwen/Qwen3-4B"


def client(gw, **limits) -> post_training.PostTrainingClient:
    """A client talking to the fake gateway `gw`."""
    return post_training.PostTrainingClient(
        api_key="test-key", base_url="http://gw.test", transport=gw.transport, **limits
    )


def datum(n_tokens: int) -> types.Datum:
    """An importance_sampling datum of `n_tokens` tokens."""
    tokens = list(range(1, n_tokens + 1))
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": types.TensorData(tokens, "int64"),
            "logprobs": types.TensorData([-0.5] * n_tokens),
            "advantages": types.TensorData([0.25] * n_tokens),
        },
    )
