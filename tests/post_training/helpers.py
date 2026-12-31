"""Shared test helpers (fixtures are in conftest.py)."""

import json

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


def write_adapter(folder, **config) -> bytes:
    """A small PEFT adapter in `folder`, its config as Tinker writes one (no base
    model named), with `config`'s fields; returns its weights file."""
    shape = {"lora_A": [8, 4], "lora_B": [4, 8]}
    header = {
        f"base_model.model.model.layers.0.self_attn.q_proj.{half}.weight": {
            "dtype": "F32",
            "shape": shape[half],
            "data_offsets": [128 * i, 128 * (i + 1)],
        }
        for i, half in enumerate(shape)
    }
    text = json.dumps(header).encode()
    weights = len(text).to_bytes(8, "little") + text + bytes(range(256))
    config = {
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 32,
        "base_model_name_or_path": None,
        **config,
    }
    (folder / "adapter_config.json").write_text(json.dumps(config))
    (folder / "adapter_model.safetensors").write_bytes(weights)
    return weights
