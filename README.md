# Macrocosmos Python SDK

The official Python SDK for [Macrocosmos](https://www.macrocosmos.ai/) post-training. Fine-tune LoRA adapters with supervised learning or reinforcement learning on Macrocosmos GPUs. The API is [Tinker's](https://tinker-docs.thinkingmachines.ai/) (checked against Tinker 0.41), so code written for Tinker ports with two changes.

Post-training is in beta (`3.2.0b2`); until 3.2.0 is released, install it as a pre-release. Product documentation is at [docs.macrocosmos.ai](https://docs.macrocosmos.ai).

# Installation

## Using `pip`
```bash
pip install --pre "macrocosmos[post-training]"   # Python 3.9+
```

## Using `uv`
```bash
uv add --prerelease=allow "macrocosmos[post-training]"
```

Then set your API key, from your Macrocosmos organization:

```bash
export MACROCOSMOS_POST_TRAINING_API_KEY=...
```

You can also pass it as `mc.PostTrainingClient(api_key=...)`. The client talks to the Macrocosmos gateway; set `MACROCOSMOS_POST_TRAINING_BASE_URL` (or pass `base_url=`) to use another one.

# Quickstart: an RL loop

Sample from the adapter, score each sample, train toward the better ones, repeat:

```python
import macrocosmos as mc
from macrocosmos.post_training import types
from macrocosmos.post_training.utils import contains, render_prompt, score

# Leaving the block releases the GPUs, even on an error or Ctrl-C.
with mc.PostTrainingClient() as client:
    training_client = client.create_lora_training_client(
        base_model="Qwen/Qwen3-8B", rank=32
    ).result()
    tokenizer = training_client.get_tokenizer()
    prompt = render_prompt(tokenizer, "What is 7 * 6? Answer with a number only.")

    for step in range(10):
        sampler = training_client.save_weights_and_get_sampling_client().result()
        result = sampler.sample(prompt, num_samples=8).result()
        data, rewards = score(prompt, result, contains("42", tokenizer))

        training_client.forward_backward(data, loss_fn="importance_sampling")
        training_client.optim_step(types.AdamParams(learning_rate=4e-5)).result()
```

`score` gives each sample a reward and an advantage (its reward minus the group's mean), as `importance_sampling` expects. For a reward of your own, build the `types.Datum`s directly, as [`examples/post_training_rl.py`](examples/post_training_rl.py) does.

# Examples

| Example | What it shows |
|---|---|
| [`examples/post_training_rl.py`](examples/post_training_rl.py) | Live RL demo: teaches a model to answer two-digit multiplication with the bare number. Each step samples several answers per question, rewards the better ones and trains toward them with `importance_sampling`; the mean reward climbs as it learns. |
| [`examples/post_training_loop.py`](examples/post_training_loop.py) | A complete RL loop (sample, score, train, repeat) with every setting in one `Config` dataclass. |
| [`examples/post_training_demo.py`](examples/post_training_demo.py) | Supervised fine-tuning: teaches a model three made-up facts, then saves, samples and downloads the adapter. |

Each example's settings can be overridden from the command line: `python examples/post_training_loop.py group_size=16 max_steps=20`.

# How it works

A session takes three settings from you: the base model, the LoRA rank (`rank=`) and the longest completion you'll sample (`max_output_tokens=`). How many GPUs serve it is up to the platform.

Every call returns a future, as on Tinker: `.result()` waits for it, `await` and `.coroutine()` do the same from async code. As on Tinker, `sample()` returns at once and runs on the client's own event loop, so awaiting samples never blocks yours, up to 2000 per sampler are in flight at once, and cancelling an awaited sample stops it. A request the gateway turns away (429, 503) is sent again, up to 4 times, and a sample that fails on the platform's side (a sampler restarting) is sampled again, up to 3 times; `RequestFailedError.retryable` tells you which kind a failure was.

If your organization runs out of credit, work already sent finishes, and new work pauses instead of failing, as on Tinker: the client sends it again every 10 seconds and logs once a minute, so the run carries on as soon as credit is added. After an hour (the gateway sets the limit) it raises `BillingError`. Opening a session without credit fails at once, and so does a refusal credit can't clear, such as a billing hold pending review. A cancelled sample is never sent after credit is added.

As on Tinker, training data goes out in requests of up to 5 MiB (bigger batches are split for you), with up to 50 MiB of a session's data queued at once; past that, `forward_backward` waits for earlier requests to finish. The gateway sets both limits, and the client reads them on first use. Override them with `mc.PostTrainingClient(max_request_bytes=..., max_inflight_bytes=...)` or `MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES` / `MACROCOSMOS_POST_TRAINING_MAX_INFLIGHT_BYTES` (`0` turns off the in-flight limit).

# Migrating from Tinker

Tinker scripts refer to `tinker.ServiceClient`, `tinker.types.Datum` and so on throughout. To keep all of those lines as they are:

1. Change the import: `import tinker` becomes `from macrocosmos import post_training as tinker`. Every name the script uses exists there; `tinker.ServiceClient` is `mc.PostTrainingClient` under Tinker's name.
2. Put the training loop inside `with tinker.ServiceClient() as service_client:`. A session reserves GPUs for you while it's open, and leaving the block releases them.

For libraries that import `tinker` themselves, such as Tinker's cookbook, call `mc.post_training.compat.install()` before importing them.

Differences from Tinker:

| | Tinker | Macrocosmos |
|---|---|---|
| Sessions | Created and released for you | Opened by `create_lora_training_client`, closed when the `with` block ends |
| GPUs | Managed for you | Managed for you |
| Saved weights | `tinker://` paths | `mc://` paths |
| Sampling after a save | Samples the adapter just saved | The same; `SampleResponse.policy_version` says which save answered |
| Sampling a saved path | Any saved sampler path | Unnamed saves (`mc://…/adapters/rollout-N`) from this client's open training sessions; `save_weights_and_get_sampling_client` always saves unnamed |
| Models per session | Many | One; each training client opens its own session |
| Loss functions | `cross_entropy`, `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo`, `stable_reinforce`, custom | `cross_entropy`, `importance_sampling`, `ppo`, `cispo`; not yet `dro`, `gspo`, `stable_reinforce` or custom |
| Optimizer | Adam, Dimuon | Adam; another raises `NotSupportedError` |
| Checkpoints | `save_state`, `load_state(_with_optimizer)`, `create_training_client_from_state(_with_optimizer)` | The same. A state is `mc://{model_id}/states/{name}`; the trainer also keeps `mc://{model_id}/latest` after every step and at close, so a stopped run resumes without a save. Loading needs the same base model and LoRA rank; `list_checkpoints` lists adapters only. A name already used is replaced (Tinker's `overwrite=True`; an explicit `overwrite=False` raises `NotSupportedError`). `ttl_seconds` isn't applied: adapters are kept 7 days, so a TTL up to that is accepted and a longer one raises `NotSupportedError`; states are kept until the model is deleted, so any TTL is accepted. `user_metadata` on saves isn't supported |
| Inputs | Text, images | Text |
| Downloading weights | `save_weights_external`, then `RestClient.get_external_weights_urls` (sampler weights can't be downloaded) | The same calls, for any saved adapter, plus `RestClient.list_checkpoints(model_id)` and `post_training.download(path, output_dir)`, which checks each file's sha256. Adapters are kept for 7 days |
| `forward`, `forward_backward_custom`, `compute_logprobs`, prompt logprobs, `get_server_capabilities`, custom losses, `copy_weights`, sampler handles, console URLs, `retry_config`, and the rest of the REST client (deleting, TTLs, projects, billing, search) | Supported | Not supported yet: each raises `NotSupportedError` naming what's missing |

Tinker's types (`Datum`, `ModelInput`, `TensorData`, `AdamParams`, `SamplingParams`) and its error names are available under the same names, and the clients also accept Tinker's own objects, numpy arrays and torch tensors.
