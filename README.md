<picture>
  <source srcset="https://raw.githubusercontent.com/macrocosm-os/macrocosmos-py/readme-post-training/docs/macrocosmos-white.png" media="(prefers-color-scheme: dark)">
  <source srcset="https://raw.githubusercontent.com/macrocosm-os/macrocosmos-py/readme-post-training/docs/macrocosmos-black.png" media="(prefers-color-scheme: light)">
  <img alt="Macrocosmos" src="https://raw.githubusercontent.com/macrocosm-os/macrocosmos-py/readme-post-training/docs/macrocosmos-black.png">
</picture>

<div align="center">
  
# Macrocosmos Post-Training

[![Discord Chat](https://img.shields.io/discord/1238450997848707082?logo=discord&logoColor=white&color=5865F2)](https://discord.gg/RgkDMZQfB)
[![Docs](https://img.shields.io/badge/Docs-8A2BE2)](https://docs.macrocosmos.ai/)

</div>

**A Tinker-style training SDK with Macrocosmos handled infrastructure.**

The `macrocosmos` SDK and `mc` cli are for LoRA fine-tuning and reinforcement learning of open-weight models on Macrocosmos handled infrastructure. We meet developers where they are, minimizing the changes needed to your current workflows. 

## Installation 

```bash
pip install macrocosmos
```

Python 3.10+. In a uv project: `uv add macrocosmos`.

**Documentation:** [docs.macrocosmos.ai](https://docs.macrocosmos.ai/)

- **Train on examples or on rewards.** Supervised fine-tuning with `cross_entropy`. Reinforcement learning with `importance_sampling`, `ppo` or `cispo`, scored by reward functions you write in plain Python.
- **Bring your Tinker code.** Tinker's client, method and type names for training, sampling and saving, checked against Tinker 0.43. Porting a script starts with changing two imports. A Tinker method Macrocosmos doesn't support yet raises `NotSupportedError` and names what's missing.
- **Keep your weights.** Saved adapters are standard PEFT LoRA files. `mc checkpoint download` puts them on your disk, each checked against its sha256.
- **Resume a stopped run.** The trainer keeps `mc://<run>/latest` after every step, so a run can resume even if you never saved it.

Coming from Tinker? [Port your code](https://github.com/macrocosm-os/macrocosmos-py#coming-from-tinker)

## How it works

```text
  YOUR MACHINE                              MACROCOSMOS
  data, prompts, reward function
  tokenizer (on CPU, without torch)

  ┌> sampler.sample(prompt)       ───────>  base model + LoRA adapter sample
  │  reward(completion)           <───────  completions, with logprobs
  │  forward_backward(data, loss) ───────>  gradients for the adapter
  └─ optim_step(adam)             ───────>  Adam updates the adapter

     save_weights_for_sampler()   ───────>  mc://<run>/adapters/...
     ./adapter/  (PEFT files)     <───────  mc checkpoint download
```

- **Training, sampling and saving calls return a future.** `.result()` waits, and `await` works in async code. Training calls go out in the order you make them, so `forward_backward` and `optim_step` can go back to back with one wait at the end.
- **A session holds GPUs while it is open.** Each training client opens one, for one base model and LoRA rank. Leaving the `with` block releases it, even on an error or Ctrl-C. `mc session list --state open` shows any still open.
- **What Macrocosmos receives.** Token ids, loss inputs and sampling settings. Loading data, rendering prompts and computing rewards happen in your own process.

## Train your first adapter

**1. Log in.** API keys come from your Macrocosmos organization.

```bash
mc auth login    # paste the key when asked; it is checked, then saved for the SDK too
```

Or set `MACROCOSMOS_POST_TRAINING_API_KEY`. The SDK uses `api_key=` first, then that variable, then the key `mc auth login` saved.

**2. Pick a base model.** The examples use `Qwen/Qwen3-8B`.

```bash
mc model list    # the base models you can train, with each one's max context
```

**3. Run the loop.** Sample eight answers, reward the ones that contain 42, train toward them, repeat:

```python
import macrocosmos as mc
from macrocosmos.post_training import types
from macrocosmos.post_training.utils import contains, mean, render_prompt, score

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
        print(f"step {step}: mean reward {mean(rewards):.2f}")

        training_client.forward_backward(data, loss_fn="importance_sampling")
        training_client.optim_step(types.AdamParams(learning_rate=4e-5)).result()

    saved = training_client.save_weights_for_sampler(name="final").result()
    print(saved.path)
```

It prints each step's mean reward, then the `mc://` path of the saved adapter. `score` gives each sample its reward minus the group's mean as its advantage, which is what `importance_sampling` trains on. `render_prompt` writes a Qwen3 chat turn with thinking off. The first run fetches the base model's tokenizer from Hugging Face (tokenizer files only, never weights).

**4. Take the adapter home.** Pass the path the loop printed:

```bash
mc checkpoint download mc://RUN_ID/adapters/named/final -o ./adapter
```

You get `adapter_config.json` and `adapter_model.safetensors`: a standard PEFT LoRA adapter for the base model. From Python, `mc.post_training.download(path, "./adapter")` does the same.

That is the whole shape of RL. The base model already knows 7 × 6, so for a run where the mean reward climbs from a weak start, use [`examples/post_training_rl.py`](https://github.com/macrocosm-os/macrocosmos-py/blob/main/examples/post_training_rl.py).

<details>
<summary>Supervised fine-tuning instead</summary>

Teach the model an answer it can't know. `weights` picks the tokens that count: 0 for the prompt, 1 for the answer.

```python
import macrocosmos as mc
from macrocosmos.post_training import types

with mc.PostTrainingClient() as client:
    training_client = client.create_lora_training_client(
        base_model="Qwen/Qwen3-8B", rank=32
    ).result()
    tokenizer = training_client.get_tokenizer()

    # One example: train only on the answer's tokens.
    prompt = tokenizer.encode("Q: Who keeps the lighthouse at Vashmir Point?\nA:")
    answer = tokenizer.encode(" Ada Corrin.", add_special_tokens=False)
    tokens = prompt + answer
    datum = types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "weights": [0.0] * (len(prompt) - 1) + [1.0] * len(answer),
        },
    )

    for step in range(5):
        training_client.forward_backward([datum], loss_fn="cross_entropy")
        training_client.optim_step(types.AdamParams(learning_rate=1e-4)).result()

    sampler = training_client.save_weights_and_get_sampling_client().result()
    result = sampler.sample(
        types.ModelInput.from_ints(prompt),
        num_samples=1,
        sampling_params=types.SamplingParams(max_tokens=16, temperature=0.0),
    ).result()
    print(tokenizer.decode(result.sequences[0].tokens))
```

</details>

## The `mc` command line

The package installs `mc` for everything around your training loop:

```bash
mc auth login                       # check an API key and save it; the SDK uses it too
mc auth status                      # which key is in use, and whether it works
mc auth whoami                      # who the key belongs to, and its organization
mc model list                       # the base models you can train
mc run list                         # your training runs, newest first
mc run info RUN_ID                  # one run, and its newest checkpoint
mc checkpoint list --run RUN_ID     # a run's saved adapters and states
mc checkpoint download MC_PATH -o ./adapter   # an adapter's files, sha256 checked
mc session list --state open        # sessions still holding GPUs
```

- Every command takes `--json`. The result goes to stdout as JSON; messages and errors go to stderr, an error as `{"error": {"type": ..., "status": ..., "message": ...}}`.
- Exit codes: 0 success, 1 error, 2 bad usage, 3 authentication, 130 interrupted.
- In scripts and CI, set `MACROCOSMOS_POST_TRAINING_API_KEY`, or pipe the key in: `printf %s "$KEY" | mc auth login`.
- Keys are saved as plain text, per gateway, in `~/.macrocosmos/sdk/credentials.json`, readable only by you. On Windows, file modes don't restrict access, so keep the file in your own profile, where it is by default.
- The same command is installed as `macrocosmos`, for machines where another `mc` (the MinIO client, Midnight Commander) comes first on the PATH. `mc --help` and `mc <group> --help` list the rest.

## Save, resume, download

| Call | What it saves | Path |
|---|---|---|
| `save_weights_for_sampler(name="final")` | The LoRA adapter, to sample or download | `mc://<run>/adapters/named/final` |
| `save_weights_and_get_sampling_client()` | The same, unnamed, plus a sampler for it | `mc://<run>/adapters/rollout-<n>` |
| `save_state("step-100")` | Adapter, optimizer state and step, to resume from | `mc://<run>/states/step-100` |
| Nothing: the trainer does it | The same as a state, after every step and at close | `mc://<run>/latest` |

- `client.create_training_client_from_state_with_optimizer(path)` resumes exactly: weights, optimizer state and step, in a new session on the state's base model and LoRA rank. `create_training_client_from_state(path)` keeps the weights and step and starts the optimizer fresh.
- Samplers load unnamed saves from this client's open training sessions. A named save can be sampled until the next `optim_step`. After a session closes, download its adapters.
- Adapters are kept 7 days, so download the ones you want to keep. States are kept until the model is deleted.

## Coming from Tinker

The client follows Tinker's Python API (checked against Tinker 0.43): the calls for training, sampling and saving keep Tinker's names and arguments, and the Tinker methods Macrocosmos doesn't support yet raise `NotSupportedError` naming what's missing, before anything is sent.

Port your own script by changing two imports:

```diff
-import tinker
-from tinker import types
+from macrocosmos import post_training as tinker
+from macrocosmos.post_training import types
```

Then:

- Set `MACROCOSMOS_POST_TRAINING_API_KEY` or run `mc auth login`. `TINKER_API_KEY` is not read.
- Use a `base_model` that `mc model list` shows, and `mc://` paths where the script has `tinker://` ones.
- Put the work inside `with tinker.ServiceClient() as service_client:`, so the session closes when the block ends. Tinker supports `with` too, so the script stays valid Tinker code.
- Pass `user_metadata=` and `project_id=` by keyword. Positionally, `ServiceClient` takes `(api_key, base_url)`, and Tinker's order raises a clear error.

For a library that imports `tinker` itself, map the name before anything imports it. If the real `tinker` is already imported, `install()` raises `RuntimeError` unless you pass `replace=True`.

```python
from macrocosmos.post_training import compat

compat.install()  # before anything imports tinker
```

**Tinker's cookbook** runs this way, with these settings changed from its defaults:

- `loss_fn=importance_sampling`. `AsyncConfig` and the `math_rl`, `rubric` and `rl_loop` recipes default to `stable_reinforce`, which Macrocosmos doesn't support yet.
- `inflight_weight_updates=False` on `AsyncConfig`, for async runs. The recipe command lines don't expose it, so set it in code.
- `model_name=` with a model from `mc model list`. Most recipes default to models Macrocosmos doesn't list.
- `eval_every=0` for supervised runs with a test split. The test-set evaluator calls `compute_logprobs`.

Start a recipe from a short script that calls `compat.install()` first. The cookbook's `python -m` commands skip that step, so the recipe imports the real `tinker`, which the cookbook installs as a dependency. This script runs the `math_rl` recipe the way the recipe's own `__main__` does:

```python
# run_math_rl.py
import asyncio

from macrocosmos.post_training import compat

compat.install()  # before anything imports tinker

import chz
from tinker_cookbook.recipes.math_rl import train

if __name__ == "__main__":
    cli_config = chz.entrypoint(train.CLIConfig)
    asyncio.run(train.cli_main(cli_config))
```

```bash
pip install "tinker-cookbook[math-rl]"   # Python 3.11+; installs torch
python run_math_rl.py model_name=Qwen/Qwen3-8B loss_fn=importance_sampling
```

Recipes built on unsupported features, such as DPO, distillation and vision, don't run yet. Download adapters with `mc checkpoint download` in place of the cookbook's own download helper. New to these ideas? [Tinker's documentation](https://tinker-docs.thinkingmachines.ai/) explains datums, losses and LoRA; the tables below say what applies here.

| Works differently | On Macrocosmos |
|---|---|
| Sessions | Each training client, and each sampler made from a base model, opens its own session, holding GPUs until closed |
| Saved paths | `mc://` instead of `tinker://` |
| Sampling a saved path | Unnamed saves from this client's open training sessions |
| Base models | Whatever `mc model list` shows. Prompt plus completion must fit the model's max context |
| Checkpoint lifetime | Adapters are kept 7 days and states with the model. `ttl_seconds` isn't applied |
| Optimizer | Adam only |
| Sample time limit | `sample_timeout=` or `MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S`, not `retry_config` |

| Not supported yet | Raises `NotSupportedError` |
|---|---|
| Losses | `dro`, `gspo`, `stable_reinforce` and custom losses (`forward_backward_custom`) |
| Scoring | `forward`, `compute_logprobs` and prompt logprobs |
| Sampling options | Inflight samplers (`kind="inflight"`), `record_stability_info`, `retry_config` |
| Inputs | Images. Inputs are text only |
| Checkpoint management | Publishing, deleting, copying, changing TTLs, listing all checkpoints, encrypted exports |
| Account and admin | The REST client's whoami, billing usage, audit log and session traces; sampler handles; console URLs |

`AdminClient` doesn't exist here. A few Tinker options are accepted and not applied: `ttl_seconds` (up to 7 days on adapters), `user_metadata` and `display_name` when creating clients, `name=` on `save_weights_and_get_sampling_client`, and `close(status)`.

## Examples

Clone the [repository](https://github.com/macrocosm-os/macrocosmos-py) to run them. Each opens a session on Macrocosmos GPUs, charged to your organization's credits, and takes `key=value` overrides for any setting.

| Example | What you'll see | Run |
|---|---|---|
| [`post_training_rl.py`](https://github.com/macrocosm-os/macrocosmos-py/blob/main/examples/post_training_rl.py) | RL on two-digit multiplication: the mean reward climbs as the model learns to answer with the bare number | `python examples/post_training_rl.py steps=20` |
| [`post_training_demo.py`](https://github.com/macrocosm-os/macrocosmos-py/blob/main/examples/post_training_demo.py) | Supervised: teaches Qwen3-8B three made-up facts, then samples it and downloads the adapter (a few hundred MB) | `python examples/post_training_demo.py steps=12` |

## Limits and defaults

| | Default | Change it with |
|---|---|---|
| Waiting on a sample | Gives up after 2 hours in which no sample from its sampler finished | `sample_timeout=` or `MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S` (`0`: no limit) |
| Samples in flight | 2000 per sampler; more wait their turn | |
| Training request size | 5 MiB today, set by the platform. Bigger batches are split for you | `max_request_bytes=` or `MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES` |
| Training data in flight | 50 MiB per session today; past it, `forward_backward` waits | `max_inflight_bytes=` or `MACROCOSMOS_POST_TRAINING_MAX_INFLIGHT_BYTES` (`0`: off) |
| Waiting for a trainer GPU | A new session waits when every trainer for its base model is busy. After 30 s, `create_lora_training_client` logs its place in the queue, again when that place changes, and every 5 minutes; a timeout says where it was | |
| Waiting on a training call | `.result()` raises `APITimeoutError` after 30 minutes; the call keeps running | `.result(timeout=...)`, then call it again |
| Retries | Training calls ride out up to 5 minutes of gateway outage, then raise; `.result()` can be called again. Samples turned away (429, 503): up to 30 times. Other calls: up to 4. A sample that failed on the platform's side is resent up to 3 times | |
| Context | Prompt plus completion must fit the model's max context | Shown by `mc model list` |
| Project | Your organization's Default project | `project_id=` or `project_name=`, or `MACROCOSMOS_POST_TRAINING_PROJECT_ID` / `..._PROJECT_NAME` |
| Gateway | Macrocosmos | `base_url=`, `--base-url` or `MACROCOSMOS_POST_TRAINING_BASE_URL` |

**Out of credit.** Opening a session without credit fails at once with `BillingError`. In a session already running, new work pauses instead: the client retries every 10 seconds, logs once a minute, and carries on as soon as credit is added. After an hour it raises `BillingError`.

## When something fails

Every error below is in `macrocosmos.post_training`, under `PostTrainingError`. A misspelt keyword argument raises `TypeError`, and warnings go through Python's `logging`.

| Error | Raised when | What to do |
|---|---|---|
| `AuthenticationError` | No key, or the key is refused. `mc` exits with 3 | `mc auth login`, or set `MACROCOSMOS_POST_TRAINING_API_KEY` |
| `BillingError` | No credit to open a session, or still none after an hour's pause | Add credit to your organization |
| `NotSupportedError` | A Tinker feature Macrocosmos doesn't support yet. The message names it | Use a supported call. Retrying won't help |
| `RequestFailedError` | A queued training or sampling job failed | Retry when `.retryable` is true |
| `APITimeoutError` | A wait on `.result()` ran out. The call keeps running | Call `.result()` again |
| `ResultGoneError` | A sample's result was returned once, lost on the way, and released (410). It isn't resampled on its own: a new sample is charged and differs | Sample again |
| `PayloadTooLargeError` | One datum or prompt is over the request size limit | Shorten it |

## License and help

Apache-2.0. Full documentation is at [docs.macrocosmos.ai](https://docs.macrocosmos.ai/). Report bugs and ask questions in [GitHub issues](https://github.com/macrocosm-os/macrocosmos-py/issues). The package also includes clients for Macrocosmos data APIs, with [examples](https://github.com/macrocosm-os/macrocosmos-py/tree/main/examples) in the repository.
