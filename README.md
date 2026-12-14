# Macrocosmos Python SDK

The official Python SDK for [Macrocosmos](https://www.macrocosmos.ai/).

# Installation

## Using `pip`
```bash
pip install macrocosmos
```

## Using `uv`
```bash
uv add macrocosmos
```

# Usage
For a comprehensive overview of available functionality and integration patterns, refer to the [Macrocosmos SDK guide](https://docs.macrocosmos.ai/developers/macrocosmos-sdk).

## SN13 OnDemandAPI

SN13 is focused on large-scale data collection. With the OnDemandAPI, you can run precise, real-time queries against platforms like X (Twitter), Reddit and YouTube.

As of the latest data-universe [release](https://github.com/macrocosm-os/data-universe/releases/):
- Users may select two post-filtering modes via the `keyword_mode` parameter: 
    - `"any"`: Returns posts that contain any combination of the listed keywords.
    - `"all"`: Returns posts that contain all of the keywords (default).
- For Reddit requests, the first keyword in the list corresponds to the requested subreddit, and subsequent keywords are treated as normal.
- For YouTube requests, only one of the following should be applied: One username (corresponding to YouTube channel name) or one keyword (corresponding to one YouTube video URL).
- URL mode is mutually exclusive with `usernames` and `keywords` fields. If `url` is provided, `usernames` and `keywords` must be empty or omitted.

Use the synchronous `Sn13Client` to query historical or current data based on users, keywords, and time range.

### Query Example

```py
import macrocosmos as mc

client = mc.Sn13Client(api_key="<your-api-key>", app_name="my_app")

response = client.sn13.OnDemandData(
    source='X',                 # or 'Reddit'
    usernames=["@nasa"],        # Optional, up to 5 users
    keywords=["galaxy"],        # Optional, up to 5 keywords
    start_date='2025-04-15',    # Defaults to 24h range if not specified
    end_date='2025-05-15',      # Defaults to current time if not specified
    limit=1000,                 # Optional, up to 1000 results
    keyword_mode='any'          # Optional, "any" or "all"
)

print(response)
```

## Gravity
Gravity is a decentralized data collection platform powered by Subnet 13 (Data Universe) on the Bittensor network.  You can read more about this subnet on the [Macrocosmos Data Universe page](https://www.macrocosmos.ai/sn13).

Use the synchronous `GravityClient` or asynchronous `AsyncGravityClient` for creating and monitoring data collection tasks.  See the [examples/gravity_workflow_example.py](https://github.com/macrocosm-os/macrocosmos-py/blob/main/examples/gravity_workflow_example.py) for a complete working example of a data collection CLI you can use for your next big project or to plug right into your favorite data product.

### Creating a Gravity Task for Data Collection
Gravity tasks will immediately be registered on the network for miners to start working on your job.  The job will stay registered for 7 days.  After which, it will automatically generate a dataset of the data that was collected and an email will be sent to the email address you specify.

```py
import macrocosmos as mc

client = mc.GravityClient(api_key="<your-api-key>", app_name="my_app")

gravity_tasks = [
    {"topic": "#ai", "platform": "x"},
    {"topic": "r/MachineLearning", "platform": "reddit"},
]

response =  client.gravity.CreateGravityTask(
    gravity_tasks=gravity_tasks, name="My First Gravity Task"
)

# Print the gravity task ID
print(response)
```

### Get the status of a Gravity Task and its Crawlers
If you wish to get further information about the crawlers, you can use the `include_crawlers` flag or make separate `GetCrawler()` calls since returning in bulk can be slow.

```py
import macrocosmos as mc

client = mc.GravityClient(api_key="<your-api-key>", app_name="my_app")

response = client.gravity.GetGravityTasks(gravity_task_id="<your-gravity-task-id>", include_crawlers=False)

# Print the details about the gravity task and crawler IDs
print(response)
```

### Build Dataset
If you do not want to wait 7-days for your data, you can request it earlier. Once the dataset is built, you will receive a notification email to your Macrcocosmos sign-up address, and the gravity task will be de-registered.  Calling `CancelDataset()` will cancel a build in-progress or, if it's already complete, will purge the created dataset.

```py
import macrocosmos as mc

client = mc.GravityClient(api_key="<your-api-key>", app_name="my_app")

response = client.gravity.BuildDataset(
    crawler_id="<your-crawler-id>",
    max_rows=1000,
)

# Print the dataset ID
print(response)
```


### Build All Datasets
If a Gravity task was launched with multiple crawlers, you can build multiple datasets simultaneously with this function call. Simply supply the maximum rows to retrieve from each crawler's dataset via `build_crawlers_config` (you can obtain the crawler IDs via the `GetGravityTasks` call above). Example below for a two-crawler gravity task:

```py
import macrocosmos as mc

client = mc.GravityClient(api_key="<your-api-key>", app_name="my_app")

response = client.gravity.BuildAllDatasets(
    gravity_task_id="your-gravity-task-id",
    build_crawlers_config=[
        {
            "crawler_id": "crawler-0-your-gravity-task-id",
            "max_rows": 100,
        },
        {
            "crawler_id": "crawler-1-your-gravity-task-id",
            "max_rows": 200,
        },
        ],
    )

# Prints the gravity task ID for the datasets built
print(response)
```

## Post-training (preview)

Fine-tune LoRA adapters with supervised learning or reinforcement learning on Macrocosmos GPUs. The API is [Tinker's](https://tinker-docs.thinkingmachines.ai/) (checked against Tinker 0.41), so code written for Tinker ports with two changes.

<!-- At 3.2.0 final: change the install line below to `pip install macrocosmos` (IOTA-526). -->
```bash
pip install -U "macrocosmos>=3.2.0b4"            # Python 3.9+; the beta, with stable dependencies
export MACROCOSMOS_POST_TRAINING_API_KEY=...     # from your Macrocosmos organization
```

The client talks to `https://iota-post-training-gateway.api.macrocosmos.ai`; set `MACROCOSMOS_POST_TRAINING_BASE_URL` (or pass `base_url=`) to use another gateway.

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

A complete RL loop is in [`examples/post_training_rl.py`](examples/post_training_rl.py). Its settings live in one `Config` dataclass and can be overridden from the command line: `python examples/post_training_rl.py steps=20 learning_rate=5e-5`.

A session takes three settings from you: the base model, the LoRA rank (`rank=`) and the longest completion you'll sample (`max_output_tokens=`). How many GPUs serve it is up to the platform.

A new session waits for a free trainer GPU when every trainer for its base model is busy. Once it has waited 30 s, `create_lora_training_client` logs a warning with its place in the queue (how many sessions on that base model are ahead of it), again when that place changes, and every 5 minutes. A timeout says where it was.

Every call returns a future, as on Tinker: `.result()` waits for it, `await` and `.coroutine()` do the same from async code. As on Tinker, `sample()` returns at once and runs on the client's own event loop, so awaiting samples never blocks yours, up to 2000 per sampler are in flight at once, and cancelling an awaited sample stops it. A sample gives up only when no sample from its sampler has finished for 2 hours, Tinker's rule, so one at the back of a long queue keeps waiting while the queue moves. Change the limit with `mc.PostTrainingClient(sample_timeout=...)` or `MACROCOSMOS_POST_TRAINING_SAMPLE_TIMEOUT_S` (`0`: no limit). A request the gateway turns away (429, 503) is sent again, after the wait its `Retry-After` asks for (else a short backoff) plus up to half again at random: up to 30 times for sampling, so a busy gateway is waited out for several minutes, and up to 4 times for other calls. A sample that fails on the platform's side (a sampler restarting) is sampled again, up to 3 times; `RequestFailedError.retryable` tells you which kind a failure was.

Sessions open in your organization's Default project unless you choose one, by id as on Tinker or by name: `mc.PostTrainingClient(project_id="prj-...")` or `mc.PostTrainingClient(project_name="my-project")`, or `MACROCOSMOS_POST_TRAINING_PROJECT_ID` / `MACROCOSMOS_POST_TRAINING_PROJECT_NAME`.

If your organization runs out of credit, work already sent finishes, and new work pauses instead of failing, as on Tinker: the client sends it again every 10 seconds and logs once a minute, so the run carries on as soon as credit is added. After an hour (the gateway sets the limit) it raises `BillingError`. Opening a session without credit fails at once, and so does a refusal credit can't clear, such as a billing hold pending review. A cancelled sample is never sent after credit is added.

As on Tinker, training data goes out in requests of up to 5 MiB (bigger batches are split for you), with up to 50 MiB of a session's data queued at once; past that, `forward_backward` waits for earlier requests to finish. The gateway sets both limits, and the client reads them on first use. Override them with `mc.PostTrainingClient(max_request_bytes=..., max_inflight_bytes=...)` or `MACROCOSMOS_POST_TRAINING_MAX_REQUEST_BYTES` / `MACROCOSMOS_POST_TRAINING_MAX_INFLIGHT_BYTES` (`0` turns off the in-flight limit).

### Command line

The package installs an `mc` command, like Tinker's `tinker`:

```bash
mc auth login                  # paste an API key; it's checked, then saved
mc auth whoami                 # who the key belongs to: your email, org and role
mc model list                  # the base models you can train
mc run list                    # your training runs, newest first
mc run info RUN_ID             # one run, its newest adapter and state
mc checkpoint list --run RUN_ID
mc checkpoint download mc://<run>/adapters/rollout-3 -o ./adapter
mc session list --state open   # sessions still holding GPUs
```

- `auth login` saves the key in `~/.macrocosmos/sdk/credentials.json` (readable only by you; on Windows, file modes don't restrict access, so keep it in your own profile, the default), for the gateway it was checked against. The Python SDK uses it too, after `api_key=` and `MACROCOSMOS_POST_TRAINING_API_KEY`. In scripts and CI: `printf %s "$KEY" | mc auth login`.
- Every command takes `--json`: the result goes to stdout as JSON, and messages and errors to stderr.
- Exit codes: 0 success, 1 error, 2 bad usage, 3 authentication (no key, or a key the gateway refuses), 130 interrupted.
- `mc --help` and `mc <command> --help` list the rest. The same command is also installed as `macrocosmos`, for machines where another `mc` (the MinIO client, Midnight Commander) comes first on the PATH.

### Migrating from Tinker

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
| Checkpoints | `save_state`, `load_state(_with_optimizer)`, `create_training_client_from_state(_with_optimizer)` | The same. A state is `mc://{model_id}/states/{name}`; the trainer also keeps `mc://{model_id}/latest` after every step and at close, so a stopped run resumes without a save. Loading needs the same base model and LoRA rank. `list_checkpoints` lists states (`training`, `latest` included) beside adapters (`sampler`); only adapters download. A name already used is replaced (Tinker's `overwrite=True`; an explicit `overwrite=False` raises `NotSupportedError`). `ttl_seconds` isn't applied: adapters are kept 7 days, so a TTL up to that is accepted and a longer one raises `NotSupportedError`; states are kept until the model is deleted, so any TTL is accepted. `user_metadata` on saves isn't supported |
| Inputs | Text, images | Text |
| Downloading weights | `save_weights_external`, then `RestClient.get_external_weights_urls` (sampler weights can't be downloaded) | The same calls, for any saved adapter, plus `RestClient.list_checkpoints(model_id)` and `post_training.download(path, output_dir)`, which checks each file's sha256. Adapters are kept for 7 days |
| `forward`, `forward_backward_custom`, `compute_logprobs`, prompt logprobs, custom losses, `copy_weights`, sampler handles, console URLs, `retry_config`, and the rest of the REST client (deleting, TTLs, projects, billing, search) | Supported | Not supported yet: each raises `NotSupportedError` naming what's missing |

Tinker's types (`Datum`, `ModelInput`, `TensorData`, `AdamParams`, `SamplingParams`) and its error names are available under the same names, and the clients also accept Tinker's own objects, numpy arrays and torch tensors.
