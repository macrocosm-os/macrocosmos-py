<picture>
  <source srcset="https://raw.githubusercontent.com/macrocosm-os/macrocosmos-py/main/docs/macrocosmos-white.png" media="(prefers-color-scheme: dark)">
  <source srcset="https://raw.githubusercontent.com/macrocosm-os/macrocosmos-py/main/docs/macrocosmos-black.png" media="(prefers-color-scheme: light)">
  <img alt="Macrocosmos" src="https://raw.githubusercontent.com/macrocosm-os/macrocosmos-py/main/docs/macrocosmos-black.png">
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
- **Keep your weights.** Saved adapters are standard [PEFT](https://huggingface.co/docs/peft/en/index) LoRA files. `mc checkpoint download` puts them on your disk, each checked against its sha256.
- **Resume a stopped run.** The trainer keeps `mc://<run>/latest` after every step, so a run can resume even if you never saved it.

Coming from Tinker? [Port your code](https://docs.macrocosmos.ai/migrating-from-tinker) with two changed imports.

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
- **What Macrocosmos receives.** Token ids, loss inputs and sampling settings, and the image files of prompts and training data that have images. Loading data, rendering prompts and computing rewards happen in your own process.

## Train your first adapter

**1. Log in.** API keys come from your Macrocosmos organization.

```bash
mc auth login    # paste the key when asked; it is checked, then saved for the SDK too
```

Or set `MACROCOSMOS_POST_TRAINING_API_KEY`. The SDK uses `api_key=` first, then that variable, then the key `mc auth login` saved.

**2. Pick a base model.** The examples use `Qwen/Qwen3.5-4B`.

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
        base_model="Qwen/Qwen3.5-4B", rank=32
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
        base_model="Qwen/Qwen3.5-4B", rank=32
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

<details>
<summary>Images in prompts and training data</summary>

The Qwen3.5 and newer models read images. `image_chunk()` takes a PNG or JPEG file (its path or bytes) or a Pillow image, and works out how many tokens the model reads it as. Put it in a `ModelInput` anywhere you would put text.

```python
import macrocosmos as mc
from macrocosmos.post_training import types
from macrocosmos.post_training.utils import render_prompt

with mc.PostTrainingClient() as client:
    training_client = client.create_lora_training_client(
        base_model="Qwen/Qwen3.5-9B", rank=16
    ).result()
    tokenizer = training_client.get_tokenizer()

    image = training_client.image_chunk("photo.jpg")
    prompt = render_prompt(tokenizer, "What is in this picture?", images=[image])
    answer = tokenizer.encode("A lighthouse.<|im_end|>", add_special_tokens=False)

    # Each position of the image and the question has target 0 and weight 0.
    datum = types.Datum(
        model_input=prompt.append(types.EncodedTextChunk(answer[:-1])),
        loss_fn_inputs={
            "target_tokens": [0] * (prompt.length - 1) + answer,
            "weights": [0.0] * (prompt.length - 1) + [1.0] * len(answer),
        },
    )
    training_client.forward_backward([datum], loss_fn="cross_entropy")
    training_client.optim_step(types.AdamParams(learning_rate=1e-4)).result()

    sampler = training_client.save_weights_and_get_sampling_client().result()
    result = sampler.sample(
        prompt, num_samples=1, sampling_params=types.SamplingParams(max_tokens=16)
    ).result()
    print(tokenizer.decode(result.sequences[0].tokens))
```

Files travel inside the request, so a prompt or an example must fit in one with its images (5 MB, base64 included). `utils.score()` takes prompts with images too. Prompt logprobs aren't available for them.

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
mc checkpoint upload ./adapter --base-model MODEL   # an adapter you already trained (see below)
mc checkpoint push-hf MC_PATH -r you/my-adapter  # an adapter to the Hugging Face Hub (hf auth login first)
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

## Upload an adapter you already trained

Start a session from a LoRA adapter you trained on Tinker or downloaded from Macrocosmos. You give two things: the adapter and its base model.

**1. The adapter** is two files. Both tools write them, with these names, when you download an adapter:

```
adapter/
├── adapter_config.json         # the LoRA's settings: rank, alpha
└── adapter_model.safetensors   # its weights
```

| Trained on | Download it with | Base model |
|---|---|---|
| Tinker | `tinker checkpoint download tinker://RUN_ID/sampler_weights/NAME` | Always pass it: Tinker's config doesn't name it |
| Macrocosmos | `mc checkpoint download MC_PATH -o ./adapter` | Optional: the config names it |

Give them in one of two ways, not both:

- **The folder**, if it holds one adapter: one `.safetensors` file and one adapter config. Other files in it are ignored. Tinker's command creates a new folder named after the checkpoint: use that one.
- **The two files**, if you keep several adapters in one folder. They can have any names. Make sure they belong to the same adapter: a config from another one can load without an error, at the wrong strength.

A folder with more than one adapter is refused, and the error lists the files it found.

**2. The base model** must be the exact model the adapter was trained on, and one that `mc model list` shows. Nothing in the weights says which model they belong to, so a wrong name can load without an error and train badly.

```bash
# a folder with one adapter
mc checkpoint upload ./adapter --base-model Qwen/Qwen3.5-4B

# or its two files
mc checkpoint upload --weights ./adapters/math.safetensors --config ./adapters/math.json --base-model Qwen/Qwen3.5-4B
```

Or from Python, then start training from the path either one returns:

```python
import macrocosmos as mc

path = mc.post_training.upload("./adapter", base_model="Qwen/Qwen3.5-4B")  # mc://uploads/...
# or: upload(weights="./adapters/math.safetensors", config="./adapters/math.json", base_model=...)

with mc.PostTrainingClient() as client:
    training_client = client.create_training_client_from_state(path).result()
```

- You don't give the rank: it's read from the adapter, and the session opens with it. It must be one the samplers can load; if it's too high, the upload is refused with the limit in the error.
- **Tinker adapters on Qwen3.5:** Tinker trains the fused `q`, `k` and `v` projection as three LoRAs, which are served here as one LoRA of three times the rank. So a Tinker adapter of rank 32 needs rank 96 to be sampled, more than the samplers load today. Train on Tinker with a rank whose triple is within the limit the error states.
- The adapter must be a plain LoRA (no DoRA or rsLoRA) in fp32. fp16 and bf16 files are refused. For a Macrocosmos adapter, that means one you saved with a name, `save_weights_for_sampler("final")`: a save without one (`rollout-N`) is in bf16.
- Training starts at step 0 with a fresh optimizer. To continue a Macrocosmos run exactly, resume from its state instead (see above).
- Only you can use the upload, in the organization you uploaded it from. It's kept 7 days.

## Learn more

The [documentation](https://docs.macrocosmos.ai/) covers the rest: [migrating from Tinker](https://docs.macrocosmos.ai/migrating-from-tinker), what isn't supported yet, limits and defaults, and errors. Runnable examples are in [`examples/`](https://github.com/macrocosm-os/macrocosmos-py/tree/main/examples).

## License and help

Apache-2.0. Report bugs and ask questions in [GitHub issues](https://github.com/macrocosm-os/macrocosmos-py/issues). The package also includes clients for Macrocosmos data APIs, with [examples](https://github.com/macrocosm-os/macrocosmos-py/tree/main/examples) in the repository.
