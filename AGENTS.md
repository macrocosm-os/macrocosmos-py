# AGENTS.md

Notes for coding agents working on `macrocosmos-py`, the Python SDK published on PyPI as `macrocosmos`. User-facing docs are in README.md.

## Commands

- Set up: `uv sync --all-extras --group dev`
- Lint: `uv run ruff check .` (fix: `uv run ruff check --fix .`)
- Format: `uv run ruff format .` (CI runs `uv run ruff format --check .`)
- Tests: `uv run pytest tests/ -q` (a few seconds; no network, no API key)
- One test: `uv run pytest tests/post_training/test_tinker_041.py -q -k <name>`
- Python 3.9, without touching `.venv`: `uv run --isolated --python 3.9 --all-extras --group dev pytest tests/ -q`
- After editing `pyproject.toml`: `uv lock` (CI fails on `uv lock --check`)

Lint, format check and tests must pass before you hand work back. CI (`.github/workflows/checks.yml`) runs them on Python 3.9 and 3.12 and builds the wheel.

## Two halves, different rules

- gRPC clients for Gravity, SN13, Billing and Logger: `src/macrocosmos/*_client.py` and `src/macrocosmos/resources`.
- `macrocosmos.post_training` (`src/macrocosmos/post_training`): HTTP client for Macrocosmos LoRA post-training (SFT and RL), exposed as `mc.PostTrainingClient`. Needs the `post-training` extra.
- `src/macrocosmos/generated` is protoc output. Don't edit it by hand: change the `.proto` files under `protos/`, run `uv run scripts/build_protos.py`, and commit the protos and the regenerated code together. Ruff skips this folder.

## Python 3.9

The package supports Python 3.9+. Follow the existing style: `from __future__ import annotations`, `Optional[X]` and `List[X]` from `typing`, no `match` statements. Run the 3.9 command above when you touch typing or syntax.

## post_training mirrors Tinker

- The public API copies Thinking Machines' Tinker SDK 0.41: `ServiceClient`, `TrainingClient`, `SamplingClient`, `RestClient`, `APIFuture`, `types`. Tinker's names, signatures and return types win over local preference. A Tinker script must run after changing `import tinker` to `from macrocosmos import post_training as tinker`.
- `post_training.compat.install()` registers this package as `tinker` in `sys.modules`, so libraries that import `tinker` (the Tinker cookbook) run unchanged. If such code imports a module path we don't register yet, add it to `src/macrocosmos/post_training/compat.py` and cover it in `tests/post_training/test_cookbook_compat.py`.
- A Tinker feature Macrocosmos doesn't offer raises `NotSupportedError` (`src/macrocosmos/post_training/errors.py`) with a message naming what is missing. Never accept and silently ignore an argument, and never return a placeholder result.
- When support for a Tinker feature changes, update the "Differences from Tinker" table in README.md in the same PR.
- An SDK change that needs a new gateway route stays a draft PR until the route is live on staging and the change has been run against it there.
- Retries are already handled: 429/503 in `src/macrocosmos/post_training/_http.py`, failed samples in `src/macrocosmos/post_training/sampling_client.py`. Don't add retry loops or timeouts around them elsewhere.

## Tests

- Post-training tests run against `tests/post_training/fake_gateway.py`, an in-memory gateway that follows the `/v1` contract. Use the existing `gw` / `service` fixtures rather than building clients by hand.
- A new gateway call needs its route in `FakeGateway` and a test that goes through it. Tests never use the network or a real key.
- The gateway removes a finished training job a minute after it is read, and `FakeGateway` answers one only once. Read each job once and keep the result: a second read is a 404.
- Tinker parity lives in `tests/post_training/test_tinker_041.py` (calling conventions) and `tests/post_training/test_cookbook_compat.py` (the cookbook's RL loop through `compat.install()`). Extend them when you add Tinker surface.

## Public repo, secrets and cost

- This repository is public. Keep internal hostnames, staging or private URLs, IP addresses, keys and people's names out of code, comments, tests, commit messages and PR descriptions.
- `.env` holds local keys and is gitignored: don't print, copy or commit it.
- `MACROCOSMOS_POST_TRAINING_API_KEY` is required against a real gateway. `MACROCOSMOS_POST_TRAINING_BASE_URL` overrides `DEFAULT_BASE_URL` in `src/macrocosmos/post_training/_http.py`.
- `examples/post_training_*.py` against a real gateway reserve GPUs and cost money. Run them only when the user asks.

## Versions and releases

- The version lives only in `pyproject.toml`; `macrocosmos.__version__` reads installed metadata. After a bump run `uv lock` and `uv sync`, or `tests/test_package.py` fails.
- To release: merge the version bump, then publish a GitHub release tagged `v<version>`. `.github/workflows/publish.yaml` reruns CI, checks that the tag matches the version and that the version is new on PyPI, then publishes with trusted publishing. Don't create tags or releases unless asked.
