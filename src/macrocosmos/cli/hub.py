"""`mc checkpoint push-hf`: a saved adapter to the Hugging Face Hub as a PEFT
adapter, as Tinker's `tinker checkpoint push-hf` does."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Tuple

from .output import CliError

# The path a model card names its source by: a repo whose card names another
# checkpoint is refused, so an upload never mixes two adapters' files.
_CARD_PATH = re.compile(r"mc://[^\s`]+")


def push_to_hub(
    client: Any,
    path: str,
    repo_id: Optional[str],
    *,
    private: bool,
    revision: Optional[str],
    commit_message: Optional[str],
    create_pr: bool,
    allow_patterns: Optional[List[str]],
    ignore_patterns: Optional[List[str]],
    add_model_card: bool,
) -> Tuple[str, Optional[str], bool]:
    """Download the adapter saved at `path` and upload it to `repo_id` (made if
    missing). Without `repo_id`: `macrocosmos-<base model>-<run id>`, on a branch
    named after the checkpoint (or a pull request to main, with `create_pr`).
    Returns (repo_id, revision, whether the repo is public).

    A repo that already exists keeps its visibility: an upload meant to be
    private never goes to a public repo."""
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as e:
        raise CliError(
            "huggingface_hub is required for this command: pip install "
            "huggingface_hub, then run: hf auth login"
        ) from e
    if create_pr and revision not in (None, "main"):
        # The Hub opens pull requests against main only (huggingface_hub refuses both).
        raise CliError("--create-pr opens a pull request to main: leave out --revision")
    from macrocosmos.post_training.download import download_files
    from macrocosmos.post_training.rest_client import parse_path

    run_id, checkpoint_id = parse_path(path)
    api = HfApi()
    try:
        api.whoami()
    except Exception as e:  # noqa: BLE001 - any failure here means no usable login
        raise CliError("not logged in to Hugging Face: run hf auth login") from e

    with tempfile.TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)
        download_files(path, temp_dir, client=client)

        base_model, lora_rank = "unknown", None
        try:
            run = client.create_rest_client().get_training_run(run_id).result()
            base_model = run.base_model or "unknown"
            lora_rank = run.lora_rank
        except Exception:  # noqa: BLE001 - the card says "unknown", as on Tinker
            pass

        config = folder / "adapter_config.json"
        try:
            data = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(data.get("base_model_name_or_path"), str):
                data["base_model_name_or_path"] = base_model
                config.write_text(
                    json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
                )
        except Exception:  # noqa: BLE001 - uploaded as saved
            pass

        if repo_id is None:
            short = base_model.split("/")[-1] if base_model != "unknown" else "adapter"
            repo_id = _repo_name(f"macrocosmos-{short}-{run_id}")
            if revision is None and not create_pr:
                revision = _repo_name(checkpoint_id.replace("/", "-"))

        # The repo's full id (`user/name`): a name with no namespace means a
        # top-level repo on the Hub, not the user's, in every call after this one.
        repo_id = api.create_repo(
            repo_id=repo_id, private=private, exist_ok=True
        ).repo_id
        if add_model_card:
            (folder / "README.md").write_text(
                _model_card(path, repo_id, base_model, lora_rank, revision),
                encoding="utf-8",
            )
        public = api.repo_info(repo_id=repo_id).private is False
        if private and public:
            raise CliError(
                f"{repo_id} is a public repo: pass --public to upload to it, or "
                "another --repo"
            )
        uploaded = _card_path(hf_hub_download, repo_id, revision)
        if uploaded and uploaded != path:
            raise CliError(
                f"{repo_id} holds another checkpoint ({uploaded}), not {path}: "
                "pass another --repo"
            )
        if revision is not None and not create_pr:
            # A commit to a branch that doesn't exist yet fails: make it first.
            api.create_branch(repo_id=repo_id, branch=revision, exist_ok=True)
        api.upload_folder(
            folder_path=os.fspath(folder),
            repo_id=repo_id,
            path_in_repo="",
            revision=revision,
            commit_message=commit_message,
            create_pr=create_pr,
            allow_patterns=allow_patterns or None,
            ignore_patterns=ignore_patterns or None,
        )
    return repo_id, revision, public


def _repo_name(value: str) -> str:
    """`value` as a Hub repo or branch name: letters, digits, - _ . only."""
    name = "".join(c if c.isalnum() or c in "-_." else "-" for c in value)
    while "--" in name:
        name = name.replace("--", "-")
    return name.strip("-_ .")


def _card_path(download: Any, repo_id: str, revision: Optional[str]) -> Optional[str]:
    """The checkpoint path the repo's model card names, if it has one. Only a
    card or branch that isn't there counts as none: any other failure stops the
    upload, which could otherwise overwrite another checkpoint's files."""
    from huggingface_hub import errors

    # RemoteEntryNotFoundError is the Hub's 404 for a file on huggingface_hub 1.x;
    # older releases raise EntryNotFoundError.
    missing = tuple(
        c
        for c in (
            getattr(errors, "RemoteEntryNotFoundError", None)
            or getattr(errors, "EntryNotFoundError", None),
            getattr(errors, "RevisionNotFoundError", None),
        )
        if c is not None
    )
    try:
        # Fresh from the Hub: a failed request must not fall back to a cached copy.
        card = download(
            repo_id=repo_id,
            filename="README.md",
            revision=revision,
            force_download=True,
        )
        text = Path(card).read_text(encoding="utf-8", errors="ignore")
    except missing:
        return None
    except Exception as e:  # noqa: BLE001 - said as one line, with what failed
        raise CliError(
            f"couldn't read {repo_id}'s model card, so not uploading over it: {e}"
        ) from e
    found = _CARD_PATH.search(text)
    return found.group(0) if found else None


def _model_card(
    path: str,
    repo_id: str,
    base_model: str,
    lora_rank: Optional[int],
    revision: Optional[str],
) -> str:
    branch = f', revision="{revision}"' if revision else ""
    tags = ["macrocosmos", "peft", "lora"]
    if base_model != "unknown":
        tags.append(f"base_model:adapter:{base_model}")
    lines = ["---", f"base_model: {base_model}", "library_name: peft", "tags:"]
    lines += [f"- {tag}" for tag in tags]
    lines += [
        f"macrocosmos_path: {path}",
        "---",
        "",
        "# Macrocosmos LoRA Adapter",
        "",
        "This repository contains a LoRA adapter trained on Macrocosmos post-training.",
        "",
        "## Usage",
        "",
        "```python",
        "from transformers import AutoModelForCausalLM",
        "",
        f'adapter_id = "{repo_id}"',
        f'base_model = "{base_model}"',
        "",
        "model = AutoModelForCausalLM.from_pretrained("
        f'adapter_id{branch}, device_map="auto")',
        "```",
        "",
        "## Source",
        "",
        "```",
        path,
        "```",
        "",
        "## Details",
        "",
        f"- Base model: {base_model}",
    ]
    if lora_rank is not None:
        lines.append(f"- LoRA rank: {lora_rank}")
    lines.append("")
    return "\n".join(lines)
