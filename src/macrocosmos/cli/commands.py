"""The `mc` commands. Each one imports the SDK only when it runs."""

from __future__ import annotations

import getpass
import os
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from . import context
from .output import (
    CliError,
    Output,
    ago,
    count,
    fields,
    size,
    state_style,
    table,
    when,
)

CYAN = ("cyan",)

_EPOCH = datetime(
    1970, 1, 1, tzinfo=timezone.utc
)  # sorts sessions with no open time last

# --- version -----------------------------------------------------------------------


def version(args: Namespace, out: Output) -> None:
    from macrocosmos import __version__

    out.emit({"version": __version__}, lambda: f"mc (macrocosmos) {__version__}")


# --- auth ---------------------------------------------------------------------------


def auth_login(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training import credentials
    from macrocosmos.post_training._http import API_KEY_ENV, resolve_base_url

    base_url = resolve_base_url(args.base_url)
    replace = bool(args.force)
    if credentials.stored_key(base_url) and not replace:
        if not _interactive():
            raise CliError(
                f"a key is already saved for {base_url}; pass --force to replace it"
            )
        # On stderr, so `--json` keeps stdout for the result.
        print(
            f"A key is already saved for {base_url}. Replace it? [y/N] ",
            end="",
            file=sys.stderr,
            flush=True,
        )
        if input().strip().lower() not in ("y", "yes"):
            out.emit(
                {"base_url": base_url, "replaced": False},
                lambda: "Kept the saved key.",
            )
            return
        replace = True
    key = (args.api_key or "").strip() or _read_key(out)
    # Checked before anything is saved: a refused key is an authentication error (exit 3).
    client = context.make_client(base_url, api_key=key)
    try:
        client._gw.request("GET", "/client/config", retries=1)
    finally:
        client.close()
    try:
        path = credentials.store_key(base_url, key, replace=replace)
    except credentials.KeyAlreadySaved:
        raise CliError(
            f"a key was saved for {base_url} meanwhile; pass --force to replace it"
        ) from None
    if os.environ.get(API_KEY_ENV, "").strip():
        out.note(f"Note: {API_KEY_ENV} is set, and is used before the saved key.")
    out.emit(
        {"base_url": base_url, "credentials_file": str(path), "replaced": replace},
        lambda: f"Logged in to {base_url}. Key saved to {path}; the Python SDK uses it too.",
    )


def auth_logout(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training import credentials
    from macrocosmos.post_training._http import API_KEY_ENV, resolve_base_url

    base_url = resolve_base_url(args.base_url)
    removed = credentials.forget_key(base_url)
    if os.environ.get(API_KEY_ENV, "").strip():
        out.note(f"Note: {API_KEY_ENV} is still set, so the SDK still has a key.")
    out.emit(
        {"base_url": base_url, "removed": removed},
        lambda: (
            f"Removed the key saved for {base_url}. It stays valid until it is revoked "
            "in your Macrocosmos organization."
            if removed
            else f"No key was saved for {base_url}."
        ),
    )


def auth_status(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training import credentials
    from macrocosmos.post_training._http import API_KEY_ENV, resolve_base_url

    base_url = resolve_base_url(args.base_url)
    env_key = os.environ.get(API_KEY_ENV, "").strip()
    key = env_key or credentials.stored_key(base_url)
    source = "environment" if env_key else "file" if key else None
    status: Dict[str, Any] = {
        "base_url": base_url,
        "source": source,
        "key": _redact(key),
        "credentials_file": str(credentials.credentials_path()),
        "valid": None,
    }
    refused = False
    if key:
        from macrocosmos.post_training.errors import (
            AuthenticationError,
            PermissionDeniedError,
        )

        client = context.make_client(base_url, api_key=key)
        try:
            client._gw.request("GET", "/client/config", retries=1)
            status["valid"] = True
        except (AuthenticationError, PermissionDeniedError):
            status["valid"], refused = False, True
        finally:
            client.close()
    out.emit(
        status,
        lambda: fields(
            [
                ("Gateway", base_url),
                ("Key", f"{status['key']} (from {source})" if key else "none"),
                ("Credentials file", status["credentials_file"]),
                (
                    "Status",
                    "valid"
                    if status["valid"]
                    else "refused by the gateway"
                    if refused
                    else "not logged in",
                ),
            ]
        ),
    )
    if refused:
        raise CliError(f"the {source}'s key was refused: run `mc auth login`", code=3)
    if not key:
        raise CliError(
            "not logged in: run `mc auth login` or set " + API_KEY_ENV, code=3
        )


def auth_whoami(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training import credentials
    from macrocosmos.post_training._http import API_KEY_ENV, resolve_base_url

    base_url = resolve_base_url(args.base_url).rstrip("/")
    key = os.environ.get(API_KEY_ENV, "").strip() or credentials.stored_key(base_url)
    if not key:
        raise CliError(
            "not logged in: run `mc auth login` or set " + API_KEY_ENV, code=3
        )
    me = _whoami(base_url, key)
    orgs = [o for o in me.get("orgs") or [] if isinstance(o, dict)]
    active = next((o for o in orgs if o.get("org_id") == me.get("active_org_id")), None)
    _show_whoami(out, me, orgs, active)


def _whoami(base_url: str, key: str) -> Dict[str, Any]:
    """Liquid Compute's `GET /platform/whoami` for the key."""
    from macrocosmos.post_training._http import check_api_key

    check_api_key(key)  # never into a header it can't go in: errors would show it
    lc_url = context.LC_FOR_GATEWAY.get(base_url)
    if lc_url is None:
        raise CliError(
            f"whoami works with the Macrocosmos gateways; {base_url} isn't one"
        )
    try:
        resp = context.lc_get(lc_url, "/platform/whoami", key)
    except Exception as e:  # noqa: BLE001 - the network, said in one line
        # The error's type only: its text could quote the request, key and all.
        raise CliError(f"couldn't reach {lc_url} ({type(e).__name__})") from None
    if resp.status_code in (401, 403):
        raise CliError("the key was refused: run `mc auth login` again", code=3)
    if not resp.is_success:
        raise CliError(f"whoami failed: {resp.status_code} {resp.text[:200]}")
    return resp.json()


def _show_whoami(out: Output, me: Dict[str, Any], orgs: List[Any], active: Any) -> None:
    def human() -> str:
        about = fields(
            [
                ("Email", me.get("email")),
                ("User", me.get("propel_user_id")),
                (
                    "Org",
                    f"{active.get('name')} ({active.get('org_id')}), {active.get('role')}"
                    if active
                    else me.get("active_org_id"),
                ),
            ]
        )
        rows = [
            [
                o.get("name"),
                o.get("org_id"),
                o.get("role"),
                "yes" if o.get("approved") else "pending",
            ]
            for o in orgs
        ]
        return (
            about
            + "\n\n"
            + table(
                ["ORG", "ORG ID", "ROLE", "APPROVED"],
                rows,
                "Not a member of any org.",
                title=count(len(orgs), "org"),
            )
        )

    out.emit(me, human)


def _interactive() -> bool:
    return sys.stdin.isatty()


def _read_key(out: Output) -> str:
    if _interactive():
        out.note("Paste an API key for your Macrocosmos organization.")
        key = getpass.getpass("API key: ")
    else:  # piped: printf %s "$KEY" | mc auth login
        key = sys.stdin.readline()
    key = key.strip()
    if not key:
        raise CliError("no API key given")
    return key


def _redact(key: Optional[str]) -> Optional[str]:
    if not key:
        return None
    return f"{key[:3]}…{key[-4:]}" if len(key) > 10 else "…"


# --- models ---------------------------------------------------------------------------


def model_list(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training.errors import NotFoundError
    from macrocosmos.post_training.rest_client import fetch_capabilities

    client = context.make_client(args.base_url)
    try:
        models = fetch_capabilities(client._gw).supported_models
    except NotFoundError:
        raise CliError("this gateway doesn't list its base models yet") from None
    finally:
        client.close()
    if args.substring is not None:
        wanted = args.substring.lower()
        models = [m for m in models if wanted in (m.model_name or "").lower()]
        if not models:
            raise CliError(
                f"no model name contains {args.substring!r}; "
                "run 'mc model list' to see every model"
            )
    yes_no = {True: "yes", False: "no"}
    green_red = lambda v: ("green",) if v == "yes" else ("red",)  # noqa: E731
    out.emit(
        {"models": models},
        lambda: table(
            ["MODEL", "MAX CONTEXT", "TRAINABLE", "SAMPLEABLE"],
            [
                [
                    m.model_name,
                    m.max_context_length,
                    yes_no.get(m.trainable),
                    yes_no.get(m.sampleable),
                ]
                for m in models
            ],
            "No base models.",
            styles=[CYAN, None, green_red, green_red],
        ),  # no title, as Tinker's `model list`
    )


# --- sessions and runs --------------------------------------------------------------


def session_list(args: Namespace, out: Output) -> None:
    sessions = _sessions(args, args.state)[: args.limit]
    out.emit(
        {"sessions": sessions},
        lambda: table(
            ["SESSION", "STATE", "BASE MODEL", "TRAINING RUN", "OPENED"]
            + _owner_headers(args),
            [
                [
                    s["session_id"],
                    s["state"],
                    s["base_model"],
                    s["training_run_id"],
                    ago(s["opened_at"]),
                ]
                + _owner_cells(args, s)
                for s in sessions
            ],
            "No sessions.",
            styles=[CYAN, state_style, None, CYAN, ("dim",)],
            title=count(len(sessions), "session"),
        ),
    )


def session_info(args: Namespace, out: Output) -> None:
    client = context.make_client(args.base_url)
    try:
        session = _session_row(
            client._gw.request("GET", f"/sessions/{quote(args.session_id, safe='')}")
        )
    finally:
        client.close()
    out.emit(session, lambda: _session_fields(session))


def run_list(args: Namespace, out: Output) -> None:
    runs = [_run_row(s) for s in _sessions(args, args.state) if s["training_run_id"]]
    runs = runs[: args.limit]
    out.emit(
        {"runs": runs},
        lambda: table(
            ["TRAINING RUN", "STATE", "BASE MODEL", "RANK", "OPENED"]
            + _owner_headers(args),
            [
                [
                    r["training_run_id"],
                    r["state"],
                    r["base_model"],
                    r["lora_rank"],
                    ago(r["opened_at"]),
                ]
                + _owner_cells(args, r)
                for r in runs
            ],
            "No training runs.",
            styles=[CYAN, state_style, None, None, ("dim",)],
            title=count(len(runs), "training run"),
        ),
    )


def run_info(args: Namespace, out: Output) -> None:
    run_id = _run_id(args.run_id)
    client = context.make_client(args.base_url)
    try:
        run = client.create_rest_client().get_training_run(run_id).result()
    finally:
        client.close()
    out.emit(
        run,
        lambda: fields(
            [
                ("Training run", run.training_run_id),
                ("Session", run.session_id),
                ("State", run.state),
                ("Base model", run.base_model),
                ("LoRA rank", run.lora_rank),
                (
                    "Last save" if run.last_sampler_checkpoint else "Opened",
                    when(run.last_request_time),
                ),
                (
                    "Newest checkpoint",
                    run.last_sampler_checkpoint.tinker_path
                    if run.last_sampler_checkpoint
                    else None,
                ),
            ]
        ),
    )


def _sessions(args: Namespace, state: str) -> List[Dict[str, Any]]:
    """The caller's sessions, newest first. The gateway filters `open` or `all`;
    `closed` is filtered here."""
    client = context.make_client(args.base_url)
    try:
        rows = client._gw.request(
            "GET", f"/sessions?state={'open' if state == 'open' else 'all'}"
        )
    finally:
        client.close()
    sessions = [_session_row(r) for r in rows]
    owners = {s["owner_user_id"] for s in sessions}
    if len(owners) > 1 and not getattr(args, "all_owners", False):
        # A staff key sees everyone's sessions: list only the caller's.
        sessions = [s for s in sessions if s["owner_user_id"] == _my_user_id(args)]
    if state != "all":
        sessions = [s for s in sessions if s["state"] == state]
    sessions.sort(key=lambda s: s["opened_at"] or _EPOCH, reverse=True)
    return sessions


def _my_user_id(args: Namespace) -> str:
    from macrocosmos.post_training import credentials
    from macrocosmos.post_training._http import API_KEY_ENV, resolve_base_url

    base_url = resolve_base_url(args.base_url).rstrip("/")
    key = os.environ.get(API_KEY_ENV, "").strip() or credentials.stored_key(base_url)
    if base_url not in context.LC_FOR_GATEWAY or not key:
        raise CliError(
            "this key sees several people's sessions (a staff key); pass "
            "--all-owners to list them all"
        )
    return str(_whoami(base_url, key).get("propel_user_id"))


def _session_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    from macrocosmos.post_training.rest_client import _when, model_id_of

    requirements = raw.get("requirements") or {}
    rank = requirements.get("max_lora_rank")
    return {
        "session_id": raw.get("session_id"),
        "state": raw.get("state"),
        "base_model": raw.get("base_model"),
        "training_run_id": model_id_of(raw["session_id"]) if rank is not None else None,
        "lora_rank": rank,
        "max_output_tokens": requirements.get("max_output_tokens"),
        "opened_at": _when(raw.get("opened_at")),
        "closed_at": _when(raw.get("closed_at")),
        "owner_user_id": raw.get("owner_user_id"),
        "org_id": raw.get("org_id"),
    }


def _owner_headers(args: Namespace) -> List[str]:
    return ["ORG", "OWNER"] if getattr(args, "all_owners", False) else []


def _owner_cells(args: Namespace, row: Dict[str, Any]) -> List[Any]:
    if not getattr(args, "all_owners", False):
        return []
    return [row.get("org_id"), row.get("owner_user_id")]


def _run_row(session: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "training_run_id",
        "session_id",
        "state",
        "base_model",
        "lora_rank",
        "opened_at",
        "closed_at",
        "owner_user_id",
        "org_id",
    )
    return {k: session[k] for k in keys}


def _session_fields(s: Dict[str, Any]) -> str:
    return fields(
        [
            ("Session", s["session_id"]),
            ("State", s["state"]),
            ("Base model", s["base_model"]),
            ("Training run", s["training_run_id"]),
            ("LoRA rank", s["lora_rank"]),
            ("Max output tokens", s["max_output_tokens"]),
            ("Opened", when(s["opened_at"])),
            ("Closed", when(s["closed_at"])),
        ]
    )


def _run_id(value: str) -> str:
    """A training run id, from a run id or its session's id."""
    from macrocosmos.post_training.rest_client import MODEL_ID_SUFFIX, model_id_of

    return value if value.endswith(MODEL_ID_SUFFIX) else model_id_of(value)


# --- checkpoints --------------------------------------------------------------------


def checkpoint_list(args: Namespace, out: Output) -> None:
    if args.run:
        run_ids = [_run_id(args.run)]
    else:  # every training run's, newest runs first
        run_ids = [
            s["training_run_id"] for s in _sessions(args, "all") if s["training_run_id"]
        ]
        run_ids = run_ids[: args.runs]
    client = context.make_client(args.base_url)
    try:
        rest = client.create_rest_client()
        checkpoints = [
            c
            for run_id in run_ids
            for c in rest.list_checkpoints(run_id).result().checkpoints
        ]
    finally:
        client.close()
    # Newest first: an RL run saves an adapter every step, thousands of them.
    checkpoints.sort(key=lambda c: c.time or _EPOCH, reverse=True)
    total = len(checkpoints)
    checkpoints = checkpoints[: args.limit]
    if total > len(checkpoints):
        out.note(
            f"Showing the newest {len(checkpoints)} of {total}; --limit N shows more."
        )
    out.emit(
        {"checkpoints": checkpoints, "total": total},
        lambda: table(
            ["PATH", "SAVED", "SIZE", "EXPIRES"],
            [
                [c.tinker_path, ago(c.time), size(c.size_bytes), ago(c.expires_at)]
                for c in checkpoints
            ],
            "No checkpoints.",
            styles=[CYAN, ("dim",), None, ("dim",)],
            title=f"{count(total, 'checkpoint')}"
            + (
                f", newest {len(checkpoints)} shown" if total > len(checkpoints) else ""
            ),
        ),
    )


def checkpoint_info(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training.rest_client import parse_path

    from macrocosmos.post_training.errors import NotFoundError
    from macrocosmos.post_training.rest_client import _checkpoint

    run_id, checkpoint_id = parse_path(args.path)
    client = context.make_client(args.base_url)
    try:  # this one record, not the run's whole list
        found = _checkpoint(
            client._gw.request(
                "GET",
                f"/models/{quote(run_id, safe='')}/checkpoints/"
                f"{quote(checkpoint_id, safe='/')}",
            )
        )
    except NotFoundError:
        found = None
    finally:
        client.close()
    if found is None:
        raise CliError(
            f"no checkpoint {args.path}: `mc checkpoint list --run {run_id}` lists them"
        )
    out.emit(
        found,
        lambda: fields(
            [
                ("Path", found.tinker_path),
                ("Type", found.checkpoint_type),
                ("Base model", found.base_model),
                ("Saved", when(found.time)),
                ("Size", size(found.size_bytes)),
                ("Expires", when(found.expires_at)),
            ]
        ),
    )


def checkpoint_download(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training.download import download_files
    from macrocosmos.post_training.rest_client import parse_path

    run_id, checkpoint_id = parse_path(args.path)
    target = Path(args.output or f"{run_id}_{checkpoint_id.replace('/', '_')}")
    if target.exists() and any(target.iterdir()) and not args.force:
        raise CliError(f"{target} already has files; pass --force to overwrite them")
    out.note(f"Downloading {args.path} ...")
    client = context.make_client(args.base_url)
    try:
        written = download_files(
            args.path, str(target), client=client, overwrite=args.force
        )
    except FileExistsError as e:
        raise CliError(
            f"{e.filename} appeared while downloading; pass --force to overwrite it"
        ) from None
    finally:
        client.close()
    files = list(written.items())  # only this adapter's files, as verified
    out.emit(
        {
            "path": args.path,
            "output_dir": str(target),
            "files": [{"name": n, "bytes": b} for n, b in files],
        },
        lambda: f"Downloaded {args.path} to {target}/ (sha256 checked):\n"
        + table(
            ["FILE", "SIZE"],
            [[n, size(b)] for n, b in files],
            "(no files)",
            styles=[CYAN, None],
        ),
    )
