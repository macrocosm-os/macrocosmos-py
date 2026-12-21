"""The `mc` commands. Each one imports the SDK only when it runs."""

from __future__ import annotations

import getpass
import os
import sys
from argparse import Namespace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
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
    to_json,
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


def update(args: Namespace, out: Output) -> None:
    from macrocosmos import __version__ as current

    from . import update as up

    pre = up.wants_pre(current, args.pre)
    try:
        data = up.fetch_releases()
    except Exception as e:  # noqa: BLE001 - offline, PyPI down: say so in one line
        raise CliError(f"couldn't check PyPI for a newer version: {e}") from None
    if args.version:  # a given version, newer or older
        target = up.release(data, args.version)
        if target is None:
            raise CliError(f"macrocosmos {args.version} isn't on PyPI")
        pre = pre or up.is_prerelease(target)
        current_is_target = up.same(target, current)
    else:
        target = up.newest(data, pre)
        current_is_target = target is None or not up.is_newer(target, current)
    if current_is_target:
        out.emit(
            {"current": current, "latest": target, "updated": False},
            lambda: f"macrocosmos {current} is already installed.",
        )
        return
    install = up.detect(target, pre, newest=not args.version)
    result = {
        "current": current,
        "latest": target,
        "install": install.kind,
        "command": install.command,
        "updated": False,
    }
    if args.check or install.command is None:
        # Only asked, or not ours to change: say what to run.
        how = " ".join(install.command) if install.command else install.advice
        out.emit(
            {**result, "advice": install.advice},
            lambda: f"macrocosmos {current} -> {target} is available. To update: {how}",
        )
        return
    command = " ".join(install.command)
    if not args.yes:
        if not _interactive():
            raise CliError(
                f"{current} -> {target} is available; pass --yes to run: {command}"
            )
        # The question goes to stderr, as every message does: stdout is data.
        print(
            f"Update {current} -> {target} with: {command}\nProceed? [Y/n] ",
            end="",
            file=sys.stderr,
            flush=True,
        )
        answer = input()
        if answer.strip().lower() not in ("", "y", "yes"):
            raise CliError("not updated", code=1)
    out.note(f"Updating {current} -> {target} ({install.kind})...")
    code = up.run(install.command, quiet=args.json)
    if code != 0:
        raise CliError(f"the update failed (exit {code}): {command}")
    now = up.installed_version()
    if now is not None and not up.same(now, target):
        # e.g. a uv tool pinned to an exact version: upgrade leaves it there.
        raise CliError(
            f"the update ran, but {now} is still installed; to install {target}: "
            + (
                f'uv tool install --reinstall "macrocosmos=={target}"'
                if install.kind == "uv tool"
                else install.advice
            )
        )
    out.emit(
        {**result, "updated": True},
        lambda: f"Updated to macrocosmos {target}. Run mc version to check.",
    )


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
        client._gw.request("GET", "/client/config", retries=1, pause_on_billing=False)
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
        {"base_url": base_url, "credentials_file": str(path)},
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
            client._gw.request(
                "GET", "/client/config", retries=1, pause_on_billing=False
            )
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
        fix = (
            f"replace or unset {API_KEY_ENV}"
            if source == "environment"
            else "run `mc auth login` with a valid key"
        )
        raise CliError(f"the {source}'s key was refused: {fix}", code=3)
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
        from macrocosmos.post_training._http import API_KEY_ENV

        fix = (
            f"replace or unset {API_KEY_ENV}"
            if os.environ.get(API_KEY_ENV, "").strip()
            else "run `mc auth login` with a valid key"
        )
        raise CliError(f"the key was refused: {fix}", code=3)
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


# Where a user creates an API key (the Macrocosmos platform, after signing in).
KEYS_URL = "https://platform.macrocosmos.ai"


def _read_key(out: Output) -> str:
    if _interactive():
        out.note(
            "Paste an API key for your Macrocosmos organization.\n"
            f"Don't have one? Create it at {KEYS_URL}"
        )
        key = getpass.getpass("API key: ")
    else:  # piped: printf %s "$KEY" | mc auth login
        key = sys.stdin.readline()
    key = key.strip()
    if not key:
        raise CliError("no API key given", code=3)
    return key


def _redact(key: Optional[str]) -> Optional[str]:
    if not key:
        return None
    return f"{key[:3]}…{key[-4:]}" if len(key) > 10 else "…"


# --- models ---------------------------------------------------------------------------


def model_list(args: Namespace, out: Output) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from macrocosmos.post_training.errors import NotFoundError
    from macrocosmos.post_training.rest_client import fetch_capabilities, fetch_prices

    client = context.make_client(args.base_url)
    try:
        # The catalog and the prices are two routes: fetched at once, joined here.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(fetch_prices, client._gw)
            try:
                models = fetch_capabilities(client._gw).supported_models
            except NotFoundError:
                raise CliError(
                    "this gateway doesn't list its base models yet"
                ) from None
            prices = _prices_or_why(pending)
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
    headers = ["MODEL", "MAX CONTEXT", "TRAINABLE", "SAMPLEABLE"]
    styles: List[Any] = [CYAN, None, green_red, green_red]
    by_model: Dict[str, Dict[str, Any]] = {}
    shown = prices != "no route"  # a gateway without the prices route: no columns
    if shown:
        headers += [title for _, title in PRICE_KINDS]
        styles += [None] * len(PRICE_KINDS)
        if not isinstance(prices, str):
            by_model = {p.model_id: p.prices for p in prices.models}

    def row(m: Any) -> List[Any]:
        cells = [
            m.model_name,
            m.max_context_length,
            yes_no.get(m.trainable),
            yes_no.get(m.sampleable),
        ]
        if shown:
            if isinstance(prices, str):  # couldn't be fetched
                cells += ["---"] * len(PRICE_KINDS)
            else:
                kinds = by_model.get(m.model_name or "", {})
                cells += [_price(kinds.get(kind)) for kind, _ in PRICE_KINDS]
        return cells

    def human() -> str:
        # no title, as Tinker's `model list`
        return table(
            headers, [row(m) for m in models], "No base models.", styles=styles
        )

    out.emit(
        {
            "models": models,
            "prices": None if isinstance(prices, str) else prices,
        },
        human,
    )


# The token kinds `mc model list` shows a price for, and their column titles.
PRICE_KINDS = (
    ("sample", "SAMPLE"),
    ("training", "TRAIN"),
    ("prefill", "PREFILL"),
    ("prefill_cached", "CACHED"),
)


def _prices_or_why(pending: Any) -> Any:
    """The prices, or why not: "no route" (a gateway without it), "failed"."""
    from macrocosmos.post_training.errors import NotFoundError

    try:
        return pending.result()
    except NotFoundError:
        return "no route"
    except Exception:  # noqa: BLE001 - the catalog still prints; prices show ---
        return "failed"


def _price(value: Any) -> str:
    """A price as the platform states it ("0.16500000"), shortened: "$0.165"
    (USD per million tokens). None is "n/a": that kind isn't billable, which
    isn't the same as a price of $0."""
    if value is None:
        return "n/a"
    try:
        text = format(Decimal(str(value)).normalize(), "f")
    except (InvalidOperation, ValueError):
        return str(value)
    return f"${text}"


# --- sessions and runs --------------------------------------------------------------


def session_list(args: Namespace, out: Output) -> None:
    sessions = _sessions(args, args.state)[: args.limit]
    mixed = _mixed(sessions)
    named = _named(sessions)
    out.emit(
        {"sessions": sessions},
        lambda: table(
            ["SESSION"]
            + _name_headers(named)
            + ["STATE", "BASE MODEL", "TRAINING RUN", "OPENED"]
            + _owner_headers(mixed),
            [
                [s["session_id"]]
                + _name_cells(named, s)
                + [
                    s["state"],
                    s["base_model"],
                    s["training_run_id"],
                    ago(s["opened_at"]),
                ]
                + _owner_cells(mixed, s)
                for s in sessions
            ],
            "No sessions.",
            styles=[CYAN] + _name_styles(named) + [state_style, None, CYAN, ("dim",)],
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
    mixed = _mixed(runs)
    named = _named(runs)
    out.emit(
        {"runs": runs},
        lambda: table(
            ["TRAINING RUN"]
            + _name_headers(named)
            + ["STATE", "BASE MODEL", "RANK", "OPENED"]
            + _owner_headers(mixed),
            [
                [r["training_run_id"]]
                + _name_cells(named, r)
                + [
                    r["state"],
                    r["base_model"],
                    r["lora_rank"],
                    ago(r["opened_at"]),
                ]
                + _owner_cells(mixed, r)
                for r in runs
            ],
            "No training runs.",
            styles=[CYAN] + _name_styles(named) + [state_style, None, None, ("dim",)],
            title=count(len(runs), "training run"),
        ),
    )


def run_info(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training.rest_client import session_id_of

    run_id = _run_id(args.run_id)
    client = context.make_client(args.base_url)
    try:
        session_id = session_id_of(run_id)
        if session_id:  # as run list decides: a sampler's session trains nothing
            session = _session_row(
                client._gw.request("GET", f"/sessions/{quote(session_id, safe='')}")
            )
            if session["training_run_id"] is None:
                raise CliError(
                    f"{args.run_id} is a sampling session, not a training run"
                )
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
                    # The newest save's time, else when the session opened.
                    "Last save"
                    if run.last_checkpoint or run.last_sampler_checkpoint
                    else "Opened",
                    when(run.last_request_time),
                ),
                (
                    "Newest adapter",
                    run.last_sampler_checkpoint.tinker_path
                    if run.last_sampler_checkpoint
                    else None,
                ),
                (
                    "Newest state",
                    run.last_checkpoint.tinker_path if run.last_checkpoint else None,
                ),
            ]
        ),
    )


def _sessions(args: Namespace, state: str) -> List[Dict[str, Any]]:
    """The caller's sessions, newest first. The gateway filters `open` or `all`;
    `closed` is filtered here, and so is `--name`, which an older gateway would
    ignore: each of its words somewhere in the name, ignoring case, as the
    gateway's own search matches."""
    client = context.make_client(args.base_url)
    try:
        rows = client._gw.request(
            "GET", f"/sessions?state={'open' if state == 'open' else 'all'}"
        )
    finally:
        client.close()
    sessions = [_session_row(r) for r in rows]
    if state != "all":
        sessions = [s for s in sessions if s["state"] == state]
    words = (getattr(args, "name", None) or "").casefold().split()
    if words:
        sessions = [
            s
            for s in sessions
            if all(w in (s["display_name"] or "").casefold() for w in words)
        ]
    sessions.sort(key=lambda s: s["opened_at"] or _EPOCH, reverse=True)
    return sessions


def _session_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    from macrocosmos.post_training.rest_client import _when, model_id_of

    requirements = raw.get("requirements") or {}
    rank = requirements.get("max_lora_rank")
    return {
        "session_id": raw.get("session_id"),
        "display_name": raw.get("display_name"),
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


def _mixed(rows: List[Dict[str, Any]]) -> bool:
    """Whether the rows belong to more than one person: only some keys see
    others' sessions, and then each row says whose it is."""
    return len({r.get("owner_user_id") for r in rows}) > 1


def _owner_headers(mixed: bool) -> List[str]:
    return ["ORG", "OWNER"] if mixed else []


def _owner_cells(mixed: bool, row: Dict[str, Any]) -> List[Any]:
    return [row.get("org_id"), row.get("owner_user_id")] if mixed else []


# A NAME cell's widest, so one long name doesn't push the table off the screen.
_NAME_WIDTH = 32


def _named(rows: List[Dict[str, Any]]) -> bool:
    """Whether any row has a display name: only then is there a NAME column."""
    return any(r.get("display_name") for r in rows)


def _name_headers(named: bool) -> List[str]:
    return ["NAME"] if named else []


def _name_cells(named: bool, row: Dict[str, Any]) -> List[Any]:
    if not named:
        return []
    name = row.get("display_name")
    if name and len(name) > _NAME_WIDTH:
        name = name[: _NAME_WIDTH - 1] + "…"
    return [name]


def _name_styles(named: bool) -> List[Any]:
    return [("bold",)] if named else []


def _run_row(session: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "training_run_id",
        "session_id",
        "display_name",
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
            ("Name", s["display_name"]),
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
    runs: List[Dict[str, Any]] = []
    if args.run:
        run_ids = [_run_id(args.run)]
    else:  # every training run's, newest runs first
        runs = [s for s in _sessions(args, "all") if s["training_run_id"]][: args.runs]
        run_ids = [r["training_run_id"] for r in runs]
    whose = {r["training_run_id"]: r for r in runs}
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
    # Whose each one is, when they aren't all one person's.
    from macrocosmos.post_training.rest_client import parse_path

    owners = [whose.get(parse_path(c.tinker_path)[0], {}) for c in checkpoints]
    mixed = _mixed(runs)
    rows = [
        {
            **to_json(c),
            "org_id": o.get("org_id"),
            "owner_user_id": o.get("owner_user_id"),
        }
        if mixed
        else c
        for c, o in zip(checkpoints, owners)
    ]
    out.emit(
        {"checkpoints": rows, "total": total},
        lambda: table(
            ["PATH", "TYPE", "SAVED", "SIZE", "EXPIRES"] + _owner_headers(mixed),
            [
                [
                    c.tinker_path,
                    c.checkpoint_type,
                    ago(c.time),
                    size(c.size_bytes),
                    _expires(c, ago),
                ]
                + _owner_cells(mixed, o)
                for c, o in zip(checkpoints, owners)
            ],
            "No checkpoints.",
            styles=[CYAN, None, ("dim",), None, ("dim",)],
            title=f"{count(total, 'checkpoint')}"
            + (
                f", newest {len(checkpoints)} shown" if total > len(checkpoints) else ""
            ),
        ),
    )


def checkpoint_info(args: Namespace, out: Output) -> None:
    from macrocosmos.post_training.rest_client import parse_path

    run_id, _ = parse_path(args.path)
    client = context.make_client(args.base_url)
    try:
        # The run's list: a plain read. The single-record route is the one
        # saves are polled on, and it keeps an open session alive.
        listed = (
            client.create_rest_client().list_checkpoints(run_id).result().checkpoints
        )
    finally:
        client.close()
    found = next((c for c in listed if c.tinker_path == args.path.rstrip("/")), None)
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
                ("Expires", _expires(found, when)),
            ]
        ),
    )


def checkpoint_push_hf(args: Namespace, out: Output) -> None:
    from .hub import push_to_hub

    out.note(f"Uploading {args.path} to the Hugging Face Hub ...")
    client = context.make_client(args.base_url)
    try:
        repo_id, revision, public = push_to_hub(
            client,
            args.path,
            args.repo,
            private=not args.public,
            revision=args.revision,
            commit_message=args.commit_message,
            create_pr=args.create_pr,
            allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns,
            add_model_card=not args.no_model_card,
        )
    finally:
        client.close()
    result: Dict[str, Any] = {"checkpoint_path": args.path, "repo_id": repo_id}
    if revision is not None:
        result["revision"] = revision
    result["public"] = public  # the repo's, which an existing one keeps
    out.emit(
        result,
        lambda: fields(
            [
                ("Checkpoint path", args.path),
                ("Repo ID", repo_id),
                ("Revision", revision),
                ("Public", "yes" if public else "no"),
                ("URL", f"https://huggingface.co/{repo_id}"),
            ]
        ),
    )


def _expires(checkpoint: Any, show: Callable[[Optional[datetime]], str]) -> str:
    """When a save expires: a state (`training`) is kept until its model is deleted."""
    if checkpoint.expires_at is None and checkpoint.checkpoint_type == "training":
        return "never"
    return show(checkpoint.expires_at)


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
