"""`mc`: the command line for Macrocosmos post-training. Usage, `--json` and exit
codes are in the README.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Callable, Optional, Sequence

from . import commands
from .output import CliError, Output

EXIT_ERROR, EXIT_AUTH, EXIT_INTERRUPTED = 1, 3, 130


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the CLI with `argv` (default: the command line); return the exit code."""
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--update" in argv:  # `mc --update`: the same as `mc update`
        i = argv.index("--update")
        if all(a.startswith("-") for a in argv[:i]):  # before any command
            argv = ["update"] + argv[:i] + argv[i + 1 :]
    if not argv:
        parser.print_help()
        return 0
    args = parser.parse_args(argv)  # bad usage: argparse prints it and exits 2
    args.json = getattr(args, "json", False)
    args.base_url = getattr(args, "base_url", None)
    out = Output(as_json=args.json)
    handler = getattr(args, "handler", None)
    if handler is None:  # options but no command: `mc --json`
        parser.print_help(sys.stderr)
        return 2
    try:
        handler(args, out)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return EXIT_INTERRUPTED
    except CliError as e:
        if str(e):  # an empty one has said everything already (a group's help)
            out.error(e)
        return e.code
    except Exception as e:  # noqa: BLE001 - every failure ends as one line and an exit code
        out.error(e)
        return EXIT_AUTH if _is_auth(e) else EXIT_ERROR
    return 0


def run() -> None:
    """The console script's entry point."""
    sys.exit(main())


def _is_auth(error: BaseException) -> bool:
    from macrocosmos.post_training.errors import (
        AuthenticationError,
        PermissionDeniedError,
    )

    return isinstance(error, (AuthenticationError, PermissionDeniedError))


class _Help(argparse.RawDescriptionHelpFormatter):
    """argparse's help, without the bare `COMMAND` line it prints above the list
    of commands."""

    def _format_action(self, action: argparse.Action) -> str:
        text = super()._format_action(action)
        if isinstance(action, argparse._SubParsersAction):
            text = text.split("\n", 1)[-1]
        return text


def _needs_a_command(p: argparse.ArgumentParser) -> Callable[..., None]:
    """A group run without its command (`mc run`): its help on stderr, and bad
    usage (exit 2), so a script can tell it from a result."""

    def handler(args: argparse.Namespace, out: Any) -> None:
        p.print_help(sys.stderr)
        raise CliError("", code=2)  # the help says it all: just the exit code

    return handler


def build_parser() -> argparse.ArgumentParser:
    # --json and --base-url work before or after the command (`mc --json
    # run list` and `mc run list --json`): every parser has them, with
    # SUPPRESS so a subcommand's default doesn't hide the root's value.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json", action="store_true", default=argparse.SUPPRESS, help="print JSON"
    )
    common.add_argument(
        "--base-url",
        default=argparse.SUPPRESS,
        metavar="URL",
        help="the gateway (default: MACROCOSMOS_POST_TRAINING_BASE_URL, else Macrocosmos)",
    )

    parser = argparse.ArgumentParser(
        prog="mc",
        description="Macrocosmos post-training CLI.",
        formatter_class=_Help,
        parents=[common],
    )
    # No set_defaults for --json/--base-url here: `parents` shares one option
    # object with every subcommand, so a default set here would be set there
    # too, and a subcommand would reset a value given before it. main() fills
    # them in after parsing.
    groups = parser.add_subparsers(title="commands", metavar="COMMAND")

    def command(
        sub: "argparse._SubParsersAction[argparse.ArgumentParser]",
        name: str,
        run: Callable[..., None],
        help: str,
    ) -> argparse.ArgumentParser:
        p = sub.add_parser(
            name, parents=[common], help=help, description=help, formatter_class=_Help
        )
        p.set_defaults(handler=run)
        return p

    def group(
        name: str, help: str
    ) -> "argparse._SubParsersAction[argparse.ArgumentParser]":
        p = groups.add_parser(
            name, parents=[common], help=help, description=help, formatter_class=_Help
        )
        p.set_defaults(handler=_needs_a_command(p))
        return p.add_subparsers(title="commands", metavar="COMMAND")

    command(groups, "version", commands.version, "print the version")
    p = command(
        groups,
        "update",
        commands.update,
        "update macrocosmos to the newest release, or install a given version "
        "(also: mc --update)",
    )
    p.add_argument(
        "version",
        nargs="?",
        help="a version to install, newer or older (default: the newest)",
    )
    p.add_argument(
        "--check", action="store_true", help="only say whether a newer one exists"
    )
    p.add_argument(
        "--pre",
        action="store_true",
        help="include pre-releases (on already when this copy is one)",
    )
    p.add_argument("-y", "--yes", action="store_true", help="don't ask before updating")

    auth = group("auth", "log in with an API key, log out, check")
    login = command(
        auth,
        "login",
        commands.auth_login,
        "check an API key and save it for this gateway",
    )
    login.add_argument(
        "api_key",
        nargs="?",
        metavar="API_KEY",
        help="the key (visible in your shell history and to other local users "
        "in the process list: prefer pasting it when asked, or piping it in)",
    )
    login.add_argument(
        "--force", action="store_true", help="replace a saved key without asking"
    )
    command(
        auth, "logout", commands.auth_logout, "remove the key saved for this gateway"
    )
    command(
        auth, "status", commands.auth_status, "which key is used, and whether it works"
    )
    command(auth, "whoami", commands.auth_whoami, "who the key belongs to, and its org")

    model = group("model", "the base models you can train")
    p = command(
        model, "list", commands.model_list, "list the base models sessions can open on"
    )
    p.add_argument(
        "substring",
        nargs="?",
        help="only the models whose name contains it, ignoring case",
    )

    states = ("open", "closed", "all")
    session = group("session", "your sessions (one per training run or sampler)")
    p = command(
        session, "list", commands.session_list, "list your sessions, newest first"
    )
    p.add_argument(
        "--state", choices=states, default="all", help="which sessions (default all)"
    )
    p.add_argument(
        "--limit", type=_positive, default=20, help="newest first (default 20)"
    )
    p = command(session, "info", commands.session_info, "show one session")
    p.add_argument("session_id", help="a session id (pts-...)")

    run = group("run", "your training runs")
    p = command(run, "list", commands.run_list, "list your training runs, newest first")
    p.add_argument(
        "--state", choices=states, default="all", help="which runs (default all)"
    )
    p.add_argument(
        "--limit", type=_positive, default=20, help="newest first (default 20)"
    )
    p = command(run, "info", commands.run_info, "show one training run")
    p.add_argument("run_id", help="a training run id, or its session id")

    checkpoint = group("checkpoint", "saved adapters and states (mc:// paths)")
    p = command(
        checkpoint, "list", commands.checkpoint_list, "list saved adapters and states"
    )
    p.add_argument(
        "--run",
        metavar="RUN_ID",
        help="one training run's (default: your newest runs')",
    )
    p.add_argument(
        "--limit", type=_positive, default=20, help="newest first (default 20)"
    )
    p.add_argument(
        "--runs",
        type=_positive,
        default=10,
        metavar="N",
        help="without --run: how many runs (default 10)",
    )
    p = command(
        checkpoint, "info", commands.checkpoint_info, "show one saved adapter or state"
    )
    p.add_argument(
        "path", metavar="MC_PATH", help="e.g. mc://RUN_ID/adapters/rollout-3"
    )
    p = command(
        checkpoint,
        "download",
        commands.checkpoint_download,
        "download a saved adapter's files",
    )
    p.add_argument("path", metavar="MC_PATH", help="an adapter's mc:// path")
    p.add_argument(
        "-o", "--output", metavar="DIR", help="where to (default: ./<run>_<checkpoint>)"
    )
    p.add_argument(
        "--force", action="store_true", help="write into a directory that has files"
    )
    p = command(
        checkpoint,
        "upload",
        commands.checkpoint_upload,
        "upload a LoRA adapter trained elsewhere, to start a session from",
    )
    p.add_argument(
        "dir",
        metavar="DIR",
        nargs="?",
        help="a folder with one PEFT adapter in it, e.g. from Tinker",
    )
    p.add_argument(
        "--weights",
        metavar="FILE",
        help="instead of DIR, with --config: the adapter's .safetensors file",
    )
    p.add_argument(
        "--config",
        metavar="FILE",
        help="instead of DIR, with --weights: the adapter's config (.json)",
    )
    p.add_argument(
        "--base-model",
        metavar="MODEL",
        help="the base model it was trained on (default: the one its config names)",
    )
    p = command(
        checkpoint,
        "push-hf",
        commands.checkpoint_push_hf,
        "upload a saved adapter to the Hugging Face Hub as a PEFT adapter",
    )
    p.add_argument("path", metavar="MC_PATH", help="an adapter's mc:// path")
    p.add_argument(
        "-r",
        "--repo",
        metavar="REPO_ID",
        help="Hugging Face repo id (e.g. username/my-lora-adapter); "
        "default: derived from the run",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="create or upload to a public repo (default: private)",
    )
    p.add_argument("--revision", help="the branch to upload to (optional)")
    p.add_argument("--commit-message", help="the upload's commit message (optional)")
    p.add_argument(
        "--create-pr",
        action="store_true",
        help="open a pull request instead of pushing to the branch",
    )
    p.add_argument(
        "--allow-pattern",
        dest="allow_patterns",
        action="append",
        metavar="PATTERN",
        help="only upload files matching it (repeatable)",
    )
    p.add_argument(
        "--ignore-pattern",
        dest="ignore_patterns",
        action="append",
        metavar="PATTERN",
        help="skip files matching it (repeatable)",
    )
    p.add_argument(
        "--no-model-card",
        action="store_true",
        help="don't write a README.md model card",
    )
    return parser


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value
