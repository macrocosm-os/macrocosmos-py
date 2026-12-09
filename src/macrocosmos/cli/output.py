"""What the CLI prints: data on stdout (a table, or JSON with --json), messages
and errors on stderr, so `macrocosmos ... --json | jq` always gets clean JSON."""

from __future__ import annotations

import dataclasses
import json
import sys
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Sequence


class CliError(Exception):
    """A failure the CLI explains in one line, with its exit code."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


class Output:
    def __init__(self, as_json: bool) -> None:
        self.as_json = as_json

    def emit(self, payload: Any, human: Callable[[], str]) -> None:
        """Print a command's result: `payload` as JSON, or `human()` as text."""
        if self.as_json:
            print(json.dumps(to_json(payload), indent=2))
        else:
            text = human()
            if text:
                print(text)

    def note(self, message: str) -> None:
        """A message for the person at the terminal, never part of the data."""
        print(message, file=sys.stderr)

    def error(self, error: BaseException) -> None:
        if self.as_json:
            body = {
                "type": type(error).__name__,
                "status": getattr(error, "status_code", None),
                "message": str(error),
            }
            print(json.dumps({"error": body}), file=sys.stderr)
        else:
            print(f"Error: {error}", file=sys.stderr)


def to_json(value: Any) -> Any:
    """Dataclasses, datetimes and containers as plain JSON values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: to_json(getattr(value, f.name)) for f in dataclasses.fields(value)
        }
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    return value


def table(headers: Sequence[str], rows: List[Sequence[Any]], empty: str) -> str:
    if not rows:
        return empty
    cells = [[str(c) for c in headers]] + [
        ["-" if c in (None, "") else str(c) for c in r] for r in rows
    ]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    lines = [
        "  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in cells
    ]
    return "\n".join(lines)


def fields(pairs: Sequence[Sequence[Any]]) -> str:
    """`label: value` lines, labels aligned."""
    width = max(len(str(label)) for label, _ in pairs)
    return "\n".join(
        f"{str(label) + ':':<{width + 1}} {'-' if value in (None, '') else value}"
        for label, value in pairs
    )


def when(value: Optional[datetime]) -> str:
    if value is None:
        return "-"
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%d %H:%M UTC")


def size(n: Optional[int]) -> str:
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return f"{n} B"
