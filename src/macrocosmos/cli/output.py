"""What the CLI prints: data on stdout (a table, or JSON with --json), messages
and errors on stderr, so `mc ... --json | jq` always gets clean JSON."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

# ANSI styles. Used only on a terminal: pipes, files and --json stay plain.
# NO_COLOR turns colour off, FORCE_COLOR on (https://no-color.org).
_CODES = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "cyan": "36",
}
# Colours for the states the gateway reports: sessions, then base models.
STATE_STYLES = {
    "open": ("green",),
    "closed": ("dim",),
    "warm": ("green",),
    "cold": ("yellow",),
    "retired": ("red",),
}
Style = Union[None, Tuple[str, ...], Callable[[Any], Optional[Tuple[str, ...]]]]


def color_enabled(stream: Any = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    stream = stream or sys.stdout
    return (
        bool(getattr(stream, "isatty", lambda: False)())
        and os.environ.get("TERM") != "dumb"
    )


def paint(text: str, *styles: str, stream: Any = None) -> str:
    if not styles or not text or not color_enabled(stream):
        return text
    codes = ";".join(_CODES[s] for s in styles)
    return f"\x1b[{codes}m{text}\x1b[0m"


def state_style(value: Any) -> Optional[Tuple[str, ...]]:
    return STATE_STYLES.get(str(value))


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
            print(
                f"{paint('Error:', 'red', 'bold', stream=sys.stderr)} {_printable(error)}",
                file=sys.stderr,
            )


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


def _printable(value: Any) -> str:
    """Text from the service, with control characters shown escaped (`\\x1b`),
    so a name can't move the cursor or recolour the terminal or a log."""
    text = str(value)
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in text)


def table(
    headers: Sequence[str],
    rows: List[Sequence[Any]],
    empty: str,
    *,
    styles: Optional[Sequence[Style]] = None,
    title: Optional[str] = None,
) -> str:
    """Aligned columns, a bold header, and a style per column: a tuple of styles,
    or a function of the cell's value. Padding is measured before colouring."""
    if not rows:
        return empty
    text = [["-" if c in (None, "") else _printable(c) for c in r] for r in rows]
    widths = [
        max([len(str(h))] + [len(r[i]) for r in text]) for i, h in enumerate(headers)
    ]
    styles = list(styles or []) + [None] * (len(headers) - len(styles or []))
    lines = [] if title is None else [paint(title, "bold")]
    lines.append(
        "  ".join(
            paint(str(h).ljust(w), "bold") for h, w in zip(headers, widths)
        ).rstrip()
    )
    for raw, cells in zip(rows, text):
        out = []
        for value, cell, width, style in zip(raw, cells, widths, styles):
            chosen = style(value) if callable(style) else style
            out.append(paint(cell.ljust(width), *(chosen or ())))
        lines.append("  ".join(out).rstrip())
    return "\n".join(lines)


def fields(pairs: Sequence[Sequence[Any]]) -> str:
    """`label: value` lines, labels aligned and bold."""
    width = max(len(str(label)) for label, _ in pairs)
    return "\n".join(
        f"{paint(f'{label}:'.ljust(width + 1), 'bold')} "
        f"{'-' if value in (None, '') else _printable(value)}"
        for label, value in pairs
    )


def ago(value: Optional[datetime], now: Optional[datetime] = None) -> str:
    """`3 hours ago`, or `in 6 days` for a time to come."""
    if value is None:
        return "-"
    now = now or datetime.now(timezone.utc)
    seconds = (now - value).total_seconds()
    future, seconds = seconds < 0, abs(seconds)
    for unit, size_s in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if seconds >= size_s:
            n = int(seconds // size_s)
            span = f"{n} {unit}{'' if n == 1 else 's'}"
            return f"in {span}" if future else f"{span} ago"
    return "in under a minute" if future else "just now"


def count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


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
