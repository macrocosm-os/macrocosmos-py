"""Errors, named like Tinker's so `except tinker.NotFoundError` ports unchanged."""

from __future__ import annotations

from typing import Any, Callable, Coroutine, NoReturn, Optional

from macrocosmos.types._exceptions import MacrocosmosError


class PostTrainingError(MacrocosmosError):
    """Base class for every error raised by `macrocosmos.post_training`."""


class APIError(PostTrainingError):
    """Base class of the errors from talking to the gateway, as on Tinker
    (`except tinker.APIError`)."""


class APIConnectionError(APIError):
    """The gateway could not be reached."""


class APITimeoutError(APIError, TimeoutError):
    """A future did not resolve within its timeout."""


class APIStatusError(APIError):
    """The gateway answered with an error status."""

    status_code: int = 0

    def __init__(self, message: str, *, status_code: int, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class BadRequestError(APIStatusError):
    status_code = 400


class AuthenticationError(APIStatusError):
    status_code = 401


class PermissionDeniedError(APIStatusError):
    status_code = 403


class NotFoundError(APIStatusError):
    status_code = 404


class ConflictError(APIStatusError):
    """The session is closed, or its model failed to build."""

    status_code = 409


class ResultGoneError(APIStatusError):
    """A result the gateway already returned once and has since released: that
    answer was lost on the way and can't be read back. A sample isn't sent
    again on its own (a new one is charged and differs); send it again to
    buy a new one."""

    status_code = 410


class PayloadTooLargeError(APIStatusError):
    """A request body was over the gateway's size limit."""

    status_code = 413


class UnprocessableEntityError(APIStatusError):
    status_code = 422


class RateLimitError(APIStatusError):
    status_code = 429


class InternalServerError(APIStatusError):
    status_code = 500


class NotSupportedError(PostTrainingError, NotImplementedError):
    """A Tinker feature Macrocosmos doesn't offer yet."""


def no_tokenizer(base_model: str) -> PostTrainingError:
    """The gateway named no tokenizer for `base_model`: raised rather than guessing
    one from the model's name, which could load one that doesn't match the model."""
    return PostTrainingError(f"the gateway names no tokenizer for {base_model!r}")


def refused_field(e: Any, field: str) -> bool:
    """Whether a 422 is the gateway refusing `field` as unknown (an older build):
    FastAPI's structured `extra_forbidden` for exactly that field."""
    body = getattr(e, "body", None)
    detail = body.get("detail") if isinstance(body, dict) else None
    return isinstance(detail, list) and any(
        isinstance(d, dict)
        and d.get("type") == "extra_forbidden"
        and list(d.get("loc") or [])[-1:] == [field]
        for d in detail
    )


def refuse_options(where: str, **options: Any) -> None:
    """Refuse Tinker options this SDK doesn't support yet, rather than ignore
    them. An option left at its default (None, False, an empty dict) asks for
    nothing and passes."""
    given = [
        name
        for name, value in options.items()
        if value is not None and value is not False and not (value == {})
    ]
    if given:
        verb = "is" if len(given) == 1 else "are"
        raise NotSupportedError(f"{where}: {', '.join(given)} {verb} not supported yet")


def unsupported(what: str) -> Callable[..., NoReturn]:
    """A method Tinker has and Macrocosmos doesn't yet: it raises, naming `what`."""

    def method(*_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(f"{what} is not supported yet")

    return method


def unsupported_async(what: str) -> Callable[..., Coroutine[Any, Any, NoReturn]]:
    """The async form of `unsupported`: raises when awaited, as Tinker's would."""

    async def method(*_: Any, **__: Any) -> NoReturn:
        raise NotSupportedError(f"{what} is not supported yet")

    return method


class RequestFailedError(PostTrainingError):
    """A queued job (training op or sampling request) finished in failure. As on
    Tinker, this is not an `APIError`: the request reached the platform, and
    the job itself failed."""

    def __init__(
        self, message: str, *, handle: Optional[str] = None, retryable: bool = False
    ) -> None:
        super().__init__(message)
        self.handle = handle
        self.retryable = retryable
        """True when the failure was on the platform's side (a sampler restarting,
        a connection reset), so sending the same request again can work."""
        self.request_id = handle or ""
        """Tinker's name for the job's id (`handle`)."""
        self.category = "server" if retryable else "unknown"
        """Tinker's `RequestErrorCategory` value: `server` when retryable."""


class BillingError(APIStatusError):
    """402: the account can't pay for this (out of credit)."""

    status_code = 402


_BY_STATUS = {
    400: BadRequestError,
    402: BillingError,
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: ConflictError,
    410: ResultGoneError,
    413: PayloadTooLargeError,
    422: UnprocessableEntityError,
    429: RateLimitError,
}


def error_for_status(status: int, message: str, body: Any = None) -> APIStatusError:
    cls = _BY_STATUS.get(status) or (
        InternalServerError if status >= 500 else APIStatusError
    )
    return cls(message, status_code=status, body=body)
