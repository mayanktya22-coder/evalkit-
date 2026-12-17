"""Retry helper with exponential backoff for 429 and 5xx responses."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

RETRYABLE_STATUS = {429}


def is_retryable_status(status: int | None) -> bool:
    """Return True for HTTP 429 and any 5xx status."""
    if status is None:
        return False
    return status in RETRYABLE_STATUS or 500 <= status <= 599


def get_status_code(error: BaseException) -> int | None:
    """Read an HTTP status code from common SDK and HTTP exceptions."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    return int(status) if isinstance(status, int) else None


def call_with_retry(
    func: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    on_attempt: Callable[[], None] | None = None,
) -> T:
    """Call func and retry on 429/5xx with exponential backoff.

    on_attempt runs before every attempt. If it raises, the error
    propagates and no retry happens.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    last_error: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        if on_attempt is not None:
            on_attempt()
        try:
            return func()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last_error = exc
            if not is_retryable_status(get_status_code(exc)) or attempt == max_attempts:
                raise
            sleep(min(max_delay, base_delay * (2 ** (attempt - 1))))

    assert last_error is not None
    raise last_error
