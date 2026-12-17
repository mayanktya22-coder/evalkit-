"""Tests for retry with exponential backoff."""

from typing import Any

import pytest

from evalkit.clients.retry import call_with_retry, is_retryable_status


class FakeHTTPError(Exception):
    """Error with an HTTP status code, like the SDK errors."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class FakeResponseError(Exception):
    """Error that carries a response object, like httpx."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.response: Any = type("Response", (), {"status_code": status_code})()


def test_status_predicate() -> None:
    """429 and 5xx retry; 4xx (other than 429) and None do not."""
    assert is_retryable_status(429)
    assert is_retryable_status(500)
    assert is_retryable_status(503)
    assert not is_retryable_status(400)
    assert not is_retryable_status(404)
    assert not is_retryable_status(None)


def test_success_first_try() -> None:
    """No sleep and one call when the first attempt works."""
    delays: list[float] = []
    calls = 0

    def func() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    result = call_with_retry(func, sleep=delays.append)

    assert result == "ok"
    assert calls == 1
    assert delays == []


def test_retries_on_429_then_succeeds() -> None:
    """429 retries with exponential backoff, then returns the result."""
    delays: list[float] = []
    outcomes: list[Any] = [FakeHTTPError(429), FakeHTTPError(429), "ok"]
    calls = 0

    def func() -> str:
        nonlocal calls
        calls += 1
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = call_with_retry(func, base_delay=1.0, max_attempts=4, sleep=delays.append)

    assert result == "ok"
    assert calls == 3
    assert delays == [1.0, 2.0]


def test_retries_on_5xx_with_response_object() -> None:
    """5xx errors found on the response object also retry."""
    delays: list[float] = []
    outcomes: list[Any] = [FakeResponseError(503), "ok"]

    def func() -> str:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = call_with_retry(func, base_delay=0.5, sleep=delays.append)

    assert result == "ok"
    assert delays == [0.5]


def test_no_retry_on_400() -> None:
    """Non-retryable errors fail on the first attempt."""
    delays: list[float] = []
    calls = 0

    def func() -> str:
        nonlocal calls
        calls += 1
        raise FakeHTTPError(400)

    with pytest.raises(FakeHTTPError):
        call_with_retry(func, sleep=delays.append)

    assert calls == 1
    assert delays == []


def test_gives_up_after_max_attempts() -> None:
    """The last error is raised after max_attempts tries."""
    delays: list[float] = []
    calls = 0

    def func() -> str:
        nonlocal calls
        calls += 1
        raise FakeHTTPError(429)

    with pytest.raises(FakeHTTPError):
        call_with_retry(func, max_attempts=3, base_delay=1.0, sleep=delays.append)

    assert calls == 3
    assert delays == [1.0, 2.0]


def test_delay_is_capped() -> None:
    """The backoff delay never passes max_delay."""
    delays: list[float] = []

    def func() -> str:
        raise FakeHTTPError(500)

    with pytest.raises(FakeHTTPError):
        call_with_retry(
            func,
            max_attempts=4,
            base_delay=10.0,
            max_delay=15.0,
            sleep=delays.append,
        )

    assert delays == [10.0, 15.0, 15.0]


def test_on_attempt_called_before_every_try() -> None:
    """on_attempt runs before each attempt."""
    delays: list[float] = []
    attempts: list[int] = []
    outcomes: list[Any] = [FakeHTTPError(429), "ok"]

    def func() -> str:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    result = call_with_retry(
        func,
        sleep=delays.append,
        on_attempt=lambda: attempts.append(len(attempts) + 1),
    )

    assert result == "ok"
    assert attempts == [1, 2]


def test_on_attempt_error_is_not_retried() -> None:
    """A budget error from on_attempt stops the call at once."""
    calls = 0

    def func() -> str:
        nonlocal calls
        calls += 1
        return "ok"

    def on_attempt() -> None:
        raise RuntimeError("budget")

    with pytest.raises(RuntimeError, match="budget"):
        call_with_retry(func, sleep=lambda _: None, on_attempt=on_attempt)

    assert calls == 0
