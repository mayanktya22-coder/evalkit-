"""Tests for the OpenAI-compatible client with a mocked SDK."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from evalkit.clients import (
    BudgetExceededError,
    DailyBudget,
    DiskCache,
    OpenAICompatibleClient,
)
from evalkit.schemas import ModelConfig


class FakeHTTPError(Exception):
    """Error with an HTTP status code, like the SDK errors."""

    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _reply(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2, total_tokens=6),
    )


class FakeOpenAI:
    """Stand-in for openai.OpenAI. Plays scripted outcomes."""

    def __init__(self, script: list[Any]) -> None:
        self.init_kwargs: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []
        self._script = list(script)
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._script.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _model_config() -> ModelConfig:
    return ModelConfig(
        model="test-model",
        base_url="https://example.test/v1",
        api_key=SecretStr("test-key-not-real"),
        temperature=0.0,
        max_tokens=50,
        timeout=12.0,
    )


def _make_client(
    tmp_path: Path,
    script: list[Any],
    *,
    budget: DailyBudget | None = None,
    sleep: Any = None,
) -> tuple[OpenAICompatibleClient, FakeOpenAI]:
    fake = FakeOpenAI(script)

    def factory(**kwargs: Any) -> FakeOpenAI:
        fake.init_kwargs = kwargs
        return fake

    client = OpenAICompatibleClient(
        _model_config(),
        DiskCache(tmp_path),
        budget,
        client_factory=factory,
        sleep=sleep or (lambda _: None),
    )
    return client, fake


def test_first_call_hits_api_and_second_call_uses_cache(tmp_path: Path) -> None:
    """One API call is made; the rerun reads the cache and uses no budget."""
    budget = DailyBudget(5, tmp_path / "budget.json")
    client, fake = _make_client(tmp_path, [_reply("answer")], budget=budget)

    first = client.complete("what is 2+2?")
    second = client.complete("what is 2+2?")

    assert first.text == "answer"
    assert first.cached is False
    assert second.text == "answer"
    assert second.cached is True
    assert len(fake.calls) == 1
    assert budget.consumed() == 1
    assert fake.init_kwargs["base_url"] == "https://example.test/v1"
    assert fake.init_kwargs["timeout"] == 12.0


def test_params_change_the_cache_key(tmp_path: Path) -> None:
    """A different generation param makes a new API call."""
    client, fake = _make_client(tmp_path, [_reply("a"), _reply("b")])

    one = client.complete("hi", {"temperature": 0.0})
    two = client.complete("hi", {"temperature": 0.7})

    assert one.text == "a"
    assert two.text == "b"
    assert len(fake.calls) == 2


def test_retry_on_429_then_success(tmp_path: Path) -> None:
    """429 retries; each attempt uses one budget unit."""
    budget = DailyBudget(10, tmp_path / "budget.json")
    delays: list[float] = []
    client, fake = _make_client(
        tmp_path,
        [FakeHTTPError(429), _reply("after retry")],
        budget=budget,
        sleep=delays.append,
    )

    result = client.complete("hello")

    assert result.text == "after retry"
    assert len(fake.calls) == 2
    assert delays == [1.0]
    assert budget.consumed() == 2
    assert client.complete("hello").cached is True


def test_budget_stops_the_call(tmp_path: Path) -> None:
    """A spent budget raises before any API call."""
    budget = DailyBudget(1, tmp_path / "budget.json")
    client, fake = _make_client(tmp_path, [_reply("one")], budget=budget)

    client.complete("first")
    with pytest.raises(BudgetExceededError):
        client.complete("second")

    assert len(fake.calls) == 1


def test_budget_persists_across_clients(tmp_path: Path) -> None:
    """A second client on the same budget file sees the spent budget."""
    budget_file = tmp_path / "budget.json"
    first, _ = _make_client(tmp_path, [_reply("one")], budget=DailyBudget(1, budget_file))
    first.complete("first")

    second, fake = _make_client(
        tmp_path, [_reply("two")], budget=DailyBudget(1, budget_file)
    )
    with pytest.raises(BudgetExceededError):
        second.complete("second")
    assert fake.calls == []


def test_non_retryable_error_fails_fast(tmp_path: Path) -> None:
    """400 fails at once and is not cached."""
    budget = DailyBudget(5, tmp_path / "budget.json")
    client, fake = _make_client(tmp_path, [FakeHTTPError(400)], budget=budget)

    with pytest.raises(FakeHTTPError):
        client.complete("bad request")

    assert len(fake.calls) == 1
    assert budget.consumed() == 1
