"""OpenAI-compatible chat client with cache, retry, timeout, and budget."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from evalkit.clients.budget import DailyBudget
from evalkit.clients.cache import DiskCache
from evalkit.clients.retry import call_with_retry
from evalkit.schemas import ModelConfig


@dataclass(frozen=True)
class Completion:
    """One model reply plus cache metadata."""

    text: str
    model: str
    cached: bool = False
    usage: dict[str, Any] = field(default_factory=dict)


class OpenAICompatibleClient:
    """Call any OpenAI-compatible chat endpoint.

    Order of checks for each complete() call:
    1. Disk cache lookup (a hit costs no budget).
    2. Daily budget consume before each real request attempt.
    3. Retry on HTTP 429/5xx with exponential backoff.
    """

    def __init__(
        self,
        config: ModelConfig,
        cache: DiskCache,
        budget: DailyBudget | None = None,
        *,
        max_attempts: int = 4,
        base_delay: float = 1.0,
        max_delay: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self.cache = cache
        self.budget = budget
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._client_factory = client_factory
        self._client: Any | None = None

    def complete(self, prompt: str, params: dict[str, Any] | None = None) -> Completion:
        """Return the model reply for prompt, using cache when possible."""
        effective = self._effective_params(params)
        key = DiskCache.make_key(self.config.model, prompt, effective)

        cached = self.cache.get(key)
        if cached is not None:
            return Completion(
                text=str(cached.get("text", "")),
                model=str(cached.get("model", self.config.model)),
                cached=True,
                usage=dict(cached.get("usage") or {}),
            )

        client = self._get_client()

        def _attempt() -> Any:
            return client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                **effective,
            )

        def _on_attempt() -> None:
            if self.budget is not None:
                self.budget.consume()

        response = call_with_retry(
            _attempt,
            max_attempts=self.max_attempts,
            base_delay=self.base_delay,
            max_delay=self.max_delay,
            sleep=self._sleep,
            on_attempt=_on_attempt,
        )

        text, usage = _read_response(response)
        self.cache.set(
            key,
            {"text": text, "model": self.config.model, "usage": usage},
        )
        return Completion(text=text, model=self.config.model, cached=False, usage=usage)

    def _effective_params(self, params: dict[str, Any] | None) -> dict[str, Any]:
        effective: dict[str, Any] = {
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if params:
            effective.update(params)
        return effective

    def _get_client(self) -> Any:
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory(
                    base_url=self.config.base_url,
                    api_key=self.config.resolved_api_key(),
                    timeout=self.config.timeout,
                )
            else:
                from openai import OpenAI

                self._client = OpenAI(
                    base_url=self.config.base_url,
                    api_key=self.config.resolved_api_key(),
                    timeout=self.config.timeout,
                )
        return self._client


def _read_response(response: Any) -> tuple[str, dict[str, Any]]:
    """Extract text and usage from a chat completion response."""
    text = ""
    choices = getattr(response, "choices", None) or []
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        text = content if isinstance(content, str) else ""

    usage: dict[str, Any] = {}
    raw_usage = getattr(response, "usage", None)
    if raw_usage is not None:
        if hasattr(raw_usage, "model_dump"):
            usage = raw_usage.model_dump()
        elif isinstance(raw_usage, dict):
            usage = dict(raw_usage)
        elif hasattr(raw_usage, "__dict__"):
            usage = dict(vars(raw_usage))
    return text, usage
