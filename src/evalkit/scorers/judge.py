"""Shared judge helpers: structured JSON replies, retry, and verdict parsing."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError, field_validator

_JSON_RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON. "
    "Reply again with only one valid JSON object and no other text."
)
_TRUE_STRINGS = frozenset({"true", "yes", "y", "correct", "pass", "1"})
_FALSE_STRINGS = frozenset({"false", "no", "n", "incorrect", "fail", "0"})


def extract_json_dict(text: str) -> dict[str, Any]:
    """Parse the first JSON object in text, tolerating code fences."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end < start:
        raise ValueError("Reply has no JSON object.")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Reply is not a JSON object.")
    return data


def complete_json(
    client: Any,
    prompt: str,
    parser: Any,
    *,
    max_retries: int = 1,
    label: str = "Model",
    retry_suffix: str = _JSON_RETRY_SUFFIX,
) -> Any:
    """Call the model and parse JSON, retrying once when the reply is invalid."""
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        full_prompt = prompt if attempt == 0 else prompt + retry_suffix
        completion = client.complete(full_prompt)
        try:
            return parser(completion.text)
        except (ValueError, ValidationError) as exc:
            last_error = exc
    raise ValueError(
        f"{label} reply was not valid JSON after {max_retries + 1} "
        f"attempt(s): {last_error}"
    )


class JudgeVerdict(BaseModel):
    """Structured reply from the LLM judge."""

    verdict: bool
    reasoning: str = ""

    @field_validator("verdict", mode="before")
    @classmethod
    def _coerce_verdict(cls, value: Any) -> bool:
        """Accept a boolean or a common yes/no word."""
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in _TRUE_STRINGS:
                return True
            if lowered in _FALSE_STRINGS:
                return False
        raise ValueError(f"Invalid verdict: {value!r}")


def parse_judge_response(text: str) -> JudgeVerdict:
    """Parse the judge reply as JSON, tolerating code fences and extra text."""
    return JudgeVerdict.model_validate(extract_json_dict(text))


class JudgeClient:
    """Wrap a model client for structured JSON judge calls with one retry."""

    def __init__(
        self,
        client: Any,
        *,
        max_json_retries: int = 1,
        retry_suffix: str = _JSON_RETRY_SUFFIX,
        label: str = "Judge",
    ) -> None:
        self.client = client
        self.max_json_retries = max_json_retries
        self.retry_suffix = retry_suffix
        self.label = label

    def complete_json(
        self, prompt: str, parser: Any, *, label: str | None = None
    ) -> Any:
        """Call the wrapped client and parse a structured JSON reply."""
        return complete_json(
            self.client,
            prompt,
            parser,
            max_retries=self.max_json_retries,
            label=label or self.label,
            retry_suffix=self.retry_suffix,
        )

    def verdict(self, prompt: str, *, label: str = "Judge") -> JudgeVerdict:
        """Call the wrapped client and parse an accuracy verdict reply."""
        return self.complete_json(prompt, parse_judge_response, label=label)
