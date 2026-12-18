"""Pydantic models shared across EvalKit."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

_PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class Sample(BaseModel):
    """One evaluation input with an optional reference answer."""

    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    reference: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    """Endpoint and generation parameters for one model under test."""

    model_config = ConfigDict(extra="forbid")

    model: str
    base_url: str
    api_key: SecretStr | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 60.0
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0

    @field_validator("base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        """Require an http(s) URL."""
        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return value

    def resolved_api_key(self) -> str:
        """Return the API key value, or raise when it is missing.

        The value is never logged or shown in repr output.
        """
        if self.api_key is not None and self.api_key.get_secret_value():
            return self.api_key.get_secret_value()
        name = self.api_key_env or "api_key"
        raise ValueError(f"Missing API key for model {self.model!r} (check {name}).")


class PromptTemplate(BaseModel):
    """A prompt stored as text, with {{name}} placeholders."""

    model_config = ConfigDict(extra="forbid")

    name: str
    content: str
    path: str | None = None

    @classmethod
    def from_file(cls, path: str | Path, name: str | None = None) -> PromptTemplate:
        """Load a prompt from a file in prompts/."""
        file_path = Path(path)
        return cls(
            name=name or file_path.stem,
            content=file_path.read_text(encoding="utf-8"),
            path=str(file_path),
        )

    def render(self, **values: str) -> str:
        """Replace {{name}} placeholders with the given values."""

        def _replace(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in values:
                raise KeyError(f"Missing prompt value: {key}")
            return str(values[key])

        return _PLACEHOLDER.sub(_replace, self.content)


class ExperimentConfig(BaseModel):
    """One experiment: dataset x prompts x models -> results file."""

    model_config = ConfigDict(extra="forbid")

    name: str
    dataset: str
    prompts: list[str]
    models: list[str]
    output: str
    judge_model: str | None = None
    hallucination_dataset: str | None = None
    accuracy_temperature: float = 0.0
    consistency_temperature: float = 0.7
    consistency_repeats: int = 3
    consistency_paraphrases: int = 3
    daily_request_budget_env: str = "DAILY_REQUEST_BUDGET"
    assumed_claims_per_answer: int = 2

    @field_validator("prompts", "models")
    @classmethod
    def _non_empty(cls, value: list[str]) -> list[str]:
        """Require at least one entry."""
        if not value:
            raise ValueError("must contain at least one entry")
        return value

    @field_validator("accuracy_temperature")
    @classmethod
    def _non_negative_accuracy_temperature(cls, value: float) -> float:
        """Accuracy temperature must be zero or more."""
        if value < 0:
            raise ValueError("accuracy_temperature must be zero or more")
        return value

    @field_validator("consistency_temperature")
    @classmethod
    def _positive_consistency_temperature(cls, value: float) -> float:
        """Consistency temperature must be greater than zero."""
        if value <= 0:
            raise ValueError("consistency_temperature must be greater than 0")
        return value

    @field_validator("consistency_repeats", "consistency_paraphrases")
    @classmethod
    def _at_least_one(cls, value: int) -> int:
        """Repeats and paraphrases must be at least one."""
        if value < 1:
            raise ValueError("must be at least 1")
        return value

    @field_validator("assumed_claims_per_answer")
    @classmethod
    def _claims_estimate_non_negative(cls, value: int) -> int:
        """The dry-run claim estimate must be zero or more."""
        if value < 0:
            raise ValueError("assumed_claims_per_answer must be zero or more")
        return value


class Result(BaseModel):
    """One model output for one sample under one prompt."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    model: str
    prompt_name: str
    output: str
    cached: bool = False
    usage: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    latency_ms: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
    )
