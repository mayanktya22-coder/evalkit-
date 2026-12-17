"""Base types for EvalKit scorers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class Score(BaseModel):
    """One score for one model output."""

    scorer: str
    score: float
    details: dict[str, Any] = Field(default_factory=dict)


class Scorer(ABC):
    """Base class for all scorers."""

    name: str = "scorer"

    @abstractmethod
    def score(
        self,
        output: str,
        reference: str | None = None,
        *,
        input: str | None = None,
    ) -> Score:
        """Return a score for a model output, with optional reference and input."""
