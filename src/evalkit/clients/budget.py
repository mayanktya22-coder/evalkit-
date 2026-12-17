"""Daily request budget that stops runs early."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path


class BudgetExceededError(RuntimeError):
    """Raised when the daily request budget is used up."""


class DailyBudget:
    """Count requests per UTC day and stop when the limit is reached.

    The counter is saved to a JSON file so separate runs share it.
    If path is None, the counter lives in memory only.
    """

    def __init__(self, limit: int, path: str | Path | None = None) -> None:
        if limit < 0:
            raise ValueError("limit must be zero or more")
        self.limit = limit
        self.path = Path(path) if path is not None else None
        self._used, self._date = self._load()

    def consumed(self) -> int:
        """Return how many requests were used today."""
        self._rollover()
        return self._used

    def remaining(self) -> int:
        """Return how many requests are left today."""
        return max(0, self.limit - self.consumed())

    def consume(self, count: int = 1) -> None:
        """Use count requests, or raise BudgetExceededError."""
        self._rollover()
        if self._used + count > self.limit:
            raise BudgetExceededError(
                f"Daily request budget reached ({self._used}/{self.limit})."
            )
        self._used += count
        self._save()

    def _rollover(self) -> None:
        today = datetime.now(UTC).date().isoformat()
        if today != self._date:
            self._date = today
            self._used = 0
            self._save()

    def _load(self) -> tuple[int, str]:
        today = datetime.now(UTC).date().isoformat()
        if self.path is None or not self.path.exists():
            return 0, today
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0, today
        if data.get("date") != today:
            return 0, today
        used = data.get("used", 0)
        return (used if isinstance(used, int) else 0), today

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(
            json.dumps({"date": self._date, "used": self._used}),
            encoding="utf-8",
        )
        tmp_path.replace(self.path)
