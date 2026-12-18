"""Dataset loaders for EvalKit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from evalkit.schemas import Sample


def _sample_from_row(row: dict[str, Any], file_path: Path, line_number: int) -> Sample:
    """Convert one JSON object to a Sample.

    Supports both the old field names (input/reference) and the real
    dataset field names (question/answer/context/answerable).
    """
    if "input" in row:
        try:
            return Sample.model_validate(row)
        except ValidationError as exc:
            raise ValueError(f"{file_path}:{line_number}: invalid sample: {exc}") from exc

    raw_metadata = row.get("metadata")
    metadata: dict[str, Any] = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    for key in ("passage_id", "context", "aliases"):
        if key in row:
            metadata[key] = row[key]
    if "answerable" in row:
        metadata["answerable"] = row["answerable"]
    if "expected_behavior" in row:
        metadata["expected_behavior"] = row["expected_behavior"]

    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            f"{file_path}:{line_number}: invalid sample: missing required field 'question'"
        )
    sample_id = row.get("id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError(
            f"{file_path}:{line_number}: invalid sample: missing required field 'id'"
        )
    answer = row.get("answer")
    if answer is not None and not isinstance(answer, str):
        answer = str(answer)
    if isinstance(answer, str) and not answer.strip():
        answer = None

    return Sample(
        id=sample_id,
        input=question,
        reference=answer,
        metadata=metadata,
    )


def load_samples(path: str | Path) -> list[Sample]:
    """Load Sample records from a JSONL file. IDs must be unique."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    samples: list[Sample] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{file_path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"{file_path}:{line_number}: invalid sample: each line must be an object"
            )
        sample = _sample_from_row(row, file_path, line_number)
        if sample.id in seen_ids:
            raise ValueError(f"{file_path}:{line_number}: duplicate sample id {sample.id!r}")
        seen_ids.add(sample.id)
        samples.append(sample)
    return samples
