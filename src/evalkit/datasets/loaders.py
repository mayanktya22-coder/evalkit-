"""Dataset loaders for EvalKit."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from evalkit.schemas import Sample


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
            sample = Sample.model_validate_json(line)
        except ValidationError as exc:
            raise ValueError(f"{file_path}:{line_number}: invalid sample: {exc}") from exc
        if sample.id in seen_ids:
            raise ValueError(f"{file_path}:{line_number}: duplicate sample id {sample.id!r}")
        seen_ids.add(sample.id)
        samples.append(sample)
    return samples
