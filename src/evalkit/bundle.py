"""Read and derive metadata for an EvalKit result bundle."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RUN_META_FILENAME = "run_meta.json"
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
USER_PATH_PATTERN = re.compile(r"(/Users/|/home/|[A-Za-z]:\\Users\\)")


@dataclass(frozen=True)
class BundleMetadata:
    """Metadata used by the dashboard banner and demo README."""

    synthetic: bool
    run_date: str | None = None
    items: int | None = None
    models: list[str] = field(default_factory=list)
    judge_model: str | None = None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return rows
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _result_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.glob("*.jsonl")
        if path.is_file() and path.name != "human_labels.jsonl"
    )


def _data_marked_synthetic(directory: Path) -> bool:
    """True when any copied data file has an explicit synthetic=true flag."""
    for path in directory.glob("*.jsonl"):
        if not path.is_file():
            continue
        for row in _read_jsonl_rows(path):
            if row.get("synthetic") is True:
                return True
    bias_path = directory / "judge_bias.json"
    if bias_path.exists():
        payload = _read_json(bias_path)
        if isinstance(payload, dict) and payload.get("synthetic") is True:
            return True
    return False


def _date_from_report(directory: Path) -> str | None:
    report_path = directory / "report.md"
    if not report_path.exists():
        return None
    try:
        text = report_path.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("Generated:"):
            value = line.split(":", 1)[1].strip()
            return value[:10] if value else None
    return None


def _derived_fields(directory: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    models: list[str] = []
    dates: list[str] = []
    for path in _result_files(directory):
        for row in _read_jsonl_rows(path):
            rows.append(row)
            model = row.get("model")
            if isinstance(model, str) and model and model not in models:
                models.append(model)
            created = row.get("created_at")
            if isinstance(created, str) and len(created) >= 10:
                dates.append(created[:10])

    run_date = _date_from_report(directory)
    if run_date is None and dates:
        run_date = max(dates)
    if run_date is None:
        mtimes = [
            datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).date().isoformat()
            for path in _result_files(directory)
        ]
        if mtimes:
            run_date = max(mtimes)
    return {"items": len(rows), "models": models, "run_date": run_date}


def load_bundle_metadata(
    directory: Path,
    *,
    is_demo: bool = False,
    fallback_judge_model: str | None = None,
) -> BundleMetadata:
    """Return bundle metadata, with a safe synthetic default.

    A valid ``run_meta.json`` with a boolean ``synthetic`` field wins.
    Any explicit synthetic=true record in the data also forces the bundle
    to synthetic. Missing metadata in ``demo_results/`` defaults to
    synthetic so sample data never shows real-results text.
    """
    manifest: dict[str, Any] | None = None
    meta_path = directory / RUN_META_FILENAME
    if meta_path.exists():
        raw = _read_json(meta_path)
        if isinstance(raw, dict) and isinstance(raw.get("synthetic"), bool):
            manifest = raw

    explicit_synthetic = _data_marked_synthetic(directory)
    derived = _derived_fields(directory)

    if manifest is not None:
        synthetic = bool(manifest["synthetic"]) or explicit_synthetic
        run_date = manifest.get("run_date")
        items = manifest.get("items")
        models = manifest.get("models")
        judge_model = manifest.get("judge_model")
    else:
        synthetic = explicit_synthetic or is_demo
        run_date = None
        items = None
        models = None
        judge_model = None

    if not isinstance(run_date, str) or not run_date:
        run_date = derived["run_date"]
    if not isinstance(items, int):
        items = derived["items"]
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        models = derived["models"]
    if not isinstance(judge_model, str) or not judge_model:
        judge_model = fallback_judge_model

    return BundleMetadata(
        synthetic=synthetic,
        run_date=run_date,
        items=items,
        models=list(models),
        judge_model=judge_model,
    )
