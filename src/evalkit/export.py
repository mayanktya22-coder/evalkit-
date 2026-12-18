"""Export real result artifacts into demo_results/ with safety checks."""

from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evalkit.bundle import (
    EMAIL_PATTERN,
    RUN_META_FILENAME,
    USER_PATH_PATTERN,
)
from evalkit.calibration import load_human_labels
from evalkit.config import parse_yaml
from evalkit.schemas import ExperimentConfig
from evalkit.validation import KEY_PATTERN

ALLOWED_RESULT_FILES = (
    "report.md",
    "judge_bias.json",
    "sample_qa.jsonl",
    "hallucination.jsonl",
    "consistency.jsonl",
)


def scan_bundle(directory: Path) -> list[str]:
    """Return file/kind hits for keys, emails, or user file paths."""
    hits: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_bytes().decode("utf-8", errors="ignore")
        relative = path.relative_to(directory).as_posix()
        if KEY_PATTERN.search(text):
            hits.append(f"{relative}: key-like text")
        if EMAIL_PATTERN.search(text):
            hits.append(f"{relative}: email-like text")
        if USER_PATH_PATTERN.search(text):
            hits.append(f"{relative}: user file path")
    return hits


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for raw_line in path.read_text(encoding="utf-8").splitlines():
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


def _copy_artifacts(results_dir: Path, staging: Path) -> list[Path]:
    copied: list[Path] = []
    for name in ALLOWED_RESULT_FILES:
        source = results_dir / name
        if source.is_file():
            target = staging / name
            shutil.copy2(source, target)
            copied.append(target)
    # Also copy any other top-level JSONL result files.
    for source in sorted(results_dir.glob("*.jsonl")):
        if source.is_file() and source.name not in ALLOWED_RESULT_FILES:
            target = staging / source.name
            shutil.copy2(source, target)
            copied.append(target)
    charts_dir = results_dir / "charts"
    if charts_dir.is_dir():
        for source in sorted(charts_dir.glob("*.png")):
            if source.is_file():
                target = staging / "charts" / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied.append(target)
    return copied


def _dataset_stats(experiment: ExperimentConfig) -> tuple[int | None, dict[str, int]]:
    paths = [Path(experiment.dataset)]
    if experiment.hallucination_dataset:
        paths.append(Path(experiment.hallucination_dataset))
    total = 0
    found_any = False
    types: Counter[str] = Counter()
    for path in paths:
        if not path.exists():
            continue
        found_any = True
        for row in _read_jsonl_rows(path):
            total += 1
            metadata = row.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            item_type = metadata.get("type") or row.get("type")
            if not item_type:
                item_type = "context_qa" if "context" in row else "factual"
            types[str(item_type)] += 1
    return (total if found_any else None), dict(sorted(types.items()))


def _judge_model(experiment: ExperimentConfig) -> str:
    if experiment.judge_model:
        return experiment.judge_model
    config_path = Path("evalkit.yaml")
    if config_path.exists():
        try:
            raw = parse_yaml(config_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - fall back to unknown
            raw = {}
        judge = raw.get("judge_model")
        if isinstance(judge, str) and judge:
            return judge
    return "unknown"


def _run_date(staging: Path, result_rows: list[dict[str, Any]]) -> str:
    report_path = staging / "report.md"
    if report_path.exists():
        for line in report_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("Generated:"):
                value = line.split(":", 1)[1].strip()
                if value:
                    return value[:10]
    dates = [
        str(row["created_at"])[:10]
        for row in result_rows
        if isinstance(row.get("created_at"), str) and len(str(row["created_at"])) >= 10
    ]
    if dates:
        return max(dates)
    mtimes = [
        datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).date().isoformat()
        for path in staging.glob("*.jsonl")
        if path.name != "human_labels.jsonl"
    ]
    return max(mtimes) if mtimes else datetime.now(UTC).date().isoformat()


def _labels_info(
    labels_path: Path, staging: Path
) -> tuple[bool, int]:
    if not labels_path.exists():
        return False, 0
    try:
        items = load_human_labels(labels_path)
    except Exception:  # noqa: BLE001 - template or invalid labels are not real labels
        return False, 0
    if not items or any(item.synthetic for item in items):
        return False, 0
    shutil.copy2(labels_path, staging / "human_labels.jsonl")
    return True, len(items)


def _write_readme(
    staging: Path,
    *,
    run_date: str,
    models: list[str],
    judge_model: str,
    dataset_size: int | None,
    item_types: dict[str, int],
    result_rows: int,
    labels_real: bool,
    label_count: int,
) -> None:
    models_text = ", ".join(models) if models else "unknown"
    size_text = f"{dataset_size} items" if dataset_size is not None else "unknown"
    if item_types:
        types_text = ", ".join(f"{name}: {count}" for name, count in item_types.items())
    else:
        types_text = "unknown"
    labels_text = (
        f"yes ({label_count} labels, synthetic=false)" if labels_real else "no"
    )
    lines = [
        "# Real evaluation results",
        "",
        f"- Run date: {run_date}",
        f"- Models: {models_text}",
        f"- Judge model: {judge_model}",
        f"- Dataset size: {size_text}",
        f"- Item counts per type: {types_text}",
        f"- Result rows: {result_rows}",
        f"- Human labels are real: {labels_text}",
        "- Synthetic: false",
        "",
    ]
    (staging / "README.md").write_text("\n".join(lines), encoding="utf-8")


def export_demo(
    experiment: ExperimentConfig,
    *,
    results_dir: str | Path = "results",
    demo_dir: str | Path = "demo_results",
    labels_path: str | Path = "data/human_labels.jsonl",
) -> dict[str, Any]:
    """Copy real result artifacts into demo_results/ and write metadata.

    The copy is staged and scanned first. If key-like text, an email, or a
    user file path is found, the export refuses and leaves demo_results/
    unchanged.
    """
    results_path = Path(results_dir)
    demo_path = Path(demo_dir)
    labels_file = Path(labels_path)

    if not results_path.is_dir():
        raise FileNotFoundError(f"Results folder not found: {results_path}")
    result_sources = [
        path
        for path in results_path.glob("*.jsonl")
        if path.is_file() and path.name != "human_labels.jsonl"
    ]
    if not result_sources:
        raise ValueError(
            f"No result files found in {results_path}. Run the evaluation first."
        )

    staging = demo_path.parent / f".{demo_path.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        _copy_artifacts(results_path, staging)
        labels_real, label_count = _labels_info(labels_file, staging)

        result_rows_list: list[dict[str, Any]] = []
        models: list[str] = []
        for path in sorted(staging.glob("*.jsonl")):
            if path.name == "human_labels.jsonl":
                continue
            for row in _read_jsonl_rows(path):
                result_rows_list.append(row)
                model = row.get("model")
                if isinstance(model, str) and model and model not in models:
                    models.append(model)
        if experiment.models:
            models = list(experiment.models)
        run_date = _run_date(staging, result_rows_list)
        dataset_size, item_types = _dataset_stats(experiment)
        judge_model = _judge_model(experiment)

        _write_readme(
            staging,
            run_date=run_date,
            models=models,
            judge_model=judge_model,
            dataset_size=dataset_size,
            item_types=item_types,
            result_rows=len(result_rows_list),
            labels_real=labels_real,
            label_count=label_count,
        )
        manifest = {
            "synthetic": False,
            "run_date": run_date,
            "items": len(result_rows_list),
            "models": models,
            "judge_model": judge_model,
            "dataset_size": dataset_size,
            "item_types": item_types,
            "labels_real": labels_real,
            "label_count": label_count,
        }
        (staging / RUN_META_FILENAME).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

        hits = scan_bundle(staging)
        if hits:
            raise ValueError(
                "Refusing to finish: sensitive text found in copied files: "
                + "; ".join(hits)
            )

        backup = demo_path.parent / f".{demo_path.name}.backup-{os.getpid()}"
        if backup.exists():
            shutil.rmtree(backup)
        if demo_path.exists():
            demo_path.rename(backup)
        try:
            staging.rename(demo_path)
        except Exception:
            if backup.exists() and not demo_path.exists():
                backup.rename(demo_path)
            raise
        if backup.exists():
            shutil.rmtree(backup)
        return manifest
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
