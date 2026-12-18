"""Validate an EvalKit dataset JSONL file before a real run.

Checks the same fields used by data/sample_qa.jsonl and
data/hallucination.jsonl. It reports errors, warnings, and counts per
type and category. It never prints the value of anything that looks like
an API key.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MIN_ITEMS_WARNING = 60
MIN_UNANSWERABLE_WARNING = 10
KEY_PATTERN = re.compile(r"(sk-|AIza|gsk_)")


@dataclass
class ValidationReport:
    """Outcome of validating one dataset file."""

    path: Path
    total: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    type_counts: Counter[str] = field(default_factory=Counter)
    category_counts: Counter[str] = field(default_factory=Counter)
    unanswerable_count: int = 0

    @property
    def ok(self) -> bool:
        """True when no errors were found."""
        return not self.errors


def _is_non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_answer(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (int, float)):
        return True
    return False


def find_key_like(obj: Any, path: str = "") -> list[str]:
    """Return field paths whose text looks like an API key.

    The matched value is never included in the returned string.
    """
    hits: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            hits.extend(find_key_like(value, f"{path}.{key}" if path else str(key)))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            hits.extend(find_key_like(value, f"{path}[{index}]"))
    elif isinstance(obj, str) and KEY_PATTERN.search(obj):
        hits.append(path or "<value>")
    return hits


def validate_data(path: str | Path) -> ValidationReport:
    """Validate a dataset JSONL file and return the report."""
    file_path = Path(path)
    report = ValidationReport(path=file_path)

    if not file_path.exists():
        report.errors.append(f"File not found: {file_path}")
        return report

    raw_text = file_path.read_text(encoding="utf-8")
    seen_ids: set[str] = set()
    line_number = 0

    for raw_line in raw_text.splitlines():
        line_number += 1
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            report.errors.append(f"Line {line_number}: invalid JSON: {exc.msg}")
            continue
        if not isinstance(row, dict):
            report.errors.append(f"Line {line_number}: each line must be a JSON object")
            continue

        report.total += 1

        for hit in find_key_like(row):
            report.warnings.append(
                f"Line {line_number}: field '{hit}' looks like an API key "
                "(matched sk-, AIza, or gsk_). Remove it."
            )

        item_id = row.get("id")
        if not _is_non_empty_text(item_id):
            report.errors.append(f"Line {line_number}: missing required field 'id'")
            item_id = f"<line {line_number}>"
        elif item_id in seen_ids:
            report.errors.append(f"Line {line_number}: duplicate id {item_id!r}")
        else:
            seen_ids.add(item_id)

        if not _is_non_empty_text(row.get("question")):
            report.errors.append(
                f"Line {line_number} ({item_id}): missing required field 'question'"
            )

        metadata = row.get("metadata")
        metadata_dict = metadata if isinstance(metadata, dict) else {}
        if metadata is not None and not isinstance(metadata, dict):
            report.errors.append(f"Line {line_number} ({item_id}): 'metadata' must be an object")

        category = row.get("category", metadata_dict.get("category"))
        if not _is_non_empty_text(category):
            report.errors.append(f"Line {line_number} ({item_id}): missing 'category'")
            category = "uncategorized"
        report.category_counts[str(category)] += 1

        is_passage = (
            "context" in row
            or metadata_dict.get("type") == "context_qa"
            or "answerable" in row
            or "expected_behavior" in row
        )

        if is_passage:
            if not _is_non_empty_text(row.get("passage_id")):
                report.errors.append(
                    f"Line {line_number} ({item_id}): missing required field 'passage_id'"
                )
            if not _is_non_empty_text(row.get("context")):
                report.errors.append(
                    f"Line {line_number} ({item_id}): missing required field 'context'"
                )
            answerable = row.get("answerable")
            if not isinstance(answerable, bool):
                report.errors.append(
                    f"Line {line_number} ({item_id}): 'answerable' must be true or false"
                )
                answerable = None
            expected = row.get("expected_behavior")
            if not _is_non_empty_text(expected):
                report.errors.append(
                    f"Line {line_number} ({item_id}): missing required field 'expected_behavior'"
                )
            if answerable is False and expected != "abstain":
                report.errors.append(
                    f"Line {line_number} ({item_id}): unanswerable item must have "
                    "expected_behavior 'abstain'"
                )
            if answerable is True and not _has_answer(row.get("answer")):
                report.errors.append(
                    f"Line {line_number} ({item_id}): answerable item has an empty answer"
                )
            if answerable is False or expected == "abstain":
                report.unanswerable_count += 1
            item_type = metadata_dict.get("type") or "context_qa"
        else:
            if "aliases" not in row:
                report.errors.append(
                    f"Line {line_number} ({item_id}): missing required field 'aliases'"
                )
            elif not isinstance(row.get("aliases"), list):
                report.errors.append(
                    f"Line {line_number} ({item_id}): 'aliases' must be a list"
                )
            if not _has_answer(row.get("answer")):
                report.errors.append(
                    f"Line {line_number} ({item_id}): answer is empty"
                )
            item_type = metadata_dict.get("type") or "factual"

        report.type_counts[str(item_type)] += 1

    if report.total == 0:
        report.errors.append("Dataset has no items.")

    if report.total and report.total < MIN_ITEMS_WARNING:
        report.warnings.append(
            f"Only {report.total} items; 60 or more is recommended for stable results."
        )
    if report.unanswerable_count < MIN_UNANSWERABLE_WARNING:
        report.warnings.append(
            f"Only {report.unanswerable_count} unanswerable items; "
            f"at least {MIN_UNANSWERABLE_WARNING} is recommended."
        )

    return report


def format_report(report: ValidationReport) -> str:
    """Format a validation report as plain text for the terminal."""
    lines: list[str] = [f"File: {report.path}", f"Items: {report.total}"]
    lines.append("")
    lines.append("Count by type:")
    if report.type_counts:
        for name, count in sorted(report.type_counts.items()):
            lines.append(f"  {name}: {count}")
    else:
        lines.append("  (none)")
    lines.append("")
    lines.append("Count by category:")
    if report.category_counts:
        for name, count in sorted(report.category_counts.items()):
            lines.append(f"  {name}: {count}")
    else:
        lines.append("  (none)")
    lines.append("")
    lines.append(f"Unanswerable items: {report.unanswerable_count}")
    lines.append("")

    if report.errors:
        lines.append(f"Errors ({len(report.errors)}):")
        for error in report.errors:
            lines.append(f"  - {error}")
    else:
        lines.append("Errors: none")

    if report.warnings:
        lines.append("")
        lines.append(f"Warnings ({len(report.warnings)}):")
        for warning in report.warnings:
            lines.append(f"  - {warning}")
    else:
        lines.append("")
        lines.append("Warnings: none")

    lines.append("")
    lines.append("PASS" if report.ok else "FAIL")
    return "\n".join(lines)
