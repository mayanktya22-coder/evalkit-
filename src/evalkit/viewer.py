"""Pure helpers for the lightweight EvalKit Streamlit results & report viewer."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar

from evalkit.calibration import LabelItem
from evalkit.config import Settings
from evalkit.report import ScoredOutput, build_report
from evalkit.schemas import Result, Sample

T = TypeVar("T")


@dataclass(frozen=True)
class PromptStats:
    """Mean score for one model and prompt template."""

    prompt_name: str
    model: str
    n: int
    mean: float


def _parse_jsonl_lines(
    text: str,
    source_name: str,
    parse_line: Callable[[str], T],
) -> list[T]:
    """Parse non-empty JSONL lines with line-numbered error context."""
    items: list[T] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            items.append(parse_line(line))
        except Exception as exc:  # noqa: BLE001 - preserve line number in UI errors
            raise ValueError(f"{source_name}:{line_number}: {exc}") from exc
    return items


def parse_results_text(text: str, source_name: str = "results.jsonl") -> list[Result]:
    """Parse Result records from JSONL text."""
    return _parse_jsonl_lines(text, source_name, Result.model_validate_json)


def parse_samples_text(text: str, source_name: str = "dataset.jsonl") -> list[Sample]:
    """Parse Sample records from JSONL text, enforcing unique IDs."""
    samples = _parse_jsonl_lines(text, source_name, Sample.model_validate_json)
    seen_ids: set[str] = set()
    for sample in samples:
        if sample.id in seen_ids:
            raise ValueError(f"{source_name}: duplicate sample id {sample.id!r}")
        seen_ids.add(sample.id)
    return samples


def parse_labels_text(text: str, source_name: str = "human_labels.jsonl") -> list[LabelItem]:
    """Parse LabelItem records from JSONL text."""
    return _parse_jsonl_lines(
        text,
        source_name,
        lambda line: LabelItem.model_validate(json.loads(line)),
    )


def filter_scored_outputs(
    scored: Sequence[ScoredOutput],
    *,
    models: Sequence[str] | None = None,
    prompts: Sequence[str] | None = None,
    categories: Sequence[str] | None = None,
) -> list[ScoredOutput]:
    """Filter scored outputs by selected models, prompt names, and categories."""
    model_set = set(models) if models is not None else None
    prompt_set = set(prompts) if prompts is not None else None
    category_set = set(categories) if categories is not None else None
    return [
        item
        for item in scored
        if (model_set is None or item.result.model in model_set)
        and (prompt_set is None or item.result.prompt_name in prompt_set)
        and (category_set is None or item.category in category_set)
    ]


def summarize_prompts(scored: Sequence[ScoredOutput]) -> list[PromptStats]:
    """Return mean score for each prompt template and model."""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for item in scored:
        groups[(item.result.prompt_name, item.result.model)].append(item.score)
    return [
        PromptStats(
            prompt_name=prompt_name,
            model=model,
            n=len(scores),
            mean=sum(scores) / len(scores),
        )
        for (prompt_name, model), scores in sorted(groups.items())
    ]


def build_markdown_export(
    results: Sequence[Result],
    samples: Sequence[Sample],
    labels: Sequence[LabelItem] | None = None,
    *,
    settings: Settings | None = None,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
    max_failures: int = 10,
) -> str:
    """Render an official EvalKit Markdown report string using a temp directory."""
    with TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        results_path = tmp_dir / "results.jsonl"
        dataset_path = tmp_dir / "dataset.jsonl"
        labels_path = tmp_dir / "human_labels.jsonl"
        output_path = tmp_dir / "report.md"
        charts_dir = tmp_dir / "charts"

        results_path.write_text(
            "\n".join(item.model_dump_json() for item in results) + "\n",
            encoding="utf-8",
        )
        dataset_path.write_text(
            "\n".join(item.model_dump_json() for item in samples) + "\n",
            encoding="utf-8",
        )
        if labels:
            labels_path.write_text(
                "\n".join(item.model_dump_json() for item in labels) + "\n",
                encoding="utf-8",
            )

        report_path = build_report(
            results_path=results_path,
            dataset_path=dataset_path,
            labels_path=labels_path,
            output_path=output_path,
            charts_dir=charts_dir,
            settings=settings,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
            max_failures=max_failures,
        )
        return report_path.read_text(encoding="utf-8")


def demo_results() -> list[Result]:
    """Return built-in demo results aligned with data/sample_qa.jsonl."""
    rows = [
        ("q1", "gemini-flash", "qa_direct", "Paris", 22, 2, 180.0),
        ("q2", "gemini-flash", "qa_direct", "100 degrees Celsius", 28, 4, 210.0),
        ("q3", "gemini-flash", "qa_direct", "William Shakespeare", 24, 3, 195.0),
        ("q4", "gemini-flash", "qa_direct", "Jupiter", 25, 2, 170.0),
        ("q5", "gemini-flash", "qa_direct", "There are seven continents.", 23, 6, 205.0),
        (
            "q1",
            "gemini-flash",
            "qa_step_by_step",
            "The capital of France is Paris.",
            34,
            8,
            260.0,
        ),
        (
            "q2",
            "gemini-flash",
            "qa_step_by_step",
            "Water boils at 100 degrees Celsius.",
            39,
            8,
            290.0,
        ),
        (
            "q3",
            "gemini-flash",
            "qa_step_by_step",
            "William Shakespeare wrote Romeo and Juliet.",
            36,
            7,
            275.0,
        ),
        (
            "q4",
            "gemini-flash",
            "qa_step_by_step",
            "Jupiter is the largest planet.",
            37,
            6,
            250.0,
        ),
        ("q5", "gemini-flash", "qa_step_by_step", "Seven", 35, 2, 220.0),
        ("q1", "groq-llama", "qa_direct", "Paris", 22, 2, 95.0),
        ("q2", "groq-llama", "qa_direct", "100 C", 28, 3, 110.0),
        ("q3", "groq-llama", "qa_direct", "Shakespeare", 24, 2, 102.0),
        ("q4", "groq-llama", "qa_direct", "Saturn", 25, 2, 98.0),
        ("q5", "groq-llama", "qa_direct", "7", 23, 2, 90.0),
        ("q1", "groq-llama", "qa_step_by_step", "Paris is the capital of France.", 34, 8, 145.0),
        (
            "q2",
            "groq-llama",
            "qa_step_by_step",
            "At sea level water boils at 100 degrees Celsius.",
            39,
            10,
            160.0,
        ),
        ("q3", "groq-llama", "qa_step_by_step", "William Shakespeare", 36, 3, 130.0),
        ("q4", "groq-llama", "qa_step_by_step", "Jupiter", 37, 2, 125.0),
        (
            "q5",
            "groq-llama",
            "qa_step_by_step",
            "There are 7 continents on Earth.",
            35,
            8,
            150.0,
        ),
    ]
    return [
        Result(
            sample_id=sample_id,
            model=model,
            prompt_name=prompt_name,
            output=output,
            cached=False,
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            latency_ms=latency_ms,
        )
        for (
            sample_id,
            model,
            prompt_name,
            output,
            prompt_tokens,
            completion_tokens,
            latency_ms,
        ) in rows
    ]
