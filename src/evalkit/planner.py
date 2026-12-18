"""Estimate API requests for an experiment without making any model calls."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from evalkit.config import Settings
from evalkit.schemas import ExperimentConfig

SCORERS = ("accuracy", "hallucination", "consistency")


@dataclass(frozen=True)
class ModelRequestPlan:
    """Planned requests caused by one model under test."""

    model: str
    accuracy_answer_requests: int
    hallucination_answer_requests: int
    self_consistency_requests: int
    paraphrase_answer_requests: int
    accuracy_judge_requests: int
    hallucination_judge_requests: int
    consistency_judge_requests: int

    @property
    def model_requests(self) -> int:
        """Calls to the model under test."""
        return (
            self.accuracy_answer_requests
            + self.hallucination_answer_requests
            + self.self_consistency_requests
            + self.paraphrase_answer_requests
        )

    @property
    def judge_requests(self) -> int:
        """Calls to the judge caused by this model's outputs."""
        return (
            self.accuracy_judge_requests
            + self.hallucination_judge_requests
            + self.consistency_judge_requests
        )

    @property
    def total_requests(self) -> int:
        """Model calls plus judge calls."""
        return self.model_requests + self.judge_requests


@dataclass(frozen=True)
class RequestPlan:
    """Planned request counts for a whole experiment."""

    qa_items: int
    hallucination_items: int
    prompt_count: int
    assumed_claims_per_answer: int
    models: list[ModelRequestPlan] = field(default_factory=list)
    only: str | None = None
    limit: int | None = None

    @property
    def model_requests(self) -> int:
        """Total calls to all models under test."""
        return sum(item.model_requests for item in self.models)

    @property
    def judge_requests(self) -> int:
        """Total calls to the judge model."""
        return sum(item.judge_requests for item in self.models)

    @property
    def total_requests(self) -> int:
        """Model calls plus judge calls."""
        return self.model_requests + self.judge_requests


def count_dataset_items(path: str | Path) -> int:
    """Count non-empty JSON object lines in a JSONL dataset file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {file_path} (USER MUST FILL)"
        )
    count = 0
    for line_number, raw_line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{file_path}:{line_number}: invalid JSON: {exc.msg}"
            ) from None
        if not isinstance(row, dict):
            raise ValueError(
                f"{file_path}:{line_number}: each line must be a JSON object"
            )
        count += 1
    return count


def _selected_scorers(
    experiment: ExperimentConfig, only: str | None
) -> tuple[set[str], str | None]:
    if only is not None:
        cleaned = only.strip().lower()
        if cleaned not in SCORERS:
            raise ValueError(
                f"Unknown scorer {only!r}. Use one of {', '.join(SCORERS)}."
            )
        selected = {cleaned}
    else:
        selected = {"accuracy", "consistency"}
        if experiment.hallucination_dataset:
            selected.add("hallucination")
        cleaned = None
    if "hallucination" in selected and not experiment.hallucination_dataset:
        raise ValueError(
            "This experiment has no hallucination_dataset. Add one to the YAML."
        )
    return selected, cleaned


def plan_requests(
    experiment: ExperimentConfig,
    settings: Settings,
    *,
    qa_items: int | None = None,
    hallucination_items: int | None = None,
    only: str | None = None,
    limit: int | None = None,
) -> RequestPlan:
    """Return the planned API request count, without calling anything.

    Counts assume an empty cache and no completed results. Optional
    ``qa_items`` and ``hallucination_items`` override the counts read from
    the dataset files. ``only`` selects one scorer. ``limit`` caps the
    number of items per dataset.
    """
    del settings  # Request counts do not depend on keys or endpoints.
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    selected, cleaned_only = _selected_scorers(experiment, only)

    if qa_items is None:
        qa_items = count_dataset_items(experiment.dataset) if (
            "accuracy" in selected or "consistency" in selected
        ) else 0
    if hallucination_items is None:
        hallucination_items = (
            count_dataset_items(experiment.hallucination_dataset)
            if "hallucination" in selected and experiment.hallucination_dataset
            else 0
        )
    if limit is not None:
        qa_items = min(qa_items, limit)
        hallucination_items = min(hallucination_items, limit)

    prompt_count = len(experiment.prompts)
    qa_outputs = qa_items * prompt_count
    hall_outputs = hallucination_items * prompt_count

    models: list[ModelRequestPlan] = []
    for model_name in experiment.models:
        accuracy_selected = "accuracy" in selected
        hallucination_selected = "hallucination" in selected
        consistency_selected = "consistency" in selected
        models.append(
            ModelRequestPlan(
                model=model_name,
                accuracy_answer_requests=qa_outputs if accuracy_selected else 0,
                hallucination_answer_requests=(
                    hall_outputs if hallucination_selected else 0
                ),
                self_consistency_requests=(
                    qa_items * experiment.consistency_repeats
                    if consistency_selected
                    else 0
                ),
                paraphrase_answer_requests=(
                    qa_items * experiment.consistency_paraphrases
                    if consistency_selected
                    else 0
                ),
                accuracy_judge_requests=qa_outputs if accuracy_selected else 0,
                hallucination_judge_requests=(
                    hall_outputs * (1 + experiment.assumed_claims_per_answer)
                    if hallucination_selected
                    else 0
                ),
                consistency_judge_requests=(
                    qa_items * (1 + experiment.consistency_paraphrases)
                    if consistency_selected
                    else 0
                ),
            )
        )

    return RequestPlan(
        qa_items=qa_items,
        hallucination_items=hallucination_items,
        prompt_count=prompt_count,
        assumed_claims_per_answer=experiment.assumed_claims_per_answer,
        models=models,
        only=cleaned_only,
        limit=limit,
    )


def _per_item_lines(experiment: ExperimentConfig, only: str | None) -> list[str]:
    selected = {only} if only else {"accuracy", "consistency", "hallucination"}
    lines: list[str] = []
    if "accuracy" in selected:
        lines.append(
            "  Accuracy (QA item): model 1 (1 answer), judge 1 (1 verdict)"
        )
    if "consistency" in selected:
        lines.append(
            "  Consistency (QA item): model "
            f"{experiment.consistency_repeats + experiment.consistency_paraphrases} "
            f"({experiment.consistency_repeats} repeats + "
            f"{experiment.consistency_paraphrases} paraphrase answers), judge "
            f"{1 + experiment.consistency_paraphrases} "
            "(1 paraphrase generation + "
            f"{experiment.consistency_paraphrases} same-answer verdicts)"
        )
    if "hallucination" in selected:
        lines.append(
            "  Hallucination item: model 1 (1 answer), judge "
            f"{1 + experiment.assumed_claims_per_answer} "
            "(1 claim extraction + "
            f"{experiment.assumed_claims_per_answer} claim checks at "
            f"assumed_claims_per_answer={experiment.assumed_claims_per_answer})"
        )
    return lines


def format_per_item_costs(
    experiment: ExperimentConfig, *, only: str | None = None
) -> str:
    """Format per-item costs when dataset item counts are not available."""
    lines = ["Per-item request cost (per model under test):"]
    lines.extend(_per_item_lines(experiment, only))
    return "\n".join(lines)


def format_plan(
    plan: RequestPlan,
    experiment: ExperimentConfig,
    settings: Settings,
    *,
    config_path: str | Path = "",
) -> str:
    """Format a request plan as plain text for the terminal."""
    lines: list[str] = []
    if config_path:
        lines.append(f"Dry run: {config_path}")
    lines.extend(
        [
            "No API requests were made.",
            "",
            "Datasets:",
            f"  QA items (accuracy + consistency): {plan.qa_items} "
            f"({experiment.dataset})",
            f"  Hallucination items: {plan.hallucination_items} "
            f"({experiment.hallucination_dataset or 'not set'})",
            f"  Prompts per item: {plan.prompt_count}",
            "",
            "Settings:",
            f"  accuracy_temperature: {experiment.accuracy_temperature}",
            "  consistency_temperature: "
            f"{experiment.consistency_temperature} "
            f"(repeats={experiment.consistency_repeats}, "
            f"paraphrases={experiment.consistency_paraphrases})",
            "  assumed_claims_per_answer: "
            f"{plan.assumed_claims_per_answer} "
            "(estimate for hallucination claim checks only)",
            f"  only: {plan.only or 'all scorers'}",
            f"  limit: {plan.limit if plan.limit is not None else 'none'}",
            "",
            "Requests per model:",
            "Model | Answer calls | Consistency calls | Model calls | "
            "Judge calls | Total",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for item in plan.models:
        answer_calls = (
            item.accuracy_answer_requests + item.hallucination_answer_requests
        )
        consistency_calls = (
            item.self_consistency_requests + item.paraphrase_answer_requests
        )
        lines.append(
            f"{item.model} | {answer_calls} | {consistency_calls} | "
            f"{item.model_requests} | {item.judge_requests} | "
            f"{item.total_requests}"
        )
    lines.extend(
        [
            "",
            f"Model calls total: {plan.model_requests}",
            f"Judge calls total: {plan.judge_requests}",
            f"All API requests: {plan.total_requests}",
            f"Daily request budget: {settings.daily_request_budget}",
        ]
    )
    budget = settings.daily_request_budget
    if plan.total_requests > budget:
        lines.append(
            f"WARNING: {plan.total_requests} planned requests exceed the daily "
            f"budget of {budget} by {plan.total_requests - budget}. "
            "The run will stop when the budget is reached."
        )
    else:
        lines.append(
            f"Within daily request budget: {plan.total_requests} <= {budget}."
        )
    lines.extend(["", "Per-item request cost (per model under test):"])
    lines.extend(_per_item_lines(experiment, plan.only))
    return "\n".join(lines)
