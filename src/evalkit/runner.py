"""Run an experiment over every sample x model x prompt combination."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalkit.clients import (
    BudgetExceededError,
    DailyBudget,
    DiskCache,
    OpenAICompatibleClient,
)
from evalkit.config import Settings, enforce_judge_independence
from evalkit.datasets import load_samples
from evalkit.schemas import ExperimentConfig, PromptTemplate, Result, Sample


@dataclass
class RunSummary:
    """What one run produced."""

    results: list[Result] = field(default_factory=list)
    output_path: Path = Path()
    stopped_by_budget: bool = False


def run_experiment(
    experiment: ExperimentConfig,
    settings: Settings,
    *,
    client_factory: Callable[..., Any] | None = None,
) -> RunSummary:
    """Run every sample x model x prompt combination and write JSONL results.

    Results are written line by line, so a run stopped by the daily
    budget keeps the results it already made. Relative paths in the
    experiment are resolved from the current working directory.
    """
    samples: list[Sample] = load_samples(experiment.dataset)
    prompts: list[PromptTemplate] = load_prompts(experiment.prompts)

    output_path = Path(experiment.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cache = DiskCache(settings.cache_dir)
    budget_path = Path(settings.cache_dir) / "budget.json"
    budget = DailyBudget(settings.daily_request_budget, budget_path)

    results: list[Result] = []
    stopped_by_budget = False

    warned: set[tuple[str, str]] = set()
    judge_same_by_model: dict[str, bool] = {}
    for model_name in experiment.models:
        if settings.judge_model is not None:
            judge_same_by_model[model_name] = enforce_judge_independence(
                settings, model_name, warned=warned
            )
        else:
            judge_same_by_model[model_name] = False

    with output_path.open("w", encoding="utf-8") as handle:
        for model_name in experiment.models:
            model_config = settings.model_config_for(model_name)
            client = OpenAICompatibleClient(
                model_config, cache, budget, client_factory=client_factory
            )
            for prompt in prompts:
                for sample in samples:
                    start = time.perf_counter()
                    try:
                        completion = client.complete(prompt.render(input=sample.input))
                    except BudgetExceededError:
                        stopped_by_budget = True
                        break
                    latency_ms = (time.perf_counter() - start) * 1000.0
                    result = Result(
                        sample_id=sample.id,
                        model=model_name,
                        prompt_name=prompt.name,
                        output=completion.text,
                        cached=completion.cached,
                        usage=completion.usage,
                        latency_ms=latency_ms,
                        metadata={
                            "judge_same_as_subject": judge_same_by_model.get(
                                model_name, False
                            )
                        },
                    )
                    handle.write(result.model_dump_json() + "\n")
                    handle.flush()
                    results.append(result)
                if stopped_by_budget:
                    break
            if stopped_by_budget:
                break

    return RunSummary(
        results=results,
        output_path=output_path,
        stopped_by_budget=stopped_by_budget,
    )


def load_prompts(paths: list[str]) -> list[PromptTemplate]:
    """Load prompt files. Each file stem is the variant name."""
    prompts: list[PromptTemplate] = []
    seen_names: set[str] = set()
    for path in paths:
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {file_path}")
        prompt = PromptTemplate.from_file(file_path)
        if prompt.name in seen_names:
            raise ValueError(f"Duplicate prompt variant name: {prompt.name!r}")
        seen_names.add(prompt.name)
        prompts.append(prompt)
    return prompts
