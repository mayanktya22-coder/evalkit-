"""Run an experiment over every sample x model x prompt combination."""

from __future__ import annotations

import json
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
from evalkit.clients.retry import get_status_code
from evalkit.config import (
    Settings,
    apply_experiment_overrides,
    build_judge_client,
    enforce_experiment_judge_independence,
    enforce_judge_independence,
)
from evalkit.datasets import load_samples
from evalkit.schemas import (
    ExperimentConfig,
    ModelConfig,
    PromptTemplate,
    Result,
    Sample,
)
from evalkit.scorers.accuracy import AccuracyScorer
from evalkit.scorers.consistency import ConsistencyScorer, Embedder
from evalkit.scorers.hallucination import HallucinationScorer

SCORERS = ("accuracy", "hallucination", "consistency")


@dataclass
class RunSummary:
    """What one run produced."""

    results: list[Result] = field(default_factory=list)
    output_path: Path = Path()
    stopped_by_budget: bool = False
    stopped_by_rate_limit: bool = False


@dataclass
class EvaluationSummary:
    """What one batched run produced."""

    output_paths: dict[str, Path] = field(default_factory=dict)
    written: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    ran: list[str] = field(default_factory=list)
    stopped_reason: str | None = None


class _RunStopped(Exception):
    """Internal signal for a graceful budget or rate-limit stop."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _call_or_stop(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run one call; turn budget or exhausted 429 errors into a clean stop."""
    try:
        return func(*args, **kwargs)
    except BudgetExceededError:
        raise _RunStopped("budget") from None
    except Exception as exc:  # noqa: BLE001 - re-raised below unless it is a 429
        if get_status_code(exc) == 429:
            raise _RunStopped("rate_limit") from None
        raise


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
    stopped_by_rate_limit = False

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
                    except Exception as exc:  # noqa: BLE001 - re-raised unless 429
                        if get_status_code(exc) == 429:
                            stopped_by_rate_limit = True
                            break
                        raise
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
                if stopped_by_budget or stopped_by_rate_limit:
                    break
            if stopped_by_budget or stopped_by_rate_limit:
                break

    return RunSummary(
        results=results,
        output_path=output_path,
        stopped_by_budget=stopped_by_budget,
        stopped_by_rate_limit=stopped_by_rate_limit,
    )


def scorer_output_paths(experiment: ExperimentConfig) -> dict[str, Path]:
    """Return the result file path for each scorer.

    Accuracy writes to ``experiment.output``. Hallucination and consistency
    write to sibling files in the same folder.
    """
    base = Path(experiment.output)
    folder = base.parent
    return {
        "accuracy": base,
        "hallucination": folder / "hallucination.jsonl",
        "consistency": folder / "consistency.jsonl",
    }


def resolve_scorers(experiment: ExperimentConfig, only: str | None) -> list[str]:
    """Return the scorers to run for an experiment and an optional --only value."""
    if only is not None:
        only = only.strip().lower()
        if only not in SCORERS:
            raise ValueError(
                f"Unknown scorer {only!r}. Use one of {', '.join(SCORERS)}."
            )
        selected = [only]
    else:
        selected = ["accuracy"]
        if experiment.hallucination_dataset:
            selected.append("hallucination")
        selected.append("consistency")
    if "hallucination" in selected and not experiment.hallucination_dataset:
        raise ValueError(
            "This experiment has no hallucination_dataset. Add one to the YAML."
        )
    return selected


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Read JSONL rows, skipping blank lines."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _completed_result_keys(path: Path) -> set[tuple[str, str, str]]:
    return {
        (str(row.get("sample_id")), str(row.get("model")), str(row.get("prompt_name")))
        for row in _read_jsonl_rows(path)
        if "sample_id" in row and "model" in row and "prompt_name" in row
    }


def _completed_consistency_keys(path: Path) -> set[tuple[str, str]]:
    return {
        (str(row.get("sample_id")), str(row.get("model")))
        for row in _read_jsonl_rows(path)
        if "sample_id" in row and "model" in row
    }


def _accuracy_outputs(path: Path) -> dict[tuple[str, str, str], str]:
    outputs: dict[tuple[str, str, str], str] = {}
    for row in _read_jsonl_rows(path):
        if "sample_id" in row and "model" in row and "prompt_name" in row:
            key = (str(row["sample_id"]), str(row["model"]), str(row["prompt_name"]))
            outputs[key] = str(row.get("output", ""))
    return outputs


def _subject_client(
    model_config: ModelConfig,
    cache: DiskCache,
    budget: DailyBudget,
    temperature: float,
    client_factory: Callable[..., Any] | None,
) -> OpenAICompatibleClient:
    config = model_config.model_copy(update={"temperature": temperature})
    return OpenAICompatibleClient(config, cache, budget, client_factory=client_factory)


def run_evaluation(
    experiment: ExperimentConfig,
    settings: Settings,
    *,
    only: str | None = None,
    limit: int | None = None,
    client_factory: Callable[..., Any] | None = None,
    embedder: Embedder | None = None,
) -> EvaluationSummary:
    """Run accuracy, hallucination, and/or consistency with resume support.

    Completed result rows are skipped. API calls are also cached on disk.
    A budget stop or an exhausted HTTP 429 stops the run cleanly, keeps
    partial rows, and reports the stop reason.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")

    settings = apply_experiment_overrides(settings, experiment)
    selected = resolve_scorers(experiment, only)
    same_models = enforce_experiment_judge_independence(settings, experiment)
    same_by_model = {name: name in same_models for name in experiment.models}

    qa_samples = load_samples(experiment.dataset)
    if limit is not None:
        qa_samples = qa_samples[:limit]
    hall_samples: list[Sample] = []
    if "hallucination" in selected:
        assert experiment.hallucination_dataset is not None
        hall_samples = load_samples(experiment.hallucination_dataset)
        if limit is not None:
            hall_samples = hall_samples[:limit]

    prompts = load_prompts(experiment.prompts)
    paths = scorer_output_paths(experiment)
    for scorer_name in selected:
        paths[scorer_name].parent.mkdir(parents=True, exist_ok=True)

    cache = DiskCache(settings.cache_dir)
    budget = DailyBudget(
        settings.daily_request_budget, Path(settings.cache_dir) / "budget.json"
    )
    summary = EvaluationSummary(
        output_paths={name: paths[name] for name in selected},
        written={name: 0 for name in selected},
        skipped={name: 0 for name in selected},
        ran=selected,
    )
    judge_warned: set[tuple[str, str]] = set()

    try:
        if "accuracy" in selected:
            output_path = paths["accuracy"]
            completed = _completed_result_keys(output_path)
            with output_path.open("a", encoding="utf-8") as handle:
                for model_name in experiment.models:
                    model_config = settings.model_config_for(model_name)
                    subject_client = _subject_client(
                        model_config,
                        cache,
                        budget,
                        experiment.accuracy_temperature,
                        client_factory,
                    )
                    judge_client, _ = build_judge_client(
                        settings,
                        model_name,
                        cache=cache,
                        budget=budget,
                        client_factory=client_factory,
                        warned=judge_warned,
                    )
                    scorer = AccuracyScorer("judge", client=judge_client)
                    for prompt in prompts:
                        for sample in qa_samples:
                            key = (sample.id, model_name, prompt.name)
                            if key in completed:
                                summary.skipped["accuracy"] += 1
                                continue
                            rendered = prompt.render(input=sample.input)
                            start = time.perf_counter()
                            completion = _call_or_stop(
                                subject_client.complete, rendered
                            )
                            latency_ms = (time.perf_counter() - start) * 1000.0
                            score = _call_or_stop(
                                scorer.score,
                                completion.text,
                                reference=sample.reference or "",
                                input=sample.input,
                            )
                            verdict = bool(score.details.get("verdict"))
                            result = Result(
                                sample_id=sample.id,
                                model=model_name,
                                prompt_name=prompt.name,
                                output=completion.text,
                                cached=completion.cached,
                                usage=completion.usage,
                                latency_ms=latency_ms,
                                metadata={
                                    "judge_accuracy": 1.0 if verdict else 0.0,
                                    "judge_reasoning": str(
                                        score.details.get("reasoning", "")
                                    ),
                                    "judge_same_as_subject": same_by_model.get(
                                        model_name, False
                                    ),
                                },
                            )
                            handle.write(result.model_dump_json() + "\n")
                            handle.flush()
                            completed.add(key)
                            summary.written["accuracy"] += 1

        if "hallucination" in selected:
            output_path = paths["hallucination"]
            completed = _completed_result_keys(output_path)
            with output_path.open("a", encoding="utf-8") as handle:
                for model_name in experiment.models:
                    model_config = settings.model_config_for(model_name)
                    subject_client = _subject_client(
                        model_config,
                        cache,
                        budget,
                        experiment.accuracy_temperature,
                        client_factory,
                    )
                    judge_client, _ = build_judge_client(
                        settings,
                        model_name,
                        cache=cache,
                        budget=budget,
                        client_factory=client_factory,
                        warned=judge_warned,
                    )
                    scorer = HallucinationScorer(client=judge_client)
                    for prompt in prompts:
                        for sample in hall_samples:
                            key = (sample.id, model_name, prompt.name)
                            if key in completed:
                                summary.skipped["hallucination"] += 1
                                continue
                            rendered = prompt.render(input=sample.input)
                            start = time.perf_counter()
                            completion = _call_or_stop(
                                subject_client.complete, rendered
                            )
                            latency_ms = (time.perf_counter() - start) * 1000.0
                            context = str(
                                sample.metadata.get("context") or sample.reference or ""
                            )
                            score = _call_or_stop(
                                scorer.score, completion.text, context=context
                            )
                            metadata = dict(score.details)
                            metadata["answerable"] = bool(
                                sample.metadata.get("answerable", True)
                            )
                            metadata["judge_same_as_subject"] = same_by_model.get(
                                model_name, False
                            )
                            result = Result(
                                sample_id=sample.id,
                                model=model_name,
                                prompt_name=prompt.name,
                                output=completion.text,
                                cached=completion.cached,
                                usage=completion.usage,
                                latency_ms=latency_ms,
                                metadata=metadata,
                            )
                            handle.write(result.model_dump_json() + "\n")
                            handle.flush()
                            completed.add(key)
                            summary.written["hallucination"] += 1

        if "consistency" in selected:
            output_path = paths["consistency"]
            completed = _completed_consistency_keys(output_path)
            baselines = _accuracy_outputs(paths["accuracy"])
            baseline_prompt = prompts[0]
            with output_path.open("a", encoding="utf-8") as handle:
                for model_name in experiment.models:
                    model_config = settings.model_config_for(model_name)
                    subject_client = _subject_client(
                        model_config,
                        cache,
                        budget,
                        experiment.consistency_temperature,
                        client_factory,
                    )
                    baseline_client = _subject_client(
                        model_config,
                        cache,
                        budget,
                        experiment.accuracy_temperature,
                        client_factory,
                    )
                    judge_client, _ = build_judge_client(
                        settings,
                        model_name,
                        cache=cache,
                        budget=budget,
                        client_factory=client_factory,
                        warned=judge_warned,
                    )
                    scorer = ConsistencyScorer(
                        subject_client,
                        judge_client=judge_client,
                        n=experiment.consistency_repeats,
                        n_paraphrases=experiment.consistency_paraphrases,
                        temperature=experiment.consistency_temperature,
                        embedder=embedder,
                    )
                    for sample in qa_samples:
                        key = (sample.id, model_name)
                        if key in completed:
                            summary.skipped["consistency"] += 1
                            continue
                        baseline = baselines.get(
                            (sample.id, model_name, baseline_prompt.name)
                        )
                        if baseline is None:
                            rendered = baseline_prompt.render(input=sample.input)
                            completion = _call_or_stop(
                                baseline_client.complete, rendered
                            )
                            baseline = completion.text
                        self_score = _call_or_stop(
                            scorer.self_consistency,
                            sample.input,
                            n=experiment.consistency_repeats,
                            temperature=experiment.consistency_temperature,
                        )
                        paraphrase_score = _call_or_stop(
                            scorer.paraphrase_consistency,
                            sample.input,
                            baseline,
                            n_paraphrases=experiment.consistency_paraphrases,
                        )
                        self_agreement = float(self_score.score)
                        cosine_mean = float(
                            paraphrase_score.details["mean_similarity"]
                        )
                        judge_same_rate = float(
                            paraphrase_score.details["judge_same_rate"]
                        )
                        row = {
                            "sample_id": sample.id,
                            "model": model_name,
                            "question": sample.input,
                            "baseline_output": baseline,
                            "repeated_answers": list(
                                self_score.details.get("answers", [])
                            ),
                            "self_agreement": self_agreement,
                            "paraphrase_cosine_mean": cosine_mean,
                            "paraphrase_judge_same_rate": judge_same_rate,
                            "consistency_score": (
                                self_agreement + cosine_mean + judge_same_rate
                            )
                            / 3.0,
                        }
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        handle.flush()
                        completed.add(key)
                        summary.written["consistency"] += 1
    except _RunStopped as stop:
        summary.stopped_reason = stop.reason

    return summary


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
