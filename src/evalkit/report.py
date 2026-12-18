"""Build results/report.md: scores, charts, cost, reliability, and failures."""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from evalkit.calibration import (
    SYNTHETIC_LABELS_WARNING,
    CalibrationReport,
    calibrate,
    load_human_labels,
)
from evalkit.config import Settings
from evalkit.datasets import load_samples
from evalkit.schemas import Result, Sample
from evalkit.scorers.accuracy import token_f1
from evalkit.stats import PairedBootstrapResult, bootstrap_ci, paired_bootstrap_test

DEFAULT_RESULTS_PATH = Path("results/sample_qa.jsonl")
DEFAULT_DATASET_PATH = Path("data/sample_qa.jsonl")
DEFAULT_LABELS_PATH = Path("data/human_labels.jsonl")
DEFAULT_REPORT_PATH = Path("results/report.md")
DEFAULT_CHARTS_DIR = Path("results/charts")


@dataclass(frozen=True)
class ScoredOutput:
    """One result with its local token-F1 score and sample category."""

    result: Result
    sample: Sample
    score: float
    category: str


@dataclass(frozen=True)
class ModelStats:
    """Mean score and bootstrap interval for one model."""

    model: str
    n: int
    mean: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class CategoryStats:
    """Mean score for one model in one category."""

    category: str
    model: str
    n: int
    mean: float


@dataclass(frozen=True)
class UsageStats:
    """Token usage, estimated cost, and latency for one model."""

    model: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    mean_latency_ms: float | None


def load_results(path: str | Path) -> list[Result]:
    """Load Result records from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Results file not found: {file_path}")
    results: list[Result] = []
    for line_number, raw_line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            results.append(Result.model_validate_json(line))
        except Exception as exc:  # noqa: BLE001 - add the line number
            raise ValueError(f"{file_path}:{line_number}: invalid result: {exc}") from exc
    return results


def score_outputs(
    results: Sequence[Result], samples: Sequence[Sample]
) -> list[ScoredOutput]:
    """Score every output with token F1 against the sample reference."""
    by_id = {sample.id: sample for sample in samples}
    scored: list[ScoredOutput] = []
    for result in results:
        if result.sample_id not in by_id:
            raise ValueError(f"Sample id {result.sample_id!r} is not in the dataset.")
        sample = by_id[result.sample_id]
        score = token_f1(result.output, sample.reference or "")
        category = str(sample.metadata.get("category", "uncategorized"))
        scored.append(
            ScoredOutput(
                result=result,
                sample=sample,
                score=score,
                category=category,
            )
        )
    return scored


def model_order(scored: Sequence[ScoredOutput]) -> list[str]:
    """Return model names in first-seen order."""
    seen: list[str] = []
    for item in scored:
        if item.result.model not in seen:
            seen.append(item.result.model)
    return seen


def summarize_models(
    scored: Sequence[ScoredOutput],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> list[ModelStats]:
    """Return mean score and bootstrap CI for each model."""
    stats: list[ModelStats] = []
    for model in model_order(scored):
        scores = [item.score for item in scored if item.result.model == model]
        interval = bootstrap_ci(
            scores,
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
        )
        stats.append(
            ModelStats(
                model=model,
                n=len(scores),
                mean=interval.mean,
                ci_low=interval.low,
                ci_high=interval.high,
            )
        )
    return stats


def summarize_categories(scored: Sequence[ScoredOutput]) -> list[CategoryStats]:
    """Return mean score for each category and model."""
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for item in scored:
        groups[(item.category, item.result.model)].append(item.score)
    stats: list[CategoryStats] = []
    for (category, model), scores in sorted(groups.items()):
        stats.append(
            CategoryStats(
                category=category,
                model=model,
                n=len(scores),
                mean=sum(scores) / len(scores),
            )
        )
    return stats


def summarize_usage(
    scored: Sequence[ScoredOutput], settings: Settings | None = None
) -> list[UsageStats]:
    """Return token usage, estimated cost, and mean latency for each model."""
    stats: list[UsageStats] = []
    for model in model_order(scored):
        items = [item for item in scored if item.result.model == model]
        prompt_tokens = 0
        completion_tokens = 0
        latencies: list[float] = []
        for item in items:
            usage = item.result.usage or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            if item.result.latency_ms is not None:
                latencies.append(float(item.result.latency_ms))

        rate_in = 0.0
        rate_out = 0.0
        if settings is not None and model in settings.models:
            model_config = settings.models[model]
            rate_in = model_config.input_cost_per_1m
            rate_out = model_config.output_cost_per_1m
        cost = prompt_tokens / 1_000_000 * rate_in + (
            completion_tokens / 1_000_000 * rate_out
        )
        stats.append(
            UsageStats(
                model=model,
                calls=len(items),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_usd=cost,
                mean_latency_ms=(
                    sum(latencies) / len(latencies) if latencies else None
                ),
            )
        )
    return stats


def pairwise_tests(
    scored: Sequence[ScoredOutput],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> list[tuple[str, str, PairedBootstrapResult]]:
    """Run a paired bootstrap test of each model against the first model."""
    models = model_order(scored)
    if len(models) < 2:
        return []
    baseline = models[0]
    base_scores = {
        (item.result.sample_id, item.result.prompt_name): item.score
        for item in scored
        if item.result.model == baseline
    }
    tests: list[tuple[str, str, PairedBootstrapResult]] = []
    for other in models[1:]:
        other_scores = {
            (item.result.sample_id, item.result.prompt_name): item.score
            for item in scored
            if item.result.model == other
        }
        keys = sorted(set(base_scores) & set(other_scores))
        if not keys:
            continue
        result = paired_bootstrap_test(
            [base_scores[key] for key in keys],
            [other_scores[key] for key in keys],
            confidence=confidence,
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
        )
        tests.append((baseline, other, result))
    return tests


def make_charts(
    scored: Sequence[ScoredOutput],
    model_stats: Sequence[ModelStats],
    charts_dir: str | Path,
) -> list[Path]:
    """Write score charts with matplotlib and return the chart paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(charts_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    if model_stats:
        fig, ax = plt.subplots(
            figsize=(max(5.0, 1.6 * len(model_stats) + 2.0), 4.0)
        )
        names = [item.model for item in model_stats]
        means = [item.mean for item in model_stats]
        lower = [max(0.0, item.mean - item.ci_low) for item in model_stats]
        upper = [max(0.0, item.ci_high - item.mean) for item in model_stats]
        ax.bar(names, means, yerr=[lower, upper], capsize=6, color="#4C78A8")
        ax.set_ylabel("Mean score")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Mean score by model (95% bootstrap CI)")
        fig.tight_layout()
        path = directory / "score_by_model.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)

    categories = sorted({item.category for item in scored})
    models = model_order(scored)
    if categories and models:
        means_by_group: dict[tuple[str, str], float] = {}
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for item in scored:
            groups[(item.category, item.result.model)].append(item.score)
        for key, scores in groups.items():
            means_by_group[key] = sum(scores) / len(scores)

        fig, ax = plt.subplots(figsize=(max(6.0, 1.8 * len(categories)), 4.2))
        width = 0.8 / len(models)
        positions = list(range(len(categories)))
        for index, model in enumerate(models):
            offset = (index - (len(models) - 1) / 2.0) * width
            values = [
                means_by_group.get((category, model), 0.0) for category in categories
            ]
            ax.bar(
                [position + offset for position in positions],
                values,
                width=width,
                label=model,
            )
        ax.set_xticks(positions)
        ax.set_xticklabels(categories, rotation=20, ha="right")
        ax.set_ylabel("Mean score")
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Mean score by category")
        ax.legend()
        fig.tight_layout()
        path = directory / "category_scores.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)

    return paths


def _clean_cell(text: str, limit: int = 160) -> str:
    """Make text safe for one markdown table cell."""
    collapsed = " ".join(text.split())
    if len(collapsed) > limit:
        collapsed = collapsed[: limit - 3] + "..."
    return collapsed.replace("|", "\\|")


def _image_link(chart: Path, output_path: Path) -> str:
    """Return a markdown image path relative to the report file."""
    relative = os.path.relpath(chart, output_path.parent)
    return relative.replace(os.sep, "/")


def _load_calibration(
    labels_path: Path,
) -> tuple[CalibrationReport | None, str]:
    """Load human labels once and return the calibration report or a message."""
    if not labels_path.exists():
        return None, f"Human label file not found: `{labels_path}`."
    items = load_human_labels(labels_path)
    if not items:
        return None, f"No human labels found in `{labels_path}`."
    return calibrate(items), ""


def _honest_reporting_lines(
    model_stats: Sequence[ModelStats],
    tests: Sequence[tuple[str, str, PairedBootstrapResult]],
    calibration: CalibrationReport | None,
    *,
    min_n: int = 50,
    min_kappa: float = 0.4,
) -> list[str]:
    """Build the honest reporting section: sample sizes, significance, warnings."""
    lines = [
        "## Honest reporting",
        "",
        "| Model | Outputs (n) |",
        "|---|---:|",
    ]
    for stat in model_stats:
        lines.append(f"| {_clean_cell(stat.model)} | {stat.n} |")
    lines.append("")

    if tests:
        lines.append("Differences between models (paired bootstrap test):")
        lines.append("")
        for model_a, model_b, result in tests:
            if result.significant:
                verdict = "statistically significant"
            else:
                verdict = "not statistically significant"
            lines.append(
                f"- `{model_a}` vs `{model_b}`: mean difference "
                f"{result.mean_difference:+.3f}, p = {result.p_value:.4f} "
                f"({verdict})."
            )
        lines.append("")
    else:
        lines.extend(
            [
                "Differences between models: not tested (fewer than two models).",
                "",
            ]
        )

    warnings: list[str] = []
    for stat in model_stats:
        if stat.n < min_n:
            warnings.append(
                f"Small sample: `{stat.model}` has n = {stat.n} outputs "
                f"(less than {min_n}). Its score is uncertain."
            )
    if calibration is not None and calibration.cohen_kappa < min_kappa:
        warnings.append(
            f"Weak judge agreement: Cohen's kappa is "
            f"{calibration.cohen_kappa:.3f} (less than {min_kappa}). "
            "Judge labels may be unreliable."
        )
    if warnings:
        lines.append("Warnings:")
        lines.append("")
        for warning in warnings:
            lines.append(f"> **Warning:** {warning}")
            lines.append("")
    else:
        lines.extend(["No warnings.", ""])
    return lines


def _judge_reliability_lines(
    labels_path: Path,
    report: CalibrationReport | None = None,
    message: str = "",
) -> list[str]:
    """Build the judge reliability markdown section."""
    lines = ["## Judge reliability", ""]
    if report is None:
        if not message:
            message = f"No human labels found in `{labels_path}`."
        lines.append(message)
        lines.append("")
        return lines
    lines.extend(
        [
            f"Human labels from `{labels_path}` ({report.n} labelled pairs).",
            "",
        ]
    )
    if report.synthetic:
        lines.extend([f"> **{SYNTHETIC_LABELS_WARNING}**", ""])
    lines.extend(
        [
            "| Metric | Value |",
            "|---|---:|",
            f"| Percent agreement | {report.percent_agreement:.1f}% |",
            f"| Cohen's kappa | {report.cohen_kappa:.3f} |",
            "",
        ]
    )
    if report.disagreements:
        joined = ", ".join(f"`{item_id}`" for item_id in report.disagreements)
        lines.append(f"Disagreements: {joined}")
    else:
        lines.append("No disagreements.")
    lines.append("")
    return lines


def build_report(
    results_path: str | Path = DEFAULT_RESULTS_PATH,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    labels_path: str | Path = DEFAULT_LABELS_PATH,
    output_path: str | Path = DEFAULT_REPORT_PATH,
    charts_dir: str | Path = DEFAULT_CHARTS_DIR,
    *,
    settings: Settings | None = None,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
    max_failures: int = 10,
) -> Path:
    """Build the markdown report and write it to output_path."""
    results = load_results(results_path)
    if not results:
        raise ValueError(f"No results found in {results_path}.")
    samples = load_samples(dataset_path)
    scored = score_outputs(results, samples)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    model_stats = summarize_models(
        scored, confidence=confidence, n_resamples=n_resamples, seed=seed
    )
    category_stats = summarize_categories(scored)
    usage_stats = summarize_usage(scored, settings)
    tests = pairwise_tests(
        scored, confidence=confidence, n_resamples=n_resamples, seed=seed
    )
    calibration, calibration_message = _load_calibration(Path(labels_path))
    chart_paths = make_charts(scored, model_stats, charts_dir)

    lines: list[str] = [
        "# EvalKit report",
        "",
        f"Generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        "",
        f"- Results: `{results_path}`",
        f"- Dataset: `{dataset_path}`",
        "- Scoring: token F1 against the reference answer",
        "",
        "## Summary",
        "",
        "| Model | Outputs | Mean score | "
        f"{int(round(confidence * 100))}% CI |",
        "|---|---:|---:|---|",
    ]
    for stat in model_stats:
        lines.append(
            f"| {_clean_cell(stat.model)} | {stat.n} | {stat.mean:.3f} | "
            f"[{stat.ci_low:.3f}, {stat.ci_high:.3f}] |"
        )
    lines.append("")

    lines.extend(
        _honest_reporting_lines(model_stats, tests, calibration)
    )

    if tests:
        lines.extend(
            [
                "### Paired bootstrap significance",
                "",
                "Positive mean difference means the first model scored higher.",
                "",
                "| Model A | Model B | Pairs | Mean difference | CI | p-value | Significant |",
                "|---|---|---:|---:|---|---:|---|",
            ]
        )
        for model_a, model_b, result in tests:
            marker = "yes" if result.significant else "no"
            lines.append(
                f"| {_clean_cell(model_a)} | {_clean_cell(model_b)} | "
                f"{result.n_pairs} | {result.mean_difference:+.3f} | "
                f"[{result.ci_low:+.3f}, {result.ci_high:+.3f}] | "
                f"{result.p_value:.4f} | {marker} |"
            )
        lines.append("")

    lines.extend(["## Charts", ""])
    if chart_paths:
        for chart in chart_paths:
            title = chart.stem.replace("_", " ")
            link = _image_link(chart, output)
            lines.append(f"![{title}]({link})")
            lines.append("")
    else:
        lines.extend(["No charts could be made.", ""])

    lines.extend(
        [
            "## Per-category breakdown",
            "",
            "| Category | Model | Outputs | Mean score |",
            "|---|---|---:|---:|",
        ]
    )
    for stat in category_stats:
        lines.append(
            f"| {_clean_cell(stat.category)} | {_clean_cell(stat.model)} | "
            f"{stat.n} | {stat.mean:.3f} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Cost and latency",
            "",
            "| Model | Calls | Prompt tokens | Completion tokens | "
            "Estimated cost (USD) | Mean latency (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for stat in usage_stats:
        latency = (
            f"{stat.mean_latency_ms:.1f}"
            if stat.mean_latency_ms is not None
            else "n/a"
        )
        lines.append(
            f"| {_clean_cell(stat.model)} | {stat.calls} | "
            f"{stat.prompt_tokens} | {stat.completion_tokens} | "
            f"{stat.cost_usd:.4f} | {latency} |"
        )
    lines.extend(
        [
            "",
            "Cost uses `input_cost_per_1m` and `output_cost_per_1m` from "
            "`evalkit.yaml`. The default is 0.",
            "",
        ]
    )

    lines.extend(
        _judge_reliability_lines(
            Path(labels_path), calibration, calibration_message
        )
    )

    lines.extend(["## Failure gallery", ""])
    worst = sorted(scored, key=lambda item: item.score)[:max_failures]
    if worst:
        lines.extend(
            [
                "Ten lowest-scoring outputs.",
                "",
                "| Rank | Sample | Model | Prompt | Category | Score | Output |",
                "|---:|---|---|---|---|---:|---|",
            ]
        )
        for rank, item in enumerate(worst, start=1):
            lines.append(
                f"| {rank} | {_clean_cell(item.result.sample_id)} | "
                f"{_clean_cell(item.result.model)} | "
                f"{_clean_cell(item.result.prompt_name)} | "
                f"{_clean_cell(item.category)} | {item.score:.3f} | "
                f"{_clean_cell(item.result.output)} |"
            )
    else:
        lines.append("No outputs to show.")
    lines.append("")

    output.write_text("\n".join(lines), encoding="utf-8")
    return output
