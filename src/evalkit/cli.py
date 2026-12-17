"""EvalKit command-line interface."""

from pathlib import Path

import typer

from evalkit.config import load_experiment, load_settings
from evalkit.report import (
    DEFAULT_CHARTS_DIR,
    DEFAULT_DATASET_PATH,
    DEFAULT_LABELS_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_RESULTS_PATH,
    build_report,
)
from evalkit.runner import run_experiment

app = typer.Typer(help="Evaluate LLM outputs for accuracy, hallucination, and consistency.")


@app.callback()
def main() -> None:
    """EvalKit command group."""


@app.command()
def run(
    config: Path = typer.Option(
        Path("experiments/example.yaml"),
        "--config",
        "-c",
        exists=True,
        dir_okay=False,
        help="Experiment YAML file.",
    ),
) -> None:
    """Run every sample x model x prompt combination and save JSONL results."""
    try:
        settings = load_settings()
        experiment = load_experiment(config)
        summary = run_experiment(experiment, settings)
    except Exception as exc:  # noqa: BLE001 - show a clean CLI error
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    if summary.stopped_by_budget:
        typer.echo("Daily request budget reached. Stopped early.")
    typer.echo(f"Saved {len(summary.results)} results to {summary.output_path}")


@app.command()
def report(
    results: Path = typer.Option(
        DEFAULT_RESULTS_PATH,
        "--results",
        exists=True,
        dir_okay=False,
        help="Results JSONL file from an experiment run.",
    ),
    dataset: Path = typer.Option(
        DEFAULT_DATASET_PATH,
        "--dataset",
        exists=True,
        dir_okay=False,
        help="Dataset JSONL file with reference answers and categories.",
    ),
    labels: Path = typer.Option(
        DEFAULT_LABELS_PATH,
        "--labels",
        dir_okay=False,
        help="Human label JSONL file for judge reliability.",
    ),
    output: Path = typer.Option(
        DEFAULT_REPORT_PATH,
        "--output",
        "-o",
        dir_okay=False,
        help="Markdown report file to write.",
    ),
    charts_dir: Path = typer.Option(
        DEFAULT_CHARTS_DIR,
        "--charts-dir",
        file_okay=False,
        help="Directory for chart images.",
    ),
) -> None:
    """Build a markdown report with scores, charts, costs, and failures."""
    try:
        settings = load_settings()
        path = build_report(
            results,
            dataset,
            labels,
            output,
            charts_dir,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001 - show a clean CLI error
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    typer.echo(f"Saved report to {path}")
