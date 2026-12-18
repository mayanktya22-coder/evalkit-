"""EvalKit command-line interface."""

import shlex
from pathlib import Path

import typer

from evalkit.config import (
    apply_experiment_overrides,
    enforce_experiment_judge_independence,
    load_experiment,
    load_settings,
)
from evalkit.export import export_demo
from evalkit.labeling import DEFAULT_LABELS_PATH as LABEL_LABELS_PATH
from evalkit.labeling import (
    DEFAULT_STATE_PATH,
    run_labeling,
)
from evalkit.planner import (
    format_per_item_costs,
    format_plan,
    plan_requests,
)
from evalkit.report import (
    DEFAULT_CHARTS_DIR,
    DEFAULT_DATASET_PATH,
    DEFAULT_LABELS_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_RESULTS_PATH,
    build_report,
)
from evalkit.runner import run_evaluation, run_experiment
from evalkit.validation import format_report, validate_data

app = typer.Typer(help="Evaluate LLM outputs for accuracy, hallucination, and consistency.")


@app.callback()
def main() -> None:
    """EvalKit command group."""


def _resume_command(config: Path, only: str | None, limit: int | None) -> str:
    parts = ["evalkit", "run", "--config", str(config)]
    if only is not None:
        parts.extend(["--only", only])
    if limit is not None:
        parts.extend(["--limit", str(limit)])
    return " ".join(shlex.quote(part) for part in parts)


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
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print planned API request counts and exit without calling a model.",
    ),
    only: str | None = typer.Option(
        None,
        "--only",
        help="Run one scorer only: accuracy, hallucination, or consistency.",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        help="Run only the first N items of each dataset.",
    ),
) -> None:
    """Run an experiment and save JSONL results.

    Completed items are skipped on a rerun. Use --limit for a small smoke
    test and --only to run one scorer in its own session.
    """
    try:
        experiment = load_experiment(config)
        settings = load_settings(
            budget_env=experiment.daily_request_budget_env
            or "DAILY_REQUEST_BUDGET"
        )
        settings = apply_experiment_overrides(settings, experiment)
        if limit is not None and limit < 1:
            raise ValueError("--limit must be at least 1")
        if dry_run:
            same_models = enforce_experiment_judge_independence(
                settings, experiment
            )
            if same_models:
                typer.echo(
                    "WARNING: judge model is the same as model(s) under test: "
                    + ", ".join(same_models)
                )
            try:
                plan = plan_requests(
                    experiment, settings, only=only, limit=limit
                )
            except FileNotFoundError as exc:
                typer.echo(f"Dry run: {config}")
                typer.echo("No API requests were made.")
                typer.echo(f"Cannot count requests: {exc}")
                typer.echo("")
                typer.echo(format_per_item_costs(experiment, only=only))
                raise typer.Exit(code=1) from None
            typer.echo(
                format_plan(plan, experiment, settings, config_path=config)
            )
            typer.echo(
                "Judge independence: OK (judge "
                f"{settings.judge_model!r} differs from all models under test)"
                if not same_models
                else "Judge independence: WARNING (allow_same_judge is true)"
            )
            return
        use_batched_run = (
            bool(experiment.hallucination_dataset)
            or only is not None
            or limit is not None
        )
        if use_batched_run:
            summary = run_evaluation(
                experiment, settings, only=only, limit=limit
            )
        else:
            summary = run_experiment(experiment, settings)
    except typer.Exit:
        raise
    except Exception as exc:  # noqa: BLE001 - show a clean CLI error
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None

    resume_command = _resume_command(config, only, limit)
    if use_batched_run:
        for scorer_name in summary.ran:
            typer.echo(
                f"Saved {summary.written[scorer_name]} new {scorer_name} "
                f"results to {summary.output_paths[scorer_name]} "
                f"({summary.skipped[scorer_name]} already done, skipped)"
            )
        if summary.stopped_reason == "budget":
            typer.echo(
                "Stopped early: daily request budget reached. "
                "Partial results are saved."
            )
        elif summary.stopped_reason == "rate_limit":
            typer.echo(
                "Stopped early: HTTP 429 rate limit. Partial results are saved."
            )
        if summary.stopped_reason:
            typer.echo("To resume, run the same command again:")
            typer.echo(f"  {resume_command}")
            typer.echo("Completed items are skipped, so no finished work is lost.")
        return

    if summary.stopped_by_budget:
        typer.echo("Daily request budget reached. Stopped early.")
    if summary.stopped_by_rate_limit:
        typer.echo("Stopped early: HTTP 429 rate limit.")
    if summary.stopped_by_budget or summary.stopped_by_rate_limit:
        typer.echo("To resume, run the same command again:")
        typer.echo(f"  {resume_command}")
    typer.echo(f"Saved {len(summary.results)} results to {summary.output_path}")


@app.command()
def label(
    config: Path = typer.Option(
        Path("experiments/real_run.yaml"),
        "--config",
        "-c",
        exists=True,
        dir_okay=False,
        help="Experiment YAML file with the real dataset paths.",
    ),
    n: int = typer.Option(
        50,
        "--n",
        min=1,
        help="Number of outputs to sample for labeling.",
    ),
    seed: int = typer.Option(
        0,
        "--seed",
        help="Random seed for the stratified sample.",
    ),
    labels: Path = typer.Option(
        LABEL_LABELS_PATH,
        "--labels",
        dir_okay=False,
        help="Human label JSONL file to write and resume.",
    ),
    state: Path = typer.Option(
        DEFAULT_STATE_PATH,
        "--state",
        dir_okay=False,
        help="Saved sampling session file for resume.",
    ),
) -> None:
    """Blindly label sampled real outputs, then show judge calibration."""
    try:
        experiment = load_experiment(config)
        run_labeling(
            experiment,
            n=n,
            seed=seed,
            labels_path=labels,
            state_path=state,
        )
    except Exception as exc:  # noqa: BLE001 - show a clean CLI error
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None


@app.command("export-demo")
def export_demo_cmd(
    config: Path = typer.Option(
        Path("experiments/real_run.yaml"),
        "--config",
        "-c",
        exists=True,
        dir_okay=False,
        help="Experiment YAML file with the real dataset paths.",
    ),
    results: Path = typer.Option(
        Path("results"),
        "--results",
        file_okay=False,
        help="Folder with real result artifacts.",
    ),
    demo: Path = typer.Option(
        Path("demo_results"),
        "--demo",
        file_okay=False,
        help="Demo folder to replace with the real result bundle.",
    ),
    labels: Path = typer.Option(
        Path("data/human_labels.jsonl"),
        "--labels",
        dir_okay=False,
        help="Human label JSONL file to include when labels are real.",
    ),
) -> None:
    """Copy real results into demo_results/ after safety checks."""
    try:
        experiment = load_experiment(config)
        manifest = export_demo(
            experiment,
            results_dir=results,
            demo_dir=demo,
            labels_path=labels,
        )
    except Exception as exc:  # noqa: BLE001 - show a clean CLI error
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"Exported {manifest['items']} result rows to {demo} "
        f"(synthetic=false, labels_real={manifest['labels_real']})."
    )


@app.command("validate-data")
def validate_data_cmd(
    file: Path = typer.Argument(
        ...,
        exists=True,
        dir_okay=False,
        help="Dataset JSONL file to validate.",
    ),
) -> None:
    """Validate a dataset JSONL file before a real run."""
    report = validate_data(file)
    typer.echo(format_report(report))
    if not report.ok:
        raise typer.Exit(code=1)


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
