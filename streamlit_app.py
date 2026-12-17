"""Lightweight Streamlit results & report viewer for EvalKit (no live API calls)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evalkit.calibration import SYNTHETIC_LABELS_WARNING, LabelItem, calibrate  # noqa: E402
from evalkit.config import Settings, load_settings  # noqa: E402
from evalkit.report import (  # noqa: E402
    ScoredOutput,
    make_charts,
    pairwise_tests,
    score_outputs,
    summarize_categories,
    summarize_models,
    summarize_usage,
)
from evalkit.schemas import Result, Sample  # noqa: E402
from evalkit.viewer import (  # noqa: E402
    build_markdown_export,
    demo_results,
    filter_scored_outputs,
    parse_labels_text,
    parse_results_text,
    parse_samples_text,
    summarize_prompts,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CONFIG_PATH = ROOT / "evalkit.yaml"


def _discover_jsonl(directory: Path) -> list[Path]:
    """Return sorted JSONL files in directory if it exists."""
    if not directory.exists():
        return []
    return sorted(path for path in directory.glob("*.jsonl") if path.is_file())


def _load_repo_settings() -> Settings:
    """Load evalkit.yaml if present without requiring .env secrets."""
    if CONFIG_PATH.exists():
        return load_settings(config_path=CONFIG_PATH, env_path=ROOT / ".env")
    return Settings()


def _load_default_samples(dataset_files: list[Path]) -> tuple[list[Sample], str]:
    """Load the default dataset JSONL from data/."""
    default_path = DATA_DIR / "sample_qa.jsonl"
    target = default_path if default_path.exists() else dataset_files[0]
    return parse_samples_text(target.read_text(encoding="utf-8"), target.name), target.name


def _load_default_labels() -> tuple[list[LabelItem], str | None]:
    """Load data/human_labels.jsonl if present."""
    labels_path = DATA_DIR / "human_labels.jsonl"
    if not labels_path.exists():
        return [], None
    return (
        parse_labels_text(labels_path.read_text(encoding="utf-8"), labels_path.name),
        labels_path.name,
    )


def _select_inputs(
    result_files: list[Path], dataset_files: list[Path]
) -> tuple[str, list[Result], list[Sample], list[LabelItem], str | None]:
    """Render sidebar data-source controls and return loaded records."""
    modes = ["Built-in demo", "Upload JSONL files"]
    if result_files:
        modes.insert(0, "Repo files")

    source_mode = st.sidebar.radio("Data source", modes, index=0)

    if source_mode == "Upload JSONL files":
        uploaded_results = st.sidebar.file_uploader(
            "Results JSONL", type=["jsonl", "json"], key="results_upload"
        )
        uploaded_dataset = st.sidebar.file_uploader(
            "Dataset JSONL (optional, defaults to sample_qa.jsonl)",
            type=["jsonl", "json"],
            key="dataset_upload",
        )
        uploaded_labels = st.sidebar.file_uploader(
            "Human labels JSONL (optional)",
            type=["jsonl", "json"],
            key="labels_upload",
        )

        if uploaded_results is None:
            st.info(
                "Upload a `results/*.jsonl` file in the sidebar to inspect your run, "
                "or switch to **Built-in demo** to explore sample data."
            )
            st.stop()

        results = parse_results_text(
            uploaded_results.getvalue().decode("utf-8"), uploaded_results.name
        )
        if uploaded_dataset is not None:
            samples = parse_samples_text(
                uploaded_dataset.getvalue().decode("utf-8"), uploaded_dataset.name
            )
        elif dataset_files:
            samples, _ = _load_default_samples(dataset_files)
        else:
            raise FileNotFoundError("Please upload a dataset JSONL file.")

        if uploaded_labels is not None:
            labels = parse_labels_text(
                uploaded_labels.getvalue().decode("utf-8"), uploaded_labels.name
            )
            labels_name: str | None = uploaded_labels.name
        else:
            labels, labels_name = _load_default_labels()
        return source_mode, results, samples, labels, labels_name

    if source_mode == "Repo files":
        chosen_results = st.sidebar.selectbox(
            "Results file",
            result_files,
            format_func=lambda path: path.name,
        )
        chosen_dataset = st.sidebar.selectbox(
            "Dataset file",
            dataset_files,
            format_func=lambda path: path.name,
        )
        results = parse_results_text(
            chosen_results.read_text(encoding="utf-8"), chosen_results.name
        )
        samples = parse_samples_text(
            chosen_dataset.read_text(encoding="utf-8"), chosen_dataset.name
        )
        labels, labels_name = _load_default_labels()
        return source_mode, results, samples, labels, labels_name

    samples, _ = _load_default_samples(dataset_files)
    labels, labels_name = _load_default_labels()
    return source_mode, demo_results(), samples, labels, labels_name


def _render_overview_tab(
    scored: list[ScoredOutput],
    *,
    confidence: float,
    n_resamples: int,
) -> None:
    """Render summary table, paired bootstrap significance, and charts."""
    model_stats = summarize_models(
        scored, confidence=confidence, n_resamples=n_resamples, seed=0
    )
    ci_label = f"{int(round(confidence * 100))}% CI"
    st.subheader("Model summary (token F1)")
    st.dataframe(
        [
            {
                "Model": stat.model,
                "Outputs": stat.n,
                "Mean score": round(stat.mean, 3),
                ci_label: f"[{stat.ci_low:.3f}, {stat.ci_high:.3f}]",
            }
            for stat in model_stats
        ],
        use_container_width=True,
        hide_index=True,
    )

    tests = pairwise_tests(
        scored, confidence=confidence, n_resamples=n_resamples, seed=0
    )
    if tests:
        st.subheader("Paired bootstrap significance")
        st.caption("Positive mean difference means the first model scored higher.")
        st.dataframe(
            [
                {
                    "Model A": model_a,
                    "Model B": model_b,
                    "Pairs": res.n_pairs,
                    "Mean difference": f"{res.mean_difference:+.3f}",
                    ci_label: f"[{res.ci_low:+.3f}, {res.ci_high:+.3f}]",
                    "p-value": round(res.p_value, 4),
                    "Significant": "yes" if res.significant else "no",
                }
                for model_a, model_b, res in tests
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Charts")
    with TemporaryDirectory() as tmp_dir:
        chart_paths = make_charts(scored, model_stats, tmp_dir)
        if not chart_paths:
            st.info("No charts available for the current filter selection.")
            return
        columns = st.columns(len(chart_paths))
        for column, chart_path in zip(columns, chart_paths, strict=True):
            with column:
                st.image(
                    chart_path.read_bytes(),
                    caption=chart_path.stem.replace("_", " ").title(),
                    use_container_width=True,
                )


def _render_breakdown_tab(scored: list[ScoredOutput], settings: Settings) -> None:
    """Render category breakdown, prompt breakdown, and usage/cost tables."""
    col_cat, col_prompt = st.columns(2)
    with col_cat:
        st.subheader("Per-category breakdown")
        st.dataframe(
            [
                {
                    "Category": stat.category,
                    "Model": stat.model,
                    "Outputs": stat.n,
                    "Mean score": round(stat.mean, 3),
                }
                for stat in summarize_categories(scored)
            ],
            use_container_width=True,
            hide_index=True,
        )

    with col_prompt:
        st.subheader("Per-prompt breakdown")
        st.dataframe(
            [
                {
                    "Prompt": stat.prompt_name,
                    "Model": stat.model,
                    "Outputs": stat.n,
                    "Mean score": round(stat.mean, 3),
                }
                for stat in summarize_prompts(scored)
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Token usage, estimated cost & latency")
    st.dataframe(
        [
            {
                "Model": stat.model,
                "Calls": stat.calls,
                "Prompt tokens": stat.prompt_tokens,
                "Completion tokens": stat.completion_tokens,
                "Estimated cost (USD)": f"{stat.cost_usd:.4f}",
                "Mean latency (ms)": (
                    f"{stat.mean_latency_ms:.1f}"
                    if stat.mean_latency_ms is not None
                    else "n/a"
                ),
            }
            for stat in summarize_usage(scored, settings)
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Cost uses `input_cost_per_1m` and `output_cost_per_1m` from `evalkit.yaml` (default 0)."
    )


def _render_calibration_tab(labels: list[LabelItem], labels_name: str | None) -> None:
    """Render human vs. judge calibration metrics."""
    st.subheader("Judge reliability")
    if not labels:
        st.info("No human labels loaded. Upload a `human_labels.jsonl` file to view kappa.")
        return

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        report = calibrate(labels)

    if report.synthetic:
        st.warning(SYNTHETIC_LABELS_WARNING)

    source_note = f"`{labels_name}`" if labels_name else "uploaded file"
    st.caption(f"Source: {source_note} ({report.n} labelled pairs)")

    c1, c2, c3 = st.columns(3)
    c1.metric("Labelled pairs", report.n)
    c2.metric("Percent agreement", f"{report.percent_agreement:.1f}%")
    c3.metric("Cohen's kappa", f"{report.cohen_kappa:.3f}")

    if report.disagreements:
        st.write(
            "Disagreements:",
            ", ".join(f"`{item_id}`" for item_id in report.disagreements),
        )
    else:
        st.success("No disagreements between human and judge labels.")

    with st.expander("Inspect labelled pairs"):
        st.dataframe(
            [
                {
                    "ID": item.id,
                    "Question": item.question,
                    "Answer A": item.answer_a,
                    "Answer B": item.answer_b,
                    "Human": item.human_label,
                    "Judge": item.judge_label,
                    "Match": item.human_label == item.judge_label,
                }
                for item in labels
            ],
            use_container_width=True,
            hide_index=True,
        )


def _render_failures_tab(scored: list[ScoredOutput], max_failures: int) -> None:
    """Render the failure gallery and full scored-output explorer."""
    st.subheader(f"Failure gallery (lowest {max_failures})")
    worst = sorted(scored, key=lambda item: item.score)[:max_failures]
    st.dataframe(
        [
            {
                "Rank": rank,
                "Sample": item.result.sample_id,
                "Model": item.result.model,
                "Prompt": item.result.prompt_name,
                "Category": item.category,
                "Token F1": round(item.score, 3),
                "Reference": item.sample.reference or "",
                "Output": item.result.output,
            }
            for rank, item in enumerate(worst, start=1)
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("All scored outputs")
    st.dataframe(
        [
            {
                "Sample": item.result.sample_id,
                "Category": item.category,
                "Question": item.sample.input,
                "Reference": item.sample.reference or "",
                "Model": item.result.model,
                "Prompt": item.result.prompt_name,
                "Output": item.result.output,
                "Token F1": round(item.score, 3),
                "Latency (ms)": item.result.latency_ms,
                "Cached": item.result.cached,
                "Error": item.result.error or "",
            }
            for item in scored
        ],
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    """Run the EvalKit Streamlit viewer."""
    st.set_page_config(
        page_title="EvalKit — Results & Report Viewer",
        page_icon="📊",
        layout="wide",
    )
    st.title("EvalKit — Results & Report Viewer")
    st.caption(
        "Read-only evaluation viewer for JSONL results, bootstrap confidence intervals, "
        "category breakdowns, judge calibration, and failure inspection (no live API calls)."
    )

    result_files = _discover_jsonl(RESULTS_DIR)
    dataset_files = _discover_jsonl(DATA_DIR)
    settings = _load_repo_settings()

    try:
        source_mode, results, samples, labels, labels_name = _select_inputs(
            result_files, dataset_files
        )
        all_scored = score_outputs(results, samples)
    except Exception as exc:  # noqa: BLE001 - show friendly error in UI
        st.error(f"Could not load evaluation data: {exc}")
        st.stop()

    if source_mode == "Built-in demo":
        st.info(
            "Showing built-in demo outputs paired with `data/sample_qa.jsonl` "
            "(no `results/*.jsonl` file found in the repository). Upload your own JSONL "
            "files from the sidebar to inspect a real run."
        )

    if not all_scored:
        st.warning("No results found in the selected file.")
        st.stop()

    st.sidebar.divider()
    st.sidebar.subheader("Analysis & filters")
    confidence = st.sidebar.slider("Confidence level", 0.80, 0.99, 0.95, 0.01)
    n_resamples = st.sidebar.select_slider(
        "Bootstrap resamples", options=[500, 1000, 2000, 5000], value=2000
    )
    max_failures = st.sidebar.slider("Failure gallery rows", 3, 25, 10, 1)

    available_models = sorted({item.result.model for item in all_scored})
    available_prompts = sorted({item.result.prompt_name for item in all_scored})
    available_categories = sorted({item.category for item in all_scored})

    selected_models = st.sidebar.multiselect(
        "Models", available_models, default=available_models
    )
    selected_prompts = st.sidebar.multiselect(
        "Prompts", available_prompts, default=available_prompts
    )
    selected_categories = st.sidebar.multiselect(
        "Categories", available_categories, default=available_categories
    )

    scored = filter_scored_outputs(
        all_scored,
        models=selected_models,
        prompts=selected_prompts,
        categories=selected_categories,
    )
    if not scored:
        st.warning("No outputs match the active filters.")
        st.stop()

    latencies = [
        float(item.result.latency_ms)
        for item in scored
        if item.result.latency_ms is not None
    ]
    mean_score = sum(item.score for item in scored) / len(scored)
    mean_latency = f"{sum(latencies) / len(latencies):.1f} ms" if latencies else "n/a"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered outputs", len(scored))
    m2.metric("Models", len({item.result.model for item in scored}))
    m3.metric("Mean token F1", f"{mean_score:.3f}")
    m4.metric("Mean latency", mean_latency)

    tab_overview, tab_breakdown, tab_calibration, tab_failures, tab_export = st.tabs(
        [
            "Overview & Charts",
            "Category, Prompt & Usage",
            "Judge Reliability",
            "Failures & Explorer",
            "Export Report",
        ]
    )

    with tab_overview:
        _render_overview_tab(
            scored, confidence=confidence, n_resamples=n_resamples
        )
    with tab_breakdown:
        _render_breakdown_tab(scored, settings)
    with tab_calibration:
        _render_calibration_tab(labels, labels_name)
    with tab_failures:
        _render_failures_tab(scored, max_failures)
    with tab_export:
        filtered_results = [item.result for item in scored]
        markdown_text = build_markdown_export(
            filtered_results,
            samples,
            labels,
            settings=settings,
            confidence=confidence,
            n_resamples=n_resamples,
            max_failures=max_failures,
        )
        st.download_button(
            "Download report.md",
            data=markdown_text,
            file_name="report.md",
            mime="text/markdown",
        )
        st.markdown(markdown_text)


if __name__ == "__main__":
    main()
