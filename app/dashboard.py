"""Read-only Streamlit dashboard for EvalKit evaluation results.

Reads from ``results/`` when populated and falls back to ``demo_results/``.
Makes no model calls, requires no API keys, and never accesses ``.env``.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evalkit.bundle import load_bundle_metadata  # noqa: E402
from evalkit.calibration import (  # noqa: E402
    SYNTHETIC_LABELS_WARNING,
    PositionBiasResult,
    VerbosityBiasResult,
    calibrate,
    load_human_labels,
)
from evalkit.config import Settings, parse_yaml  # noqa: E402
from evalkit.datasets import load_samples  # noqa: E402
from evalkit.report import (  # noqa: E402
    ScoredOutput,
    load_results,
    make_charts,
    pairwise_tests,
    score_outputs,
    summarize_categories,
    summarize_models,
    summarize_usage,
)
from evalkit.schemas import ModelConfig, Result, Sample  # noqa: E402
from evalkit.scorers.accuracy import normalized_exact_match  # noqa: E402
from evalkit.scorers.base import Score  # noqa: E402
from evalkit.scorers.hallucination import summarize_hallucination  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
DEMO_RESULTS_DIR = REPO_ROOT / "demo_results"
DATA_DIR = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "evalkit.yaml"

PAGES = (
    "Summary & Confidence Intervals",
    "Accuracy",
    "Hallucination & Abstention",
    "Consistency",
    "Judge Reliability",
    "Cost & Latency",
    "Failure Gallery",
)


def resolve_results_dir(
    results_dir: Path = RESULTS_DIR,
    demo_dir: Path = DEMO_RESULTS_DIR,
) -> tuple[Path | None, bool]:
    """Return ``(active_dir, is_demo)`` preferring ``results/`` over ``demo_results/``."""
    for directory, is_demo in ((results_dir, False), (demo_dir, True)):
        if directory.exists() and any(
            path.is_file() and path.suffix in {".jsonl", ".json"}
            for path in directory.iterdir()
        ):
            return directory, is_demo
    return None, True


def load_pricing_settings(config_path: Path = CONFIG_PATH) -> Settings:
    """Read only model cost rates from evalkit.yaml (never touches .env or keys)."""
    if not config_path.exists():
        return Settings()
    try:
        raw = parse_yaml(config_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - fall back to zero rates on malformed YAML
        return Settings()

    models: dict[str, ModelConfig] = {}
    for name, entry in (raw.get("models") or {}).items():
        data = dict(entry or {})
        models[str(name)] = ModelConfig(
            model=str(data.get("model", name)),
            base_url="https://example.invalid",
            input_cost_per_1m=float(data.get("input_cost_per_1m", 0.0) or 0.0),
            output_cost_per_1m=float(data.get("output_cost_per_1m", 0.0) or 0.0),
        )
    return Settings(models=models)


def _display_path(path: Path) -> str:
    """Return a repo-relative path string when possible."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _safe_load_qa(
    active_dir: Path, data_dir: Path = DATA_DIR
) -> tuple[list[ScoredOutput], list[Result], list[Sample], str | None]:
    """Load sample QA results and dataset, returning an error string if unavailable."""
    results_path = active_dir / "sample_qa.jsonl"
    dataset_path = data_dir / "sample_qa.jsonl"
    if not results_path.exists():
        return [], [], [], f"Missing results file: `{_display_path(results_path)}`."
    if not dataset_path.exists():
        return [], [], [], f"Missing dataset file: `{_display_path(dataset_path)}`."
    try:
        results = load_results(results_path)
        samples = load_samples(dataset_path)
        if not results:
            return [], [], samples, f"No records found in `{_display_path(results_path)}`."
        scored = score_outputs(results, samples)
        return scored, results, samples, None
    except Exception as exc:  # noqa: BLE001 - show friendly message, never crash
        return [], [], [], f"Could not load QA results: {exc}"


def _safe_load_jsonl_dicts(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """Read a JSONL file into dicts, returning a friendly message when missing/invalid."""
    if not path.exists():
        return [], f"File not found: `{_display_path(path)}`."
    rows: list[dict[str, Any]] = []
    try:
        for line_number, raw_line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"expected JSON object on line {line_number}")
            rows.append(parsed)
    except Exception as exc:  # noqa: BLE001 - friendly message
        return [], f"Could not parse `{path.name}`: {exc}"
    if not rows:
        return [], f"No entries found in `{path.name}`."
    return rows, None


def _fallback_judge_model() -> str | None:
    """Read the judge model name from evalkit.yaml without touching .env."""
    if not CONFIG_PATH.exists():
        return None
    try:
        raw = parse_yaml(CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - fall back to unknown
        return None
    judge = raw.get("judge_model")
    return judge if isinstance(judge, str) and judge else None


def _format_models(models: list[str]) -> str:
    if not models:
        return "unknown"
    if len(models) == 1:
        return models[0]
    if len(models) == 2:
        return f"{models[0]} and {models[1]}"
    return ", ".join(models[:-1]) + f", and {models[-1]}"


def _render_banner(active_dir: Path | None, is_demo: bool) -> None:
    """Show SAMPLE DATA only for synthetic data; otherwise show run details."""
    if active_dir is None:
        st.warning(
            "No evaluation files found in `results/` or `demo_results/`. "
            "Run an evaluation or restore `demo_results/` to inspect outputs."
        )
        return
    metadata = load_bundle_metadata(
        active_dir,
        is_demo=is_demo,
        fallback_judge_model=_fallback_judge_model(),
    )
    if metadata.synthetic:
        st.warning(
            "**SAMPLE DATA** — Showing synthetic placeholder outputs "
            "(no live model evaluations have been run yet). "
            "No API keys or `.env` files are used."
        )
        return
    date = metadata.run_date or "unknown date"
    items = metadata.items if metadata.items is not None else "unknown"
    models = _format_models(metadata.models)
    judge = metadata.judge_model or "unknown"
    st.info(
        f"Results from a run on {date}: {items} items, "
        f"models {models}, judge {judge}."
    )


def _page_summary(
    scored: list[ScoredOutput],
    error: str | None,
    confidence: float,
    n_resamples: int,
) -> None:
    """Summary table with bootstrap confidence intervals and significance tests."""
    st.header("Summary & Confidence Intervals")
    if error:
        st.info(error)
        return

    model_stats = summarize_models(
        scored, confidence=confidence, n_resamples=n_resamples, seed=0
    )
    latencies = [
        float(item.result.latency_ms)
        for item in scored
        if item.result.latency_ms is not None
    ]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Outputs", len(scored))
    c2.metric("Models", len(model_stats))
    c3.metric("Mean token F1", f"{np.mean([item.score for item in scored]):.3f}")
    c4.metric("Mean latency", f"{np.mean(latencies):.1f} ms" if latencies else "n/a")

    ci_pct = int(round(confidence * 100))
    summary_df = pd.DataFrame(
        [
            {
                "Model": stat.model,
                "Outputs": stat.n,
                "Mean score": round(stat.mean, 3),
                f"{ci_pct}% CI low": round(stat.ci_low, 3),
                f"{ci_pct}% CI high": round(stat.ci_high, 3),
                f"{ci_pct}% CI": f"[{stat.ci_low:.3f}, {stat.ci_high:.3f}]",
            }
            for stat in model_stats
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    tests = pairwise_tests(
        scored, confidence=confidence, n_resamples=n_resamples, seed=0
    )
    if tests:
        st.subheader("Paired bootstrap significance")
        st.caption("Positive mean difference means Model A scored higher than Model B.")
        tests_df = pd.DataFrame(
            [
                {
                    "Model A": model_a,
                    "Model B": model_b,
                    "Pairs": res.n_pairs,
                    "Mean diff": f"{res.mean_difference:+.3f}",
                    f"{ci_pct}% CI": f"[{res.ci_low:+.3f}, {res.ci_high:+.3f}]",
                    "p-value": round(res.p_value, 4),
                    "Significant": "yes" if res.significant else "no",
                }
                for model_a, model_b, res in tests
            ]
        )
        st.dataframe(tests_df, use_container_width=True, hide_index=True)

    with TemporaryDirectory() as tmp_dir:
        chart_paths = make_charts(scored, model_stats, tmp_dir)
        if chart_paths:
            st.subheader("Score charts")
            cols = st.columns(len(chart_paths))
            for col, chart_path in zip(cols, chart_paths, strict=True):
                with col:
                    st.image(
                        chart_path.read_bytes(),
                        caption=chart_path.stem.replace("_", " ").title(),
                        use_container_width=True,
                    )


def _page_accuracy(scored: list[ScoredOutput], error: str | None) -> None:
    """Accuracy page: exact match, token F1, pre-recorded judge accuracy, and categories."""
    st.header("Accuracy")
    if error:
        st.info(error)
        return

    rows = []
    for item in scored:
        reference = item.sample.reference or ""
        judge_val = item.result.metadata.get("judge_accuracy")
        rows.append(
            {
                "Sample": item.result.sample_id,
                "Category": item.category,
                "Model": item.result.model,
                "Prompt": item.result.prompt_name,
                "Exact match": normalized_exact_match(item.result.output, reference),
                "Token F1": round(item.score, 3),
                "Judge accuracy": float(judge_val) if judge_val is not None else np.nan,
                "Question": item.sample.input,
                "Reference": reference,
                "Output": item.result.output,
            }
        )
    df = pd.DataFrame(rows)

    agg_spec: dict[str, tuple[str, str]] = {
        "Outputs": ("Sample", "count"),
        "Exact match": ("Exact match", "mean"),
        "Token F1": ("Token F1", "mean"),
    }
    if df["Judge accuracy"].notna().any():
        agg_spec["Judge accuracy"] = ("Judge accuracy", "mean")

    by_model = df.groupby("Model", sort=False).agg(**agg_spec).reset_index()
    for metric_col in ("Exact match", "Token F1", "Judge accuracy"):
        if metric_col in by_model.columns:
            by_model[metric_col] = by_model[metric_col].round(3)

    st.subheader("Accuracy by model")
    st.dataframe(by_model, use_container_width=True, hide_index=True)

    col_prompt, col_cat = st.columns(2)
    with col_prompt:
        st.subheader("By model & prompt")
        by_prompt = (
            df.groupby(["Prompt", "Model"], sort=True)
            .agg(
                Outputs=("Sample", "count"),
                **{
                    "Exact match": ("Exact match", "mean"),
                    "Token F1": ("Token F1", "mean"),
                },
            )
            .reset_index()
        )
        by_prompt["Exact match"] = by_prompt["Exact match"].round(3)
        by_prompt["Token F1"] = by_prompt["Token F1"].round(3)
        st.dataframe(by_prompt, use_container_width=True, hide_index=True)

    with col_cat:
        st.subheader("By category (token F1)")
        cat_stats = summarize_categories(scored)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Category": stat.category,
                        "Model": stat.model,
                        "Outputs": stat.n,
                        "Mean token F1": round(stat.mean, 3),
                    }
                    for stat in cat_stats
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("All sample accuracy scores"):
        st.dataframe(df, use_container_width=True, hide_index=True)


def _page_hallucination(active_dir: Path) -> None:
    """Hallucination & abstention page using summarize_hallucination."""
    st.header("Hallucination & Abstention")
    hall_path = active_dir / "hallucination.jsonl"
    dataset_path = DATA_DIR / "hallucination.jsonl"
    if not hall_path.exists():
        st.info(
            f"No hallucination results file found at `{_display_path(hall_path)}`."
        )
        return

    try:
        results = load_results(hall_path)
    except Exception as exc:  # noqa: BLE001 - friendly message
        st.info(f"Could not load hallucination results: {exc}")
        return

    if not results:
        st.info(f"No records found in `{_display_path(hall_path)}`.")
        return

    samples_by_id: dict[str, Sample] = {}
    if dataset_path.exists():
        try:
            samples_by_id = {s.id: s for s in load_samples(dataset_path)}
        except Exception:  # noqa: BLE001 - continue with metadata only
            samples_by_id = {}

    grouped: dict[str, list[tuple[Score, bool, Result]]] = defaultdict(list)
    detail_rows: list[dict[str, Any]] = []
    for result in results:
        meta = result.metadata
        sample = samples_by_id.get(result.sample_id)
        answerable = bool(
            meta.get(
                "answerable",
                sample.metadata.get("answerable", True) if sample else True,
            )
        )
        supported = int(meta.get("supported", 0))
        contradicted = int(meta.get("contradicted", 0))
        not_mentioned = int(meta.get("not_mentioned", 0))
        abstention = bool(meta.get("abstention", False))
        total = supported + contradicted + not_mentioned
        score_val = 1.0 if (not answerable and abstention) else (
            supported / total if total else 0.0
        )
        score_obj = Score(
            scorer="hallucination",
            score=score_val,
            details={
                "supported": supported,
                "contradicted": contradicted,
                "not_mentioned": not_mentioned,
                "abstention": abstention,
            },
        )
        grouped[result.model].append((score_obj, not answerable, result))
        detail_rows.append(
            {
                "Sample": result.sample_id,
                "Model": result.model,
                "Answerable": answerable,
                "Supported": supported,
                "Contradicted": contradicted,
                "Not mentioned": not_mentioned,
                "Abstained": abstention,
                "Question": sample.input if sample else "",
                "Output": result.output,
            }
        )

    summary_rows = []
    for model, entries in grouped.items():
        summary = summarize_hallucination(
            [e[0] for e in entries],
            [e[1] for e in entries],
        )
        summary_rows.append(
            {
                "Model": model,
                "Supported claims (%)": round(summary.supported_fraction * 100, 1),
                "Unanswerable abstention (%)": round(summary.abstention_rate * 100, 1),
                "Total claims": summary.total_claims,
                "Unanswerable items": summary.unanswerable_count,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(summary_df))
    width = 0.35
    ax.bar(
        x - width / 2,
        summary_df["Supported claims (%)"],
        width=width,
        label="Supported claims (%)",
        color="#4C78A8",
    )
    ax.bar(
        x + width / 2,
        summary_df["Unanswerable abstention (%)"],
        width=width,
        label="Abstention on unanswerable (%)",
        color="#54A24B",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Model"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Hallucination & abstention rates by model")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.subheader("Per-sample claim verification")
    st.dataframe(pd.DataFrame(detail_rows), use_container_width=True, hide_index=True)


def _page_consistency(active_dir: Path) -> None:
    """Consistency page: repeated-sampling agreement and paraphrase robustness."""
    st.header("Consistency")
    rows, error = _safe_load_jsonl_dicts(active_dir / "consistency.jsonl")
    if error:
        st.info(error)
        return

    df = pd.DataFrame(rows)
    required_cols = {
        "model",
        "self_agreement",
        "paraphrase_cosine_mean",
        "paraphrase_judge_same_rate",
    }
    if not required_cols.issubset(df.columns):
        st.info("`consistency.jsonl` is missing expected consistency fields.")
        return

    agg_cols: dict[str, tuple[str, str]] = {
        "Samples": ("sample_id", "count") if "sample_id" in df.columns else ("model", "count"),
        "Self-agreement": ("self_agreement", "mean"),
        "Paraphrase cosine": ("paraphrase_cosine_mean", "mean"),
        "Paraphrase judge same": ("paraphrase_judge_same_rate", "mean"),
    }
    if "consistency_score" in df.columns:
        agg_cols["Overall consistency"] = ("consistency_score", "mean")

    summary_df = df.groupby("model", sort=False).agg(**agg_cols).reset_index()
    summary_df = summary_df.rename(columns={"model": "Model"})
    for col in summary_df.columns:
        if col not in {"Model", "Samples"}:
            summary_df[col] = summary_df[col].round(3)

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = np.arange(len(summary_df))
    width = 0.25
    ax.bar(x - width, summary_df["Self-agreement"], width, label="Self-agreement", color="#4C78A8")
    ax.bar(x, summary_df["Paraphrase cosine"], width, label="Paraphrase cosine", color="#F58518")
    ax.bar(
        x + width,
        summary_df["Paraphrase judge same"],
        width,
        label="Judge same rate",
        color="#54A24B",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0-1)")
    ax.set_title("Consistency breakdown by model")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.subheader("Per-question consistency")
    display_cols = [
        col
        for col in (
            "sample_id",
            "model",
            "question",
            "baseline_output",
            "repeated_answers",
            "self_agreement",
            "paraphrase_cosine_mean",
            "paraphrase_judge_same_rate",
            "consistency_score",
        )
        if col in df.columns
    ]
    st.dataframe(df[display_cols], use_container_width=True, hide_index=True)


def _page_judge_reliability(active_dir: Path) -> None:
    """Judge reliability page: human agreement, Cohen's kappa, and bias checks."""
    st.header("Judge Reliability")
    labels_path = active_dir / "human_labels.jsonl"
    if not labels_path.exists():
        st.info(
            f"No human labels file found at `{_display_path(labels_path)}`."
        )
    else:
        try:
            items = load_human_labels(labels_path)
            if not items:
                st.info(f"No labelled pairs found in `{_display_path(labels_path)}`.")
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    report = calibrate(items)

                if report.synthetic:
                    st.warning(SYNTHETIC_LABELS_WARNING)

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
                    st.success("No disagreements.")

                with st.expander("Labelled pairs"):
                    st.dataframe(
                        pd.DataFrame(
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
                                for item in items
                            ]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
        except Exception as exc:  # noqa: BLE001 - friendly message
            st.info(f"Could not load human labels: {exc}")

    bias_path = active_dir / "judge_bias.json"
    if bias_path.exists():
        st.subheader("Judge bias checks")
        try:
            payload = json.loads(bias_path.read_text(encoding="utf-8"))
            if payload.get("synthetic"):
                st.caption("Bias check figures below are synthetic sample values.")
            col_pos, col_verb = st.columns(2)
            if "position_bias" in payload:
                pos = PositionBiasResult.model_validate(payload["position_bias"])
                with col_pos:
                    st.markdown("**Position bias**")
                    st.metric("Order-consistent rate", f"{pos.order_consistent_rate * 100:.1f}%")
                    st.metric("Position bias rate", f"{pos.position_bias_rate * 100:.1f}%")
                    st.metric(
                        "First-position win rate",
                        f"{pos.first_position_win_rate * 100:.1f}%",
                    )
            if "verbosity_bias" in payload:
                verb = VerbosityBiasResult.model_validate(payload["verbosity_bias"])
                with col_verb:
                    st.markdown("**Verbosity bias**")
                    st.metric("Comparable pairs", f"{verb.n_comparable} / {verb.n}")
                    st.metric("Longer-answer win rate", f"{verb.longer_win_rate * 100:.1f}%")
        except Exception as exc:  # noqa: BLE001 - friendly message
            st.info(f"Could not read `judge_bias.json`: {exc}")


def _page_cost_latency(
    scored: list[ScoredOutput], error: str | None, pricing: Settings
) -> None:
    """Cost and latency page using summarize_usage."""
    st.header("Cost & Latency")
    if error:
        st.info(error)
        return

    usage_stats = summarize_usage(scored, pricing)
    usage_df = pd.DataFrame(
        [
            {
                "Model": stat.model,
                "Calls": stat.calls,
                "Prompt tokens": stat.prompt_tokens,
                "Completion tokens": stat.completion_tokens,
                "Total tokens": stat.prompt_tokens + stat.completion_tokens,
                "Estimated cost (USD)": round(stat.cost_usd, 6),
                "Mean latency (ms)": (
                    round(stat.mean_latency_ms, 1)
                    if stat.mean_latency_ms is not None
                    else np.nan
                ),
            }
            for stat in usage_stats
        ]
    )
    st.dataframe(usage_df, use_container_width=True, hide_index=True)
    st.caption(
        "Cost uses `input_cost_per_1m` and `output_cost_per_1m` from `evalkit.yaml` "
        "(defaults to `0.0` when not configured)."
    )

    latencies_valid = usage_df["Mean latency (ms)"].notna().any()
    if latencies_valid:
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        ax.bar(
            usage_df["Model"],
            usage_df["Mean latency (ms)"].fillna(0.0),
            color="#4C78A8",
        )
        ax.set_ylabel("Mean latency (ms)")
        ax.set_title("Mean latency by model")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)


def _page_failure_gallery(
    active_dir: Path,
    scored: list[ScoredOutput],
    qa_error: str | None,
    max_failures: int,
) -> None:
    """Failure gallery across QA accuracy, hallucination, and consistency."""
    st.header("Failure Gallery")
    if qa_error:
        st.info(qa_error)
    elif scored:
        st.subheader(f"Lowest-scoring QA outputs (top {max_failures})")
        worst = sorted(scored, key=lambda item: item.score)[:max_failures]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Rank": rank,
                        "Sample": item.result.sample_id,
                        "Model": item.result.model,
                        "Prompt": item.result.prompt_name,
                        "Category": item.category,
                        "Token F1": round(item.score, 3),
                        "Question": item.sample.input,
                        "Reference": item.sample.reference or "",
                        "Output": item.result.output,
                    }
                    for rank, item in enumerate(worst, start=1)
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    hall_path = active_dir / "hallucination.jsonl"
    if hall_path.exists():
        try:
            hall_results = load_results(hall_path)
            hall_failures = [
                r
                for r in hall_results
                if int(r.metadata.get("contradicted", 0)) > 0
                or int(r.metadata.get("not_mentioned", 0)) > 0
                or (
                    not bool(r.metadata.get("answerable", True))
                    and not bool(r.metadata.get("abstention", False))
                )
            ]
            st.subheader("Hallucination & missed-abstention failures")
            if hall_failures:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Sample": r.sample_id,
                                "Model": r.model,
                                "Answerable": r.metadata.get("answerable", True),
                                "Contradicted": r.metadata.get("contradicted", 0),
                                "Not mentioned": r.metadata.get("not_mentioned", 0),
                                "Abstained": r.metadata.get("abstention", False),
                                "Output": r.output,
                            }
                            for r in hall_failures
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("No hallucination or abstention failures found.")
        except Exception as exc:  # noqa: BLE001 - friendly message
            st.info(f"Could not inspect hallucination failures: {exc}")

    cons_rows, _ = _safe_load_jsonl_dicts(active_dir / "consistency.jsonl")
    if cons_rows:
        cons_df = pd.DataFrame(cons_rows)
        if "consistency_score" in cons_df.columns:
            st.subheader("Lowest-consistency outputs")
            low_cons = cons_df.sort_values("consistency_score").head(max_failures)
            cols = [
                c
                for c in (
                    "sample_id",
                    "model",
                    "question",
                    "baseline_output",
                    "repeated_answers",
                    "self_agreement",
                    "consistency_score",
                )
                if c in low_cons.columns
            ]
            st.dataframe(low_cons[cols], use_container_width=True, hide_index=True)


def main() -> None:
    """Entrypoint for the read-only EvalKit Streamlit dashboard."""
    st.set_page_config(
        page_title="EvalKit — Results Viewer",
        page_icon="📊",
        layout="wide",
    )
    st.title("EvalKit — Evaluation Results Dashboard")

    active_dir, is_demo = resolve_results_dir()
    _render_banner(active_dir, is_demo)
    if active_dir is None:
        return

    page = st.sidebar.radio("Page", PAGES)
    st.sidebar.divider()
    confidence = st.sidebar.slider("Confidence level", 0.80, 0.99, 0.95, 0.01)
    n_resamples = st.sidebar.select_slider(
        "Bootstrap resamples", options=[500, 1000, 2000, 5000], value=2000
    )
    max_failures = st.sidebar.slider("Failure gallery limit", 3, 25, 10, 1)

    scored, _results, _samples, qa_error = _safe_load_qa(active_dir)
    pricing = load_pricing_settings()

    if page == "Summary & Confidence Intervals":
        _page_summary(scored, qa_error, confidence, n_resamples)
    elif page == "Accuracy":
        _page_accuracy(scored, qa_error)
    elif page == "Hallucination & Abstention":
        _page_hallucination(active_dir)
    elif page == "Consistency":
        _page_consistency(active_dir)
    elif page == "Judge Reliability":
        _page_judge_reliability(active_dir)
    elif page == "Cost & Latency":
        _page_cost_latency(scored, qa_error, pricing)
    elif page == "Failure Gallery":
        _page_failure_gallery(active_dir, scored, qa_error, max_failures)


if __name__ == "__main__":
    main()
