"""Tests for the lightweight Streamlit results & report viewer."""

from pathlib import Path

import pytest

from evalkit.datasets import load_samples
from evalkit.report import score_outputs
from evalkit.viewer import (
    build_markdown_export,
    demo_results,
    filter_scored_outputs,
    parse_labels_text,
    parse_results_text,
    parse_samples_text,
    summarize_prompts,
)


def test_parse_jsonl_helpers_validate_and_report_line_numbers() -> None:
    results = parse_results_text(
        '{"sample_id":"q1","model":"m1","prompt_name":"p1","output":"Paris"}\n'
    )
    assert len(results) == 1
    assert results[0].sample_id == "q1"

    samples = parse_samples_text(
        '{"id":"q1","input":"Capital?","reference":"Paris"}\n'
    )
    assert len(samples) == 1

    with pytest.raises(ValueError, match="duplicate sample id"):
        parse_samples_text(
            '{"id":"q1","input":"A"}\n{"id":"q1","input":"B"}\n'
        )

    with pytest.raises(ValueError, match="results.jsonl:2"):
        parse_results_text(
            '{"sample_id":"q1","model":"m1","prompt_name":"p1","output":"ok"}\nnot-json\n'
        )

    labels = parse_labels_text(
        '{"id":"c1","question":"Q","answer_a":"A","answer_b":"B",'
        '"human_label":"A","judge_label":"A","synthetic":true}\n'
    )
    assert len(labels) == 1
    assert labels[0].synthetic is True


def test_demo_results_score_filter_and_markdown_export() -> None:
    samples = load_samples("data/sample_qa.jsonl")
    results = demo_results()
    scored = score_outputs(results, samples)
    assert len(scored) == 20

    filtered = filter_scored_outputs(
        scored, models=["gemini-flash"], prompts=["qa_direct"], categories=["geography"]
    )
    assert len(filtered) == 2
    assert all(item.result.model == "gemini-flash" for item in filtered)

    prompt_stats = summarize_prompts(scored)
    assert {(stat.prompt_name, stat.model) for stat in prompt_stats} == {
        ("qa_direct", "gemini-flash"),
        ("qa_direct", "groq-llama"),
        ("qa_step_by_step", "gemini-flash"),
        ("qa_step_by_step", "groq-llama"),
    }

    markdown = build_markdown_export(results, samples, n_resamples=100)
    assert "# EvalKit report" in markdown
    assert "gemini-flash" in markdown
    assert "groq-llama" in markdown


def test_streamlit_app_renders_demo_without_errors() -> None:
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app = streamlit_testing.AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=15,
    )
    app.run()
    assert not app.exception
    assert any("EvalKit" in title.value for title in app.title)
    assert len(app.metric) >= 4
