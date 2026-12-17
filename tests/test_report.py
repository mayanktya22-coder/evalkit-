"""Tests for the markdown report builder."""

import json
from pathlib import Path

import pytest

from evalkit.config import Settings
from evalkit.report import build_report, load_results
from evalkit.schemas import ModelConfig, Result


def _write_inputs(tmp_path: Path, n_samples: int = 3) -> tuple[Path, Path, Path]:
    categories = ["geography", "science", "literature"]
    sample_lines = []
    for index in range(n_samples):
        sample_lines.append(
            json.dumps(
                {
                    "id": f"q{index}",
                    "input": f"question {index}",
                    "reference": "Paris",
                    "metadata": {"category": categories[index % len(categories)]},
                }
            )
        )
    dataset = tmp_path / "data.jsonl"
    dataset.write_text("\n".join(sample_lines) + "\n", encoding="utf-8")

    result_lines = []
    for index in range(n_samples):
        result_lines.append(
            json.dumps(
                {
                    "sample_id": f"q{index}",
                    "model": "m1",
                    "prompt_name": "direct",
                    "output": "Paris" if index % 2 == 0 else "Lyon",
                    "usage": {"prompt_tokens": 500_000, "completion_tokens": 250_000},
                    "latency_ms": 10.0 if index % 2 == 0 else 20.0,
                }
            )
        )
        result_lines.append(
            json.dumps(
                {
                    "sample_id": f"q{index}",
                    "model": "m2",
                    "prompt_name": "direct",
                    "output": "Paris" if index == 0 else "Lyon",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                    "latency_ms": 5.0,
                }
            )
        )
    results = tmp_path / "results.jsonl"
    results.write_text("\n".join(result_lines) + "\n", encoding="utf-8")

    labels = tmp_path / "labels.jsonl"
    labels.write_text(
        json.dumps(
            {
                "id": "c1",
                "question": "q",
                "answer_a": "a",
                "answer_b": "b",
                "human_label": "A",
                "judge_label": "B",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return results, dataset, labels


def _settings() -> Settings:
    model = ModelConfig(
        model="fake-model",
        base_url="https://example.test/v1",
        input_cost_per_1m=1.0,
        output_cost_per_1m=2.0,
    )
    return Settings(models={"m1": model, "m2": model})


def test_build_report_has_all_sections_and_charts(tmp_path: Path) -> None:
    results, dataset, labels = _write_inputs(tmp_path, n_samples=3)
    output = tmp_path / "report.md"
    charts = tmp_path / "charts"

    path = build_report(
        results,
        dataset,
        labels,
        output,
        charts,
        settings=_settings(),
        n_resamples=100,
    )

    text = path.read_text(encoding="utf-8")
    assert path == output
    assert "# EvalKit report" in text
    assert "## Summary" in text
    assert "## Charts" in text
    assert "## Per-category breakdown" in text
    assert "## Cost and latency" in text
    assert "## Judge reliability" in text
    assert "## Failure gallery" in text

    # Summary rows with a confidence interval for both models.
    assert "| m1 | 3 |" in text
    assert "| m2 | 3 |" in text
    assert "[" in text and "]" in text
    assert "Paired bootstrap significance" in text
    assert "| m1 | m2 | 3 |" in text

    # Category breakdown lists every category.
    for category in ("geography", "science", "literature"):
        assert f"| {category} |" in text

    # Cost: m1 has 1.5M prompt tokens * $1 + 0.75M completion tokens * $2 = $3.
    assert "| m1 | 3 | 1500000 | 750000 | 3.0000 | 13.3 |" in text
    assert "| m2 | 3 | 300 | 150 | 0.0006 | 5.0 |" in text

    # Judge reliability: one item, 0% agreement, kappa 0.
    assert "Percent agreement | 0.0%" in text
    assert "Cohen's kappa | 0.000" in text
    assert "Disagreements: `c1`" in text

    # Charts are written and linked from the report.
    score_chart = charts / "score_by_model.png"
    category_chart = charts / "category_scores.png"
    assert score_chart.exists() and score_chart.stat().st_size > 0
    assert category_chart.exists() and category_chart.stat().st_size > 0
    assert "charts/score_by_model.png" in text
    assert "charts/category_scores.png" in text


def test_failure_gallery_is_capped_at_ten(tmp_path: Path) -> None:
    results, dataset, labels = _write_inputs(tmp_path, n_samples=6)
    output = tmp_path / "report.md"

    build_report(
        results,
        dataset,
        labels,
        output,
        tmp_path / "charts",
        n_resamples=50,
    )

    text = output.read_text(encoding="utf-8")
    assert "| 10 |" in text
    assert "| 11 |" not in text
    # 6 samples x 2 models = 12 outputs, so 2 are left out.
    gallery = text.split("## Failure gallery", 1)[1]
    data_rows = [
        line for line in gallery.splitlines() if line.startswith("| ") and "Rank" not in line
    ]
    assert len(data_rows) == 10
    # Worst output (0.0) comes before better outputs (1.0).
    assert "Lyon" in data_rows[0]


def test_synthetic_labels_warning_in_report(tmp_path: Path) -> None:
    results, dataset, labels = _write_inputs(tmp_path, n_samples=2)
    rows = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["synthetic"] = True
    labels.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    output = tmp_path / "report.md"

    with pytest.warns(UserWarning, match="SYNTHETIC PLACEHOLDERS"):
        build_report(
            results,
            dataset,
            labels,
            output,
            tmp_path / "charts",
            n_resamples=50,
        )

    text = output.read_text(encoding="utf-8")
    reliability = text.split("## Judge reliability", 1)[1].split("## Failure gallery", 1)[0]
    assert "SYNTHETIC PLACEHOLDERS" in reliability


def test_missing_labels_file_still_builds_report(tmp_path: Path) -> None:
    results, dataset, _ = _write_inputs(tmp_path, n_samples=2)
    output = tmp_path / "report.md"
    build_report(
        results,
        dataset,
        tmp_path / "no_labels.jsonl",
        output,
        tmp_path / "charts",
        n_resamples=50,
    )
    text = output.read_text(encoding="utf-8")
    assert "Human label file not found" in text


def test_load_results_rejects_bad_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="1"):
        load_results(path)
    with pytest.raises(FileNotFoundError):
        load_results(tmp_path / "missing.jsonl")


def test_result_schema_accepts_old_and_new_fields() -> None:
    old = Result(
        sample_id="s1",
        model="m1",
        prompt_name="p",
        output="x",
        usage={"total_tokens": 3},
    )
    assert old.latency_ms is None
    new = old.model_copy(update={"latency_ms": 12.5})
    assert new.latency_ms == 12.5
