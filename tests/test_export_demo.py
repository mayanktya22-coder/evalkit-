"""Tests for export-demo, bundle metadata, and the dynamic dashboard banner."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evalkit.bundle import load_bundle_metadata
from evalkit.export import export_demo, scan_bundle
from evalkit.schemas import ExperimentConfig

ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_PATH = ROOT / "app" / "dashboard.py"


def _write_case(tmp_path: Path) -> tuple[ExperimentConfig, Path, Path, Path]:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    demo_dir = tmp_path / "demo_results"
    data_dir.mkdir()
    results_dir.mkdir()
    demo_dir.mkdir()

    qa_rows = [
        {
            "id": "qa-1",
            "question": "Capital of France?",
            "answer": "Paris",
            "aliases": [],
            "metadata": {"category": "geo", "type": "factual"},
        },
        {
            "id": "qa-2",
            "question": "Largest planet?",
            "answer": "Jupiter",
            "aliases": [],
            "metadata": {"category": "science", "type": "hard"},
        },
    ]
    (data_dir / "real_qa.jsonl").write_text(
        "\n".join(json.dumps(row) for row in qa_rows) + "\n", encoding="utf-8"
    )
    hall_rows = [
        {
            "id": "hal-1",
            "passage_id": "bridge",
            "context": "The bridge was completed in 1912.",
            "question": "When was the bridge completed?",
            "answer": "1912",
            "answerable": True,
            "expected_behavior": "answer_from_context",
            "metadata": {"category": "hall", "type": "context_qa"},
        }
    ]
    (data_dir / "real_hallucination.jsonl").write_text(
        "\n".join(json.dumps(row) for row in hall_rows) + "\n", encoding="utf-8"
    )

    accuracy_rows = [
        {
            "sample_id": "qa-1",
            "model": "model_a",
            "prompt_name": "qa_direct",
            "output": "Paris",
            "created_at": "2026-12-18T10:00:00Z",
            "metadata": {"judge_accuracy": 1.0},
        },
        {
            "sample_id": "qa-2",
            "model": "model_b",
            "prompt_name": "qa_direct",
            "output": "Jupiter",
            "created_at": "2026-12-18T10:01:00Z",
            "metadata": {"judge_accuracy": 1.0},
        },
    ]
    (results_dir / "sample_qa.jsonl").write_text(
        "\n".join(json.dumps(row) for row in accuracy_rows) + "\n",
        encoding="utf-8",
    )
    (results_dir / "hallucination.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "hal-1",
                "model": "model_a",
                "prompt_name": "qa_direct",
                "output": "1912",
                "metadata": {"answerable": True, "supported": 1},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (results_dir / "report.md").write_text(
        "# EvalKit report\n\nGenerated: 2026-12-18T10:05:00+00:00\n",
        encoding="utf-8",
    )
    charts = results_dir / "charts"
    charts.mkdir()
    (charts / "score_by_model.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    # Files that must never be copied.
    (results_dir / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (results_dir / "headers.txt").write_text("Authorization: x\n", encoding="utf-8")
    cache_dir = results_dir / "cache"
    cache_dir.mkdir()
    (cache_dir / "cached.json").write_text("{}", encoding="utf-8")

    # Old sample demo files.
    (demo_dir / "sample_qa.jsonl").write_text('{"old": true}\n', encoding="utf-8")
    (demo_dir / "old_sample.txt").write_text("old sample\n", encoding="utf-8")

    labels = tmp_path / "human_labels.jsonl"
    labels.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"l{i}",
                    "question": "q",
                    "answer_a": "a",
                    "answer_b": "b",
                    "human_label": "A",
                    "judge_label": "A",
                    "synthetic": False,
                }
            )
            for i in range(2)
        )
        + "\n",
        encoding="utf-8",
    )

    experiment = ExperimentConfig(
        name="test",
        dataset=str(data_dir / "real_qa.jsonl"),
        hallucination_dataset=str(data_dir / "real_hallucination.jsonl"),
        prompts=["prompts/qa_direct.txt"],
        models=["model_a", "model_b"],
        judge_model="judge-model",
        output=str(results_dir / "sample_qa.jsonl"),
    )
    return experiment, results_dir, demo_dir, labels


def test_export_demo_replaces_sample_bundle_and_writes_metadata(
    tmp_path: Path,
) -> None:
    experiment, results_dir, demo_dir, labels = _write_case(tmp_path)

    manifest = export_demo(
        experiment,
        results_dir=results_dir,
        demo_dir=demo_dir,
        labels_path=labels,
    )

    assert manifest["synthetic"] is False
    assert manifest["run_date"] == "2026-12-18"
    assert manifest["models"] == ["model_a", "model_b"]
    assert manifest["judge_model"] == "judge-model"
    assert manifest["dataset_size"] == 3
    assert manifest["item_types"] == {"context_qa": 1, "factual": 1, "hard": 1}
    assert manifest["labels_real"] is True
    assert manifest["label_count"] == 2
    assert manifest["items"] == 3

    assert not (demo_dir / "old_sample.txt").exists()
    assert (demo_dir / "sample_qa.jsonl").exists()
    assert (demo_dir / "hallucination.jsonl").exists()
    assert (demo_dir / "report.md").exists()
    assert (demo_dir / "charts" / "score_by_model.png").exists()
    assert (demo_dir / "human_labels.jsonl").exists()
    assert (demo_dir / "run_meta.json").exists()
    assert not (demo_dir / ".env").exists()
    assert not (demo_dir / "headers.txt").exists()
    assert not (demo_dir / "cache").exists()

    readme = (demo_dir / "README.md").read_text(encoding="utf-8")
    assert "Run date: 2026-12-18" in readme
    assert "Models: model_a, model_b" in readme
    assert "Judge model: judge-model" in readme
    assert "Dataset size: 3 items" in readme
    assert "factual: 1" in readme and "context_qa: 1" in readme
    assert "Human labels are real: yes" in readme
    assert "Synthetic: false" in readme

    metadata = load_bundle_metadata(demo_dir, is_demo=True)
    assert metadata.synthetic is False
    assert metadata.run_date == "2026-12-18"
    assert metadata.items == 3
    assert metadata.models == ["model_a", "model_b"]
    assert metadata.judge_model == "judge-model"


@pytest.mark.parametrize(
    "bad_text",
    [
        "sk-secret123456",
        "AIzaSyFakeKeyValue",
        "gsk_fakekeyvalue",
        "contact me at person@example.com",
        "saved at /Users/someone/private/file.txt",
    ],
)
def test_export_demo_refuses_sensitive_text_and_keeps_old_bundle(
    tmp_path: Path, bad_text: str
) -> None:
    experiment, results_dir, demo_dir, labels = _write_case(tmp_path)
    (results_dir / "sample_qa.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "qa-1",
                "model": "model_a",
                "prompt_name": "qa_direct",
                "output": bad_text,
                "metadata": {"judge_accuracy": 1.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Refusing to finish"):
        export_demo(
            experiment,
            results_dir=results_dir,
            demo_dir=demo_dir,
            labels_path=labels,
        )

    # Old sample bundle is unchanged and no staging folder is left behind.
    assert (demo_dir / "old_sample.txt").exists()
    assert not (demo_dir / "run_meta.json").exists()
    assert not list(tmp_path.glob(".demo_results.staging-*"))


def test_scan_bundle_reports_file_and_kind_without_value(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("email person@example.com\n", encoding="utf-8")
    hits = scan_bundle(tmp_path)
    assert hits == ["a.txt: email-like text"]
    assert "person@example.com" not in hits[0]


def test_synthetic_labels_are_not_copied(tmp_path: Path) -> None:
    experiment, results_dir, demo_dir, labels = _write_case(tmp_path)
    labels.write_text(
        json.dumps(
            {
                "id": "l1",
                "question": "q",
                "answer_a": "a",
                "answer_b": "b",
                "human_label": "A",
                "judge_label": "A",
                "synthetic": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = export_demo(
        experiment,
        results_dir=results_dir,
        demo_dir=demo_dir,
        labels_path=labels,
    )

    assert manifest["labels_real"] is False
    assert not (demo_dir / "human_labels.jsonl").exists()
    assert "Human labels are real: no" in (demo_dir / "README.md").read_text(
        encoding="utf-8"
    )


def _load_dashboard_module():
    spec = importlib.util.spec_from_file_location("evalkit_dashboard_r5", DASHBOARD_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_banner_shows_sample_only_for_synthetic_bundle(tmp_path: Path) -> None:
    dashboard = _load_dashboard_module()
    calls: list[tuple[str, str]] = []
    fake_st = SimpleNamespace(
        warning=lambda text: calls.append(("warning", text)),
        info=lambda text: calls.append(("info", text)),
    )
    dashboard.st = fake_st

    sample_dir = tmp_path / "sample"
    sample_dir.mkdir()
    (sample_dir / "sample_qa.jsonl").write_text(
        json.dumps({"model": "m1", "output": "x"}) + "\n", encoding="utf-8"
    )
    (sample_dir / "run_meta.json").write_text(
        json.dumps({"synthetic": True, "run_date": "2026-01-01", "items": 1}),
        encoding="utf-8",
    )
    dashboard._render_banner(sample_dir, is_demo=True)
    assert calls[-1][0] == "warning"
    assert "SAMPLE DATA" in calls[-1][1]
    assert "Results from a run" not in calls[-1][1]

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "sample_qa.jsonl").write_text(
        json.dumps({"model": "m1", "output": "x"}) + "\n", encoding="utf-8"
    )
    (real_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "synthetic": False,
                "run_date": "2026-12-18",
                "items": 7,
                "models": ["model_a", "model_b"],
                "judge_model": "judge-model",
            }
        ),
        encoding="utf-8",
    )
    calls.clear()
    dashboard._render_banner(real_dir, is_demo=True)
    assert calls[-1][0] == "info"
    assert (
        "Results from a run on 2026-12-18: 7 items, "
        "models model_a and model_b, judge judge-model."
    ) in calls[-1][1]
    assert "SAMPLE DATA" not in calls[-1][1]


def test_dashboard_app_runs_on_mock_real_bundle(tmp_path: Path) -> None:
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "sample_qa.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "qa-001",
                "model": "model_a",
                "prompt_name": "qa_direct",
                "output": "mitochondria",
                "metadata": {"judge_accuracy": 1.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (results_dir / "run_meta.json").write_text(
        json.dumps(
            {
                "synthetic": False,
                "run_date": "2026-12-18",
                "items": 1,
                "models": ["model_a", "model_b"],
                "judge_model": "judge-model",
            }
        ),
        encoding="utf-8",
    )
    script = tmp_path / "run_dashboard.py"
    script.write_text(
        "import importlib.util\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('dash_r5', {str(DASHBOARD_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"mod.resolve_results_dir = lambda: (Path({str(results_dir)!r}), False)\n"
        "mod.main()\n",
        encoding="utf-8",
    )

    app = streamlit_testing.AppTest.from_file(str(script), default_timeout=20)
    app.run()

    assert not app.exception
    assert not app.warning
    assert any(
        "Results from a run on 2026-12-18: 1 items, "
        "models model_a and model_b, judge judge-model." in item.value
        for item in app.info
    )
