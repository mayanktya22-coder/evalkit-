"""Tests for the read-only EvalKit Streamlit dashboard (app/dashboard.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_PATH = REPO_ROOT / "app" / "dashboard.py"


def _load_dashboard_module():
    spec = importlib.util.spec_from_file_location("evalkit_dashboard", DASHBOARD_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_results_dir_prefers_results_and_falls_back_to_demo(
    tmp_path: Path,
) -> None:
    dashboard = _load_dashboard_module()
    results_dir = tmp_path / "results"
    demo_dir = tmp_path / "demo_results"
    results_dir.mkdir()
    demo_dir.mkdir()
    (results_dir / ".gitkeep").write_text("", encoding="utf-8")

    # Neither has evaluation files yet.
    active, is_demo = dashboard.resolve_results_dir(results_dir, demo_dir)
    assert active is None
    assert is_demo is True

    # Populating demo_results triggers fallback to demo_results.
    (demo_dir / "sample_qa.jsonl").write_text("{}\n", encoding="utf-8")
    active, is_demo = dashboard.resolve_results_dir(results_dir, demo_dir)
    assert active == demo_dir
    assert is_demo is True

    # Populating results takes priority over demo_results.
    (results_dir / "sample_qa.jsonl").write_text("{}\n", encoding="utf-8")
    active, is_demo = dashboard.resolve_results_dir(results_dir, demo_dir)
    assert active == results_dir
    assert is_demo is False


def test_missing_or_malformed_files_return_friendly_messages(tmp_path: Path) -> None:
    dashboard = _load_dashboard_module()

    scored, results, samples, err = dashboard._safe_load_qa(tmp_path, tmp_path)
    assert scored == []
    assert results == []
    assert samples == []
    assert err is not None

    bad_jsonl = tmp_path / "consistency.jsonl"
    bad_jsonl.write_text("not valid json\n", encoding="utf-8")
    rows, cons_err = dashboard._safe_load_jsonl_dicts(bad_jsonl)
    assert rows == []
    assert cons_err is not None and "consistency.jsonl" in cons_err


def test_pricing_settings_ignores_env_and_api_keys(tmp_path: Path) -> None:
    dashboard = _load_dashboard_module()
    cfg = tmp_path / "evalkit.yaml"
    cfg.write_text(
        "models:\n"
        "  demo-model:\n"
        "    model: demo-id\n"
        "    input_cost_per_1m: 0.25\n"
        "    output_cost_per_1m: 1.0\n",
        encoding="utf-8",
    )
    settings = dashboard.load_pricing_settings(cfg)
    assert settings.models["demo-model"].input_cost_per_1m == 0.25
    assert settings.models["demo-model"].output_cost_per_1m == 1.0
    assert settings.models["demo-model"].api_key is None


def test_dashboard_renders_all_pages_on_demo_results() -> None:
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    dashboard = _load_dashboard_module()

    app = streamlit_testing.AppTest.from_file(str(DASHBOARD_PATH), default_timeout=20)
    app.run()
    assert not app.exception
    assert any("SAMPLE DATA" in item.value for item in app.warning)

    for page_name in dashboard.PAGES:
        app.sidebar.radio[0].set_value(page_name).run()
        assert not app.exception, f"Exception on page {page_name}: {app.exception}"
