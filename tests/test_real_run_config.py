"""Tests for the real-run experiment config, dry-run plan, and judge check."""

import json
from pathlib import Path

import pytest
from pydantic import SecretStr

from evalkit.config import (
    Settings,
    apply_experiment_overrides,
    enforce_experiment_judge_independence,
    load_experiment,
)
from evalkit.planner import plan_requests
from evalkit.schemas import ExperimentConfig, ModelConfig

ROOT = Path(__file__).resolve().parent.parent


def _settings(tmp_path: Path, *, judge_model: str = "judge") -> Settings:
    def model(model_id: str) -> ModelConfig:
        return ModelConfig(
            model=model_id,
            base_url="https://example.test/v1",
            api_key=SecretStr("test-key-not-real"),
        )

    return Settings(
        models={
            "model_a": model("model-a-id"),
            "model_b": model("model-b-id"),
            "judge": model("judge-id"),
        },
        judge_model=judge_model,
        cache_dir=tmp_path / "cache",
    )


def _experiment(tmp_path: Path, *, judge_model: str = "judge") -> ExperimentConfig:
    (tmp_path / "qa.jsonl").write_text(
        "\n".join(
            json.dumps({"id": f"q{i}", "question": "q", "answer": "a"})
            for i in range(5)
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "hall.jsonl").write_text(
        "\n".join(
            json.dumps({"id": f"h{i}", "question": "q", "answer": "a"})
            for i in range(3)
        )
        + "\n",
        encoding="utf-8",
    )
    return ExperimentConfig(
        name="test",
        dataset=str(tmp_path / "qa.jsonl"),
        hallucination_dataset=str(tmp_path / "hall.jsonl"),
        prompts=["prompts/qa_direct.txt"],
        models=["model_a", "model_b"],
        judge_model=judge_model,
        output=str(tmp_path / "out.jsonl"),
        accuracy_temperature=0.0,
        consistency_temperature=0.7,
        consistency_repeats=3,
        consistency_paraphrases=2,
        assumed_claims_per_answer=2,
    )


def test_real_run_yaml_has_required_settings() -> None:
    experiment = load_experiment(ROOT / "experiments" / "real_run.yaml")

    assert experiment.dataset == "data/real_qa.jsonl"
    assert experiment.hallucination_dataset == "data/real_hallucination.jsonl"
    assert len(experiment.models) == 2
    assert experiment.judge_model not in experiment.models
    assert experiment.accuracy_temperature == 0.0
    assert experiment.consistency_temperature > 0
    assert experiment.consistency_repeats == 3
    assert experiment.consistency_paraphrases == 2
    assert experiment.daily_request_budget_env == "DAILY_REQUEST_BUDGET"


def test_dry_run_request_counts_per_model_and_judge(tmp_path: Path) -> None:
    experiment = _experiment(tmp_path)
    settings = _settings(tmp_path)

    plan = plan_requests(experiment, settings)

    assert plan.qa_items == 5
    assert plan.hallucination_items == 3
    assert plan.total_requests == 124
    assert plan.model_requests == 66
    assert plan.judge_requests == 58
    for item in plan.models:
        assert item.model_requests == 33
        assert item.judge_requests == 29


def test_experiment_judge_must_differ_from_models_under_test(tmp_path: Path) -> None:
    settings = _settings(tmp_path, judge_model="model_a")
    experiment = _experiment(tmp_path, judge_model="model_a")

    with pytest.raises(ValueError, match="same as the model under test"):
        enforce_experiment_judge_independence(settings, experiment)

    independent = _experiment(tmp_path, judge_model="judge")
    # apply_experiment_overrides replaces the global judge with the experiment judge
    overridden = apply_experiment_overrides(
        _settings(tmp_path, judge_model="model_a"), independent
    )
    assert overridden.judge_model == "judge"
    assert enforce_experiment_judge_independence(overridden, independent) == []
