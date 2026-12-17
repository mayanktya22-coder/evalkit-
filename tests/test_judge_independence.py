"""Tests for judge model independence checks and result metadata."""

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from evalkit.calibration import PairwiseJudge
from evalkit.clients.client import Completion
from evalkit.config import (
    Settings,
    build_judge_client,
    check_judge_models,
    enforce_judge_independence,
    judge_is_same_as_subject,
    load_settings,
    resolve_judge_config,
)
from evalkit.runner import run_experiment
from evalkit.schemas import ExperimentConfig, ModelConfig
from evalkit.scorers.accuracy import AccuracyScorer
from evalkit.scorers.consistency import ConsistencyScorer
from evalkit.scorers.hallucination import HallucinationScorer


class FakeClient:
    """Return queued replies and record each prompt."""

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = list(replies or [])
        self.prompts: list[str] = []

    def complete(self, prompt: str, params: dict | None = None) -> Completion:
        self.prompts.append(prompt)
        return Completion(text=self.replies.pop(0), model="fake")


class FakeOpenAI:
    """Stand-in for openai.OpenAI that returns one fixed reply."""

    def __init__(self) -> None:
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Paris"))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        )


def _model_config(model_id: str) -> ModelConfig:
    return ModelConfig(
        model=model_id,
        base_url="https://example.test/v1",
        api_key=SecretStr("test-key-not-real"),
    )


def _settings(
    tmp_path: Path,
    *,
    judge_model: str | None = "m2",
    allow_same_judge: bool = False,
) -> Settings:
    return Settings(
        models={"m1": _model_config("model-one"), "m2": _model_config("model-two")},
        judge_model=judge_model,
        allow_same_judge=allow_same_judge,
        cache_dir=tmp_path / "cache",
    )


def _write_inputs(tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "qa.jsonl").write_text(
        json.dumps({"id": "s1", "input": "Capital of France?"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "direct.txt").write_text("Q: {{input}}", encoding="utf-8")


def test_different_models_pass_without_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="evalkit")
    settings = _settings(tmp_path, judge_model="m2")

    same = enforce_judge_independence(settings, "m1")
    client, client_same = build_judge_client(settings, "m1")

    assert same is False
    assert client_same is False
    assert judge_is_same_as_subject(settings, "m1") is False
    assert client.config.model == "model-two"
    assert caplog.records == []


def test_same_model_raises_by_default(tmp_path: Path) -> None:
    settings = _settings(tmp_path, judge_model="m1")

    with pytest.raises(ValueError, match="same as the model under test"):
        enforce_judge_independence(settings, "m1")
    with pytest.raises(ValueError, match="same as the model under test"):
        build_judge_client(settings, "m1")
    with pytest.raises(ValueError, match="same as the model under test"):
        check_judge_models("m1", "m1")


def test_allow_same_judge_warns_once(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="evalkit")
    settings = _settings(tmp_path, judge_model="m1", allow_same_judge=True)
    warned: set[tuple[str, str]] = set()

    assert enforce_judge_independence(settings, "m1", warned=warned) is True
    assert enforce_judge_independence(settings, "m1", warned=warned) is True
    client, same = build_judge_client(settings, "m1", warned=warned)

    assert same is True
    assert client.config.model == "model-one"
    warnings = [record for record in caplog.records if "same as the model" in record.message]
    assert len(warnings) == 1


def test_judge_env_overrides_and_fallback(tmp_path: Path) -> None:
    settings = _settings(tmp_path, judge_model="m2")
    settings.judge_base_url = "https://judge.test/v1"
    settings.judge_api_key = SecretStr("judge-key-not-real")

    config = resolve_judge_config(settings, "m1")
    client, same = build_judge_client(settings, "m1")

    assert config.model == "model-two"
    assert config.base_url == "https://judge.test/v1"
    assert config.resolved_api_key() == "judge-key-not-real"
    assert client.config.base_url == "https://judge.test/v1"
    assert same is False


def test_load_settings_reads_judge_flags_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    yaml_path = tmp_path / "evalkit.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "judge_model: m2",
                "allow_same_judge: false",
                "models:",
                "  m1:",
                "    model: model-one",
                "    base_url: https://example.test/v1",
                "  m2:",
                "    model: model-two",
                "    base_url: https://example.test/v2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("JUDGE_BASE_URL", "https://judge.test/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "judge-key-not-real")
    monkeypatch.setenv("ALLOW_SAME_JUDGE", "true")

    settings = load_settings(yaml_path, tmp_path / "missing.env")

    assert settings.judge_model == "m2"
    assert settings.allow_same_judge is True
    assert settings.judge_base_url == "https://judge.test/v1"
    assert settings.judge_api_key is not None
    assert settings.judge_api_key.get_secret_value() == "judge-key-not-real"


def test_scorers_enforce_judge_independence(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="same as the model under test"):
        AccuracyScorer(
            "judge", client=FakeClient(), subject_model="m1", judge_model="m1"
        )
    with pytest.raises(ValueError, match="same as the model under test"):
        HallucinationScorer(FakeClient(), subject_model="m1", judge_model="m1")
    with pytest.raises(ValueError, match="same as the model under test"):
        ConsistencyScorer(
            FakeClient(),
            judge_client=FakeClient(),
            subject_model="m1",
            judge_model="m1",
        )
    with pytest.raises(ValueError, match="same as the model under test"):
        PairwiseJudge(FakeClient(), subject_model="m1", judge_model="m1")

    assert AccuracyScorer(
        "judge",
        client=FakeClient(),
        subject_model="m1",
        judge_model="m2",
    ).judge_same_as_subject is False
    assert AccuracyScorer(
        "judge",
        client=FakeClient(),
        subject_model="m1",
        judge_model="m1",
        allow_same_judge=True,
    ).judge_same_as_subject is True


def test_scorers_build_separate_judge_client_from_settings(tmp_path: Path) -> None:
    settings = _settings(tmp_path, judge_model="m2")

    accuracy = AccuracyScorer("judge", settings=settings, subject_model="m1")
    hallucination = HallucinationScorer(settings=settings, subject_model="m1")
    pairwise = PairwiseJudge(settings=settings, subject_model="m1")

    assert accuracy.client.config.model == "model-two"
    assert hallucination.client.config.model == "model-two"
    assert pairwise.client.config.model == "model-two"
    assert accuracy.judge_same_as_subject is False
    assert hallucination.judge_same_as_subject is False
    assert pairwise.judge_same_as_subject is False


def test_consistency_has_no_silent_judge_fallback(tmp_path: Path) -> None:
    scorer = ConsistencyScorer(FakeClient(), judge_client=None)

    with pytest.raises(ValueError, match="judge_client"):
        scorer.score("Paris", input="Capital of France?")


def test_runner_records_judge_same_metadata_and_warns_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="evalkit")
    _write_inputs(tmp_path)
    settings = _settings(tmp_path, judge_model="m1", allow_same_judge=True)
    settings.cache_dir = tmp_path / "cache"
    experiment = ExperimentConfig(
        name="test",
        dataset=str(tmp_path / "data" / "qa.jsonl"),
        prompts=[str(tmp_path / "prompts" / "direct.txt")],
        models=["m1"],
        output=str(tmp_path / "results" / "out.jsonl"),
    )

    summary = run_experiment(
        experiment, settings, client_factory=lambda **_: FakeOpenAI()
    )

    assert len(summary.results) == 1
    assert summary.results[0].metadata["judge_same_as_subject"] is True
    row = json.loads(summary.output_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["metadata"]["judge_same_as_subject"] is True
    warnings = [record for record in caplog.records if "same as the model" in record.message]
    assert len(warnings) == 1


def test_runner_records_false_for_different_judge(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    settings = _settings(tmp_path, judge_model="m2")
    experiment = ExperimentConfig(
        name="test",
        dataset=str(tmp_path / "data" / "qa.jsonl"),
        prompts=[str(tmp_path / "prompts" / "direct.txt")],
        models=["m1"],
        output=str(tmp_path / "results" / "out.jsonl"),
    )

    summary = run_experiment(
        experiment, settings, client_factory=lambda **_: FakeOpenAI()
    )

    assert summary.results[0].metadata["judge_same_as_subject"] is False


def test_runner_raises_for_same_judge_without_flag(tmp_path: Path) -> None:
    _write_inputs(tmp_path)
    settings = _settings(tmp_path, judge_model="m1", allow_same_judge=False)
    experiment = ExperimentConfig(
        name="test",
        dataset=str(tmp_path / "data" / "qa.jsonl"),
        prompts=[str(tmp_path / "prompts" / "direct.txt")],
        models=["m1"],
        output=str(tmp_path / "results" / "out.jsonl"),
    )

    with pytest.raises(ValueError, match="same as the model under test"):
        run_experiment(experiment, settings, client_factory=lambda **_: FakeOpenAI())
    assert not (tmp_path / "results" / "out.jsonl").exists()
