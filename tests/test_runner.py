"""Tests for the experiment runner with a mocked SDK."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import SecretStr

from evalkit.config import Settings
from evalkit.runner import run_experiment
from evalkit.schemas import ExperimentConfig, ModelConfig


def _reply(text: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
    )


class FakeOpenAI:
    """Stand-in for openai.OpenAI. Answers based on the prompt text."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        return _reply(f"reply to: {prompt}")


def _write_inputs(tmp_path: Path, n_samples: int = 3) -> None:
    lines = [
        json.dumps({"id": f"s{i}", "input": f"question {i}", "reference": f"ref {i}"})
        for i in range(1, n_samples + 1)
    ]
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "qa.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "direct.txt").write_text("Direct: {{input}}", encoding="utf-8")
    (tmp_path / "prompts" / "cot.txt").write_text("Step by step: {{input}}", encoding="utf-8")


def _settings(tmp_path: Path, budget: int = 100) -> Settings:
    model = ModelConfig(
        model="fake-model",
        base_url="https://example.test/v1",
        api_key=SecretStr("test-key-not-real"),
    )
    return Settings(
        models={"m1": model, "m2": model.model_copy(update={"model": "fake-model-2"})},
        cache_dir=tmp_path / "cache",
        daily_request_budget=budget,
    )


def _experiment(tmp_path: Path, models: list[str]) -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        dataset=str(tmp_path / "data" / "qa.jsonl"),
        prompts=[
            str(tmp_path / "prompts" / "direct.txt"),
            str(tmp_path / "prompts" / "cot.txt"),
        ],
        models=models,
        output=str(tmp_path / "results" / "out.jsonl"),
    )


def test_runs_every_combination_and_writes_jsonl(tmp_path: Path) -> None:
    """3 samples x 2 prompts x 2 models = 12 JSONL lines."""
    _write_inputs(tmp_path, n_samples=3)
    fake = FakeOpenAI()

    summary = run_experiment(
        _experiment(tmp_path, ["m1", "m2"]),
        _settings(tmp_path),
        client_factory=lambda **_: fake,
    )

    assert len(summary.results) == 12
    assert summary.stopped_by_budget is False
    assert len(fake.calls) == 12

    rows = [
        json.loads(line)
        for line in summary.output_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 12
    combos = {(r["sample_id"], r["model"], r["prompt_name"]) for r in rows}
    assert len(combos) == 12
    assert {r["prompt_name"] for r in rows} == {"direct", "cot"}
    assert {r["model"] for r in rows} == {"m1", "m2"}
    first = rows[0]
    assert first["output"].startswith("reply to: ")
    assert first["cached"] is False
    assert first["usage"]["total_tokens"] == 4


def test_rerun_uses_cache_and_makes_no_new_calls(tmp_path: Path) -> None:
    """The second run reads the cache and keeps the same output."""
    _write_inputs(tmp_path, n_samples=2)
    fake = FakeOpenAI()
    experiment = _experiment(tmp_path, ["m1"])

    first = run_experiment(
        experiment, _settings(tmp_path), client_factory=lambda **_: fake
    )
    second = run_experiment(
        experiment, _settings(tmp_path), client_factory=lambda **_: fake
    )

    assert len(first.results) == 4
    assert len(fake.calls) == 4
    assert all(result.cached for result in second.results)
    assert [r.output for r in first.results] == [r.output for r in second.results]


def test_budget_stops_run_early_and_keeps_saved_rows(tmp_path: Path) -> None:
    """A budget of 2 stops the run after 2 combinations."""
    _write_inputs(tmp_path, n_samples=3)
    fake = FakeOpenAI()

    summary = run_experiment(
        _experiment(tmp_path, ["m1"]),
        _settings(tmp_path, budget=2),
        client_factory=lambda **_: fake,
    )

    assert summary.stopped_by_budget is True
    assert len(summary.results) == 2
    assert len(fake.calls) == 2
    lines = summary.output_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
