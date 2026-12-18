"""Tests for batched, resumable evaluation runs with mocked clients."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from evalkit.clients import BudgetExceededError
from evalkit.config import Settings
from evalkit.planner import plan_requests
from evalkit.runner import (
    _call_or_stop,
    _RunStopped,
    run_evaluation,
    scorer_output_paths,
)
from evalkit.schemas import ExperimentConfig, ModelConfig


class FakeOpenAI:
    """Return JSON for judge prompts and a short answer for QA prompts."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create),
        )

    def _create(self, **kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        self.prompts.append(prompt)
        if "Reply with one JSON object only" in prompt:
            if '"verdict"' in prompt:
                content = '{"verdict": true, "reasoning": "ok"}'
            elif '"claims"' in prompt:
                content = '{"claims": ["claim one"]}'
            elif '"label"' in prompt:
                content = '{"label": "supported", "reasoning": "ok"}'
            elif '"paraphrases"' in prompt:
                content = '{"paraphrases": ["paraphrase one", "paraphrase two"]}'
            elif '"same"' in prompt:
                content = '{"same": true, "reasoning": "same"}'
            else:
                content = "{}"
        else:
            content = "Paris"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(
                prompt_tokens=2, completion_tokens=1, total_tokens=3
            ),
        )


class FakeEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class FakeHTTPError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def _model(model_id: str) -> ModelConfig:
    return ModelConfig(
        model=model_id,
        base_url="https://example.test/v1",
        api_key=SecretStr("test-key-not-real"),
    )


def _write_inputs(tmp_path: Path, qa_count: int = 3, hall_count: int = 2) -> Path:
    qa_path = tmp_path / "data" / "qa.jsonl"
    hall_path = tmp_path / "data" / "hall.jsonl"
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    qa_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"q{i}",
                    "question": f"question {i}",
                    "answer": "Paris",
                    "aliases": [],
                    "metadata": {"category": "geo", "type": "factual"},
                }
            )
            for i in range(qa_count)
        )
        + "\n",
        encoding="utf-8",
    )
    hall_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"h{i}",
                    "passage_id": "p1",
                    "context": "Paris is the capital of France.",
                    "question": f"hall question {i}",
                    "answer": "Paris",
                    "answerable": True,
                    "expected_behavior": "answer_from_context",
                    "metadata": {"category": "hall", "type": "context_qa"},
                }
            )
            for i in range(hall_count)
        )
        + "\n",
        encoding="utf-8",
    )
    return hall_path


def _experiment(tmp_path: Path, hall_path: Path) -> ExperimentConfig:
    return ExperimentConfig(
        name="test",
        dataset=str(tmp_path / "data" / "qa.jsonl"),
        hallucination_dataset=str(hall_path),
        prompts=["prompts/qa_direct.txt"],
        models=["model_a", "model_b"],
        judge_model="judge",
        output=str(tmp_path / "results" / "sample_qa.jsonl"),
        accuracy_temperature=0.0,
        consistency_temperature=0.7,
        consistency_repeats=3,
        consistency_paraphrases=2,
        assumed_claims_per_answer=2,
    )


def _settings(tmp_path: Path, *, budget: int = 1000) -> Settings:
    return Settings(
        models={
            "model_a": _model("model-a-id"),
            "model_b": _model("model-b-id"),
            "judge": _model("judge-id"),
        },
        judge_model="judge",
        cache_dir=tmp_path / "cache",
        daily_request_budget=budget,
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_rerun_skips_completed_items_without_api_calls(tmp_path: Path) -> None:
    hall_path = _write_inputs(tmp_path)
    experiment = _experiment(tmp_path, hall_path)
    settings = _settings(tmp_path)
    fake = FakeOpenAI()

    first = run_evaluation(
        experiment,
        settings,
        only="accuracy",
        limit=2,
        client_factory=lambda **_: fake,
    )
    assert first.written["accuracy"] == 4
    first_calls = len(fake.prompts)
    assert first_calls > 0
    path = scorer_output_paths(experiment)["accuracy"]
    assert len(_rows(path)) == 4

    # Remove the cache to show that completed result rows are skipped too.
    shutil.rmtree(settings.cache_dir)
    second = run_evaluation(
        experiment,
        settings,
        only="accuracy",
        limit=2,
        client_factory=lambda **_: fake,
    )

    assert second.written["accuracy"] == 0
    assert second.skipped["accuracy"] == 4
    assert len(fake.prompts) == first_calls
    assert len(_rows(path)) == 4


def test_rerun_uses_cache_when_result_file_is_missing(tmp_path: Path) -> None:
    hall_path = _write_inputs(tmp_path)
    experiment = _experiment(tmp_path, hall_path)
    settings = _settings(tmp_path)
    fake = FakeOpenAI()

    run_evaluation(
        experiment,
        settings,
        only="accuracy",
        limit=1,
        client_factory=lambda **_: fake,
    )
    first_calls = len(fake.prompts)
    assert first_calls > 0

    # Remove result rows but keep the cache.
    scorer_output_paths(experiment)["accuracy"].unlink()
    second = run_evaluation(
        experiment,
        settings,
        only="accuracy",
        limit=1,
        client_factory=lambda **_: fake,
    )

    assert second.written["accuracy"] == 2
    assert len(fake.prompts) == first_calls  # no new API calls; cache was used


def test_only_and_limit_run_each_scorer_separately(tmp_path: Path) -> None:
    hall_path = _write_inputs(tmp_path)
    experiment = _experiment(tmp_path, hall_path)
    settings = _settings(tmp_path)
    fake = FakeOpenAI()
    embedder = FakeEmbedder()

    accuracy = run_evaluation(
        experiment,
        settings,
        only="accuracy",
        limit=1,
        client_factory=lambda **_: fake,
        embedder=embedder,
    )
    assert accuracy.written["accuracy"] == 2
    calls_after_accuracy = len(fake.prompts)
    assert calls_after_accuracy > 0
    assert not scorer_output_paths(experiment)["hallucination"].exists()
    assert not scorer_output_paths(experiment)["consistency"].exists()

    hallucination = run_evaluation(
        experiment,
        settings,
        only="hallucination",
        limit=1,
        client_factory=lambda **_: fake,
        embedder=embedder,
    )
    assert hallucination.written["hallucination"] == 2
    calls_after_hall = len(fake.prompts)
    assert calls_after_hall > calls_after_accuracy
    hall_rows = _rows(scorer_output_paths(experiment)["hallucination"])
    assert hall_rows[0]["metadata"]["answerable"] is True
    assert hall_rows[0]["metadata"]["supported"] == 1

    consistency = run_evaluation(
        experiment,
        settings,
        only="consistency",
        limit=1,
        client_factory=lambda **_: fake,
        embedder=embedder,
    )
    assert consistency.written["consistency"] == 2
    # Cache sharing can lower this from the dry-run upper bound of 16 calls.
    assert 16 > len(fake.prompts) - calls_after_hall > 0
    cons_rows = _rows(scorer_output_paths(experiment)["consistency"])
    assert len(cons_rows) == 2
    assert cons_rows[0]["baseline_output"] == "Paris"
    assert cons_rows[0]["self_agreement"] == 1.0
    assert cons_rows[0]["paraphrase_cosine_mean"] == 1.0
    assert cons_rows[0]["paraphrase_judge_same_rate"] == 1.0


def test_budget_stop_keeps_partial_results_and_resume_completes(
    tmp_path: Path,
) -> None:
    hall_path = _write_inputs(tmp_path, qa_count=3)
    experiment = _experiment(tmp_path, hall_path)
    experiment.models = ["model_a"]
    fake = FakeOpenAI()

    first = run_evaluation(
        experiment,
        _settings(tmp_path, budget=3),
        only="accuracy",
        client_factory=lambda **_: fake,
    )
    path = scorer_output_paths(experiment)["accuracy"]

    assert first.stopped_reason == "budget"
    assert first.written["accuracy"] == 1
    assert len(_rows(path)) == 1
    assert len(fake.prompts) == 3

    # Each QA item needs 1 answer + 1 judge call. The answer for item 2 is
    # cached from the stopped run, so resume needs the judge call for item 2
    # and both calls for item 3.
    second = run_evaluation(
        experiment,
        _settings(tmp_path, budget=100),
        only="accuracy",
        client_factory=lambda **_: fake,
    )

    assert second.stopped_reason is None
    assert second.skipped["accuracy"] == 1
    assert second.written["accuracy"] == 2
    assert len(_rows(path)) == 3
    assert len(fake.prompts) == 3 + 3


def test_429_and_budget_turn_into_clean_stops() -> None:
    def raise_error(error: Exception) -> None:
        raise error

    with pytest.raises(_RunStopped) as rate:
        _call_or_stop(raise_error, FakeHTTPError(429))
    assert rate.value.reason == "rate_limit"

    with pytest.raises(_RunStopped) as budget:
        _call_or_stop(raise_error, BudgetExceededError("limit"))
    assert budget.value.reason == "budget"

    with pytest.raises(FakeHTTPError):
        _call_or_stop(raise_error, FakeHTTPError(400))


def test_dry_run_counts_change_with_only_and_limit(tmp_path: Path) -> None:
    hall_path = _write_inputs(tmp_path, qa_count=3, hall_count=2)
    experiment = _experiment(tmp_path, hall_path)
    settings = _settings(tmp_path)

    smoke = plan_requests(experiment, settings, limit=2)
    # Per model for 2 QA + 2 hall items:
    # accuracy 2 model + 2 judge, hallucination 2 + 6, consistency 10 + 6.
    assert smoke.model_requests == 2 * (2 + 2 + 10)
    assert smoke.judge_requests == 2 * (2 + 6 + 6)
    assert smoke.total_requests == 56

    accuracy = plan_requests(experiment, settings, only="accuracy", limit=2)
    assert accuracy.model_requests == 4
    assert accuracy.judge_requests == 4
    assert accuracy.total_requests == 8

    consistency = plan_requests(experiment, settings, only="consistency")
    assert consistency.model_requests == 2 * 3 * (3 + 2)
    assert consistency.judge_requests == 2 * 3 * (1 + 2)

    hallucination = plan_requests(experiment, settings, only="hallucination")
    assert hallucination.model_requests == 2 * 2
    assert hallucination.judge_requests == 2 * 2 * (1 + 2)
