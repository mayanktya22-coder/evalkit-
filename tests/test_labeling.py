"""Tests for the blind human-labeling tool."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from evalkit.calibration import calibrate, load_human_labels
from evalkit.labeling import (
    LabelingError,
    collect_candidates,
    run_labeling,
    sample_candidates,
)
from evalkit.schemas import ExperimentConfig


def _write_case(tmp_path: Path) -> tuple[ExperimentConfig, Path]:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()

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
            "metadata": {"category": "science", "type": "factual"},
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

    accuracy_rows = []
    for sample_id, question_answer in (("qa-1", "Paris"), ("qa-2", "Jupiter")):
        for model in ("model_a", "model_b"):
            accuracy_rows.append(
                {
                    "sample_id": sample_id,
                    "model": model,
                    "prompt_name": "qa_direct",
                    "output": f"{question_answer} from {model}",
                    "metadata": {
                        "judge_accuracy": 1.0,
                        "judge_reasoning": f"SECRET-JUDGE-{sample_id}-{model}",
                    },
                }
            )
    (results_dir / "sample_qa.jsonl").write_text(
        "\n".join(json.dumps(row) for row in accuracy_rows) + "\n",
        encoding="utf-8",
    )
    hall_result = {
        "sample_id": "hal-1",
        "model": "model_a",
        "prompt_name": "qa_direct",
        "output": "1912",
        "metadata": {
            "answerable": True,
            "supported": 1,
            "contradicted": 0,
            "not_mentioned": 0,
            "abstention": False,
            "claims": [{"claim": "1912", "label": "supported"}],
        },
    }
    (results_dir / "hallucination.jsonl").write_text(
        json.dumps(hall_result) + "\n", encoding="utf-8"
    )

    experiment = ExperimentConfig(
        name="test",
        dataset=str(data_dir / "real_qa.jsonl"),
        hallucination_dataset=str(data_dir / "real_hallucination.jsonl"),
        prompts=["prompts/qa_direct.txt"],
        models=["model_a", "model_b"],
        output=str(results_dir / "sample_qa.jsonl"),
    )
    return experiment, tmp_path / "labels.jsonl"


def test_sampling_is_seeded_and_stratified(tmp_path: Path) -> None:
    experiment, _ = _write_case(tmp_path)
    candidates = collect_candidates(experiment)
    assert len(candidates) == 5

    first = sample_candidates(candidates, 5, seed=7)
    second = sample_candidates(candidates, 5, seed=7)

    assert [item.id for item in first] == [item.id for item in second]
    assert len({item.model for item in first}) == 2
    assert len({item.category for item in first}) == 3


def test_labels_are_saved_with_real_flag_and_calibration(
    tmp_path: Path,
) -> None:
    experiment, labels = _write_case(tmp_path)
    state = tmp_path / "state.json"
    answers = iter(["a", "b", "a", "b", "a"])
    output: list[str] = []

    result = run_labeling(
        experiment,
        n=5,
        labels_path=labels,
        state_path=state,
        input_fn=lambda _: next(answers),
        output_fn=output.append,
    )

    assert result.completed is True
    assert result.labeled_now == 5
    assert result.pending == 0

    rows = [
        json.loads(line)
        for line in labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 5
    assert all(row["synthetic"] is False for row in rows)
    assert all(row["human_label"] in ("A", "B") for row in rows)
    assert {row["id"].split(":")[0] for row in rows} == {"accuracy", "hallucination"}
    # The labels file is readable by the calibration loader.
    items = load_human_labels(labels)
    assert len(items) == 5
    assert not labels.with_name(labels.name + ".tmp").exists()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report = calibrate(items)
    assert caught == []
    assert report.synthetic is False

    text = "\n".join(output)
    prompt_text = text.split("Labels complete", 1)[0]
    assert "SECRET-JUDGE" not in prompt_text
    assert "judge_accuracy" not in prompt_text
    assert "Percent agreement:" in text
    assert "Cohen's kappa:" in text


def test_labeling_resumes_in_several_sittings(tmp_path: Path) -> None:
    experiment, labels = _write_case(tmp_path)
    state = tmp_path / "state.json"

    first_answers = iter(["a", "q"])
    first_output: list[str] = []
    first = run_labeling(
        experiment,
        n=5,
        labels_path=labels,
        state_path=state,
        input_fn=lambda _: next(first_answers),
        output_fn=first_output.append,
    )

    assert first.completed is False
    assert first.labeled_now == 1
    assert first.pending == 4
    assert len(load_human_labels(labels)) == 1
    assert "Resume" not in "\n".join(first_output)

    answers = iter(["b", "a", "b", "a"])
    second_output: list[str] = []
    second = run_labeling(
        experiment,
        n=5,
        labels_path=labels,
        state_path=state,
        input_fn=lambda _: next(answers),
        output_fn=second_output.append,
    )

    assert second.completed is True
    assert second.labeled_before == 1
    assert second.labeled_now == 4
    assert len(load_human_labels(labels)) == 5
    assert "Percent agreement:" in "\n".join(second_output)


def test_refuses_prefilled_labels(tmp_path: Path) -> None:
    experiment, labels = _write_case(tmp_path)
    state = tmp_path / "state.json"
    prefilled = {
        "id": "accuracy:qa-1:model_a:qa_direct",
        "question": "Capital of France?",
        "answer_a": "Paris",
        "answer_b": "Paris",
        "human_label": "A",
        "judge_label": "A",
        "synthetic": False,
    }
    labels.write_text(json.dumps(prefilled) + "\n", encoding="utf-8")

    with pytest.raises(LabelingError, match="(?i)pre-filled"):
        run_labeling(
            experiment,
            n=5,
            labels_path=labels,
            state_path=state,
            input_fn=lambda _: "a",
            output_fn=lambda _: None,
        )

    # Also refuse an injected pre-filled row once a session state exists.
    labels.write_text("", encoding="utf-8")
    answers = iter(["a", "q"])
    run_labeling(
        experiment,
        n=5,
        labels_path=labels,
        state_path=state,
        input_fn=lambda _: next(answers),
        output_fn=lambda _: None,
    )
    with labels.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({**prefilled, "id": "accuracy:injected"}) + "\n")
    with pytest.raises(LabelingError, match="(?i)pre-filled"):
        run_labeling(
            experiment,
            n=5,
            labels_path=labels,
            state_path=state,
            input_fn=lambda _: "a",
            output_fn=lambda _: None,
        )


def test_never_generates_labels_on_eof(tmp_path: Path) -> None:
    experiment, labels = _write_case(tmp_path)
    state = tmp_path / "state.json"
    output: list[str] = []

    def stop(_: str) -> str:
        raise EOFError

    result = run_labeling(
        experiment,
        n=5,
        labels_path=labels,
        state_path=state,
        input_fn=stop,
        output_fn=output.append,
    )

    assert result.completed is False
    assert result.labeled_now == 0
    assert not labels.exists() or labels.read_text(encoding="utf-8").strip() == ""
    assert "Stopped with 0/5 labels saved." in "\n".join(output)
    assert "Judge verdicts stay hidden" in "\n".join(output)
