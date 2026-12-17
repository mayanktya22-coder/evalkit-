"""Tests for calibration: agreement, Cohen's kappa, and bias checks."""

import json
from pathlib import Path

import pytest

from evalkit.calibration import (
    LabelItem,
    PairwiseJudge,
    PairwiseVerdict,
    calibrate,
    check_position_bias,
    check_verbosity_bias,
    cohen_kappa,
    load_human_labels,
    percent_agreement,
)
from evalkit.clients.client import Completion


class FakeClient:
    """Return queued replies and record each prompt."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[str] = []

    def complete(self, prompt: str, params: dict | None = None) -> Completion:
        self.calls.append(prompt)
        return Completion(text=self.replies.pop(0), model="judge-model")


def _items() -> list[LabelItem]:
    return [
        LabelItem(
            id="p1",
            question="Capital of France?",
            answer_a="Paris",
            answer_b="Lyon is a city in France",
            human_label="A",
            judge_label="A",
        ),
        LabelItem(
            id="p2",
            question="Who wrote Hamlet?",
            answer_a="Shakespeare",
            answer_b="William Shakespeare wrote Hamlet around 1600",
            human_label="A",
            judge_label="A",
        ),
    ]


def test_kappa_perfect_agreement() -> None:
    assert cohen_kappa(["A", "A", "B", "B"], ["A", "A", "B", "B"]) == pytest.approx(1.0)
    assert cohen_kappa([True, True, False], [True, True, False]) == pytest.approx(1.0)


def test_kappa_known_two_category_example() -> None:
    # po = 3/4, pe = 0.5 * 0.25 + 0.5 * 0.75 = 0.5, kappa = 0.5.
    human = ["A", "A", "B", "B"]
    judge = ["A", "B", "B", "B"]
    assert cohen_kappa(human, judge) == pytest.approx(0.5)


def test_kappa_known_three_category_example() -> None:
    # po = 3/4, pe = 0.25 + 0.125 = 0.375, kappa = 0.6.
    human = ["A", "B", "C", "A"]
    judge = ["A", "B", "B", "A"]
    assert cohen_kappa(human, judge) == pytest.approx(0.6)


def test_kappa_complete_disagreement_is_negative() -> None:
    human = ["A", "A", "B", "B"]
    judge = ["B", "B", "A", "A"]
    assert cohen_kappa(human, judge) == pytest.approx(-1.0)


def test_kappa_constant_labels() -> None:
    assert cohen_kappa(["A", "A", "A"], ["A", "A", "A"]) == pytest.approx(1.0)
    assert cohen_kappa(["A", "A"], ["B", "B"]) == pytest.approx(0.0)


def test_kappa_normalizes_bool_and_string_labels() -> None:
    human = [True, False, True, False]
    judge = ["true", "false", "true", "true"]
    # po = 0.75, pe = 0.5 * 0.75 + 0.5 * 0.25 = 0.5, kappa = 0.5.
    assert cohen_kappa(human, judge) == pytest.approx(0.5)


def test_kappa_and_agreement_validate_inputs() -> None:
    with pytest.raises(ValueError, match="same length"):
        cohen_kappa(["A"], ["A", "B"])
    with pytest.raises(ValueError, match="At least one"):
        cohen_kappa([], [])
    with pytest.raises(ValueError, match="same length"):
        percent_agreement(["A"], [])
    with pytest.raises(ValueError, match="At least one"):
        percent_agreement([], [])


def test_percent_agreement_is_a_percentage() -> None:
    assert percent_agreement(["A", "A", "B", "B"], ["A", "B", "B", "B"]) == pytest.approx(
        75.0
    )
    assert percent_agreement(["A"], ["B"]) == pytest.approx(0.0)


def test_load_human_labels_and_calibrate(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    rows = [
        {
            "id": "1",
            "question": "q1",
            "answer_a": "a1",
            "answer_b": "b1",
            "human_label": "a",
            "judge_label": "A",
        },
        {
            "id": "2",
            "question": "q2",
            "answer_a": "a2",
            "answer_b": "b2",
            "human_label": "A",
            "judge_label": "B",
        },
        {
            "id": "3",
            "question": "q3",
            "answer_a": "a3",
            "answer_b": "b3",
            "human_label": "B",
            "judge_label": "B",
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    items = load_human_labels(path)
    report = calibrate(items)

    assert [item.id for item in items] == ["1", "2", "3"]
    assert items[0].human_label == "A"
    assert report.n == 3
    assert report.percent_agreement == pytest.approx(200 / 3)
    # po = 2/3, pe = (2/3 * 1/3) + (1/3 * 2/3) = 4/9, kappa = (2/3 - 4/9) / (5/9) = 0.4.
    assert report.cohen_kappa == pytest.approx(0.4)
    assert report.disagreements == ["2"]


def test_synthetic_labels_warn_and_set_report_flag(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    row = {
        "id": "1",
        "question": "q",
        "answer_a": "a",
        "answer_b": "b",
        "human_label": "A",
        "judge_label": "A",
        "synthetic": True,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    items = load_human_labels(path)
    assert items[0].synthetic is True
    with pytest.warns(UserWarning, match="SYNTHETIC PLACEHOLDERS"):
        report = calibrate(items)
    assert report.synthetic is True


def test_load_human_labels_rejects_bad_label(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    row = {
        "id": "1",
        "question": "q",
        "answer_a": "a",
        "answer_b": "b",
        "human_label": "C",
        "judge_label": "A",
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="1"):
        load_human_labels(path)


def test_default_human_labels_file() -> None:
    items = load_human_labels()
    report = calibrate(items)
    assert report.n == 6
    assert report.percent_agreement == pytest.approx(200 / 3)
    assert report.cohen_kappa == pytest.approx(1 / 3)
    assert report.disagreements == ["c3", "c4"]


def test_pairwise_verdict_accepts_words() -> None:
    assert PairwiseVerdict.model_validate({"winner": "a"}).winner == "A"
    assert PairwiseVerdict.model_validate({"winner": "Answer B"}).winner == "B"
    with pytest.raises(ValueError):
        PairwiseVerdict.model_validate({"winner": "C"})


def test_default_pairwise_prompt_has_placeholders() -> None:
    text = Path("prompts/judge_pairwise.txt").read_text(encoding="utf-8")
    for placeholder in ("{{question}}", "{{answer_a}}", "{{answer_b}}"):
        assert placeholder in text


def test_position_bias_consistent_and_inconsistent_orders(tmp_path: Path) -> None:
    prompt = tmp_path / "pairwise.txt"
    prompt.write_text("A={{answer_a}} B={{answer_b}}", encoding="utf-8")
    items = _items()

    # Item 1: same answer wins in both orders. Item 2: always A (biased).
    judge = PairwiseJudge(
        FakeClient(
            [
                '{"winner": "A"}',
                '{"winner": "B"}',
                '{"winner": "A"}',
                '{"winner": "A"}',
            ]
        ),
        prompt_path=prompt,
    )

    result = check_position_bias(items, judge)

    assert result.n == 2
    assert result.order_consistent_rate == pytest.approx(0.5)
    assert result.position_bias_rate == pytest.approx(0.5)
    # 3 of 4 calls picked the answer in position A.
    assert result.first_position_win_rate == pytest.approx(0.75)
    assert result.comparisons[0]["consistent"] is True
    assert result.comparisons[1]["consistent"] is False


def test_position_bias_needs_items(tmp_path: Path) -> None:
    prompt = tmp_path / "pairwise.txt"
    prompt.write_text("A={{answer_a}} B={{answer_b}}", encoding="utf-8")
    judge = PairwiseJudge(FakeClient([]), prompt_path=prompt)
    with pytest.raises(ValueError, match="At least one item"):
        check_position_bias([], judge)


def test_verbosity_bias_and_equal_length_pairs(tmp_path: Path) -> None:
    prompt = tmp_path / "pairwise.txt"
    prompt.write_text("A={{answer_a}} B={{answer_b}}", encoding="utf-8")
    items = [
        LabelItem(
            id="same",
            question="q1",
            answer_a="one two",
            answer_b="three four",
            human_label="A",
            judge_label="A",
        ),
        LabelItem(
            id="longer-b",
            question="q2",
            answer_a="short",
            answer_b="one two three four",
            human_label="B",
            judge_label="B",
        ),
        LabelItem(
            id="longer-a",
            question="q3",
            answer_a="one two three four",
            answer_b="short",
            human_label="A",
            judge_label="A",
        ),
    ]
    judge = PairwiseJudge(
        FakeClient(
            [
                '{"winner": "A"}',
                '{"winner": "B"}',
                '{"winner": "B"}',
            ]
        ),
        prompt_path=prompt,
    )

    result = check_verbosity_bias(items, judge)

    assert result.n == 3
    assert result.n_comparable == 2
    assert result.longer_win_rate == pytest.approx(0.5)
    assert result.comparisons[0]["longer_won"] is None
    assert result.comparisons[1]["longer_won"] is True
    assert result.comparisons[2]["longer_won"] is False


def test_verbosity_bias_needs_items(tmp_path: Path) -> None:
    prompt = tmp_path / "pairwise.txt"
    prompt.write_text("A={{answer_a}} B={{answer_b}}", encoding="utf-8")
    judge = PairwiseJudge(FakeClient([]), prompt_path=prompt)
    with pytest.raises(ValueError, match="At least one item"):
        check_verbosity_bias([], judge)
