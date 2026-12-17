"""Calibration of judge labels against human labels and judge bias checks."""

from __future__ import annotations

import json
import warnings
from collections import Counter
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evalkit.config import (
    Settings,
    build_judge_client,
    check_judge_models,
    enforce_judge_independence,
)
from evalkit.schemas import PromptTemplate
from evalkit.scorers.judge import complete_json, extract_json_dict

_DEFAULT_LABELS_PATH = Path("data/human_labels.jsonl")
_DEFAULT_PAIRWISE_PROMPT = Path("prompts/judge_pairwise.txt")
SYNTHETIC_LABELS_WARNING = (
    "WARNING: These human labels are SYNTHETIC PLACEHOLDERS, not real labels. "
    "Do not treat the agreement and kappa numbers as real judge reliability."
)
_WINNER_MAP = {
    "a": "A",
    "answer_a": "A",
    "answer a": "A",
    "answer-a": "A",
    "first": "A",
    "b": "B",
    "answer_b": "B",
    "answer b": "B",
    "answer-b": "B",
    "second": "B",
}


def _normalize_label(value: Hashable) -> str:
    """Turn a bool or string label into one comparable key."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip().lower()


def _validate_pairs(
    human_labels: Sequence[Hashable], judge_labels: Sequence[Hashable]
) -> tuple[list[str], list[str]]:
    """Check that two label lists are non-empty and aligned."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have the same length.")
    if not human_labels:
        raise ValueError("At least one label pair is needed.")
    return (
        [_normalize_label(label) for label in human_labels],
        [_normalize_label(label) for label in judge_labels],
    )


def percent_agreement(
    human_labels: Sequence[Hashable], judge_labels: Sequence[Hashable]
) -> float:
    """Return the percent of items where human and judge labels match (0 to 100)."""
    human, judge = _validate_pairs(human_labels, judge_labels)
    matches = sum(1 for h, j in zip(human, judge) if h == j)
    return 100.0 * matches / len(human)


def cohen_kappa(
    human_labels: Sequence[Hashable], judge_labels: Sequence[Hashable]
) -> float:
    """Return Cohen's kappa between human labels and judge labels.

    Kappa is (observed agreement - chance agreement) / (1 - chance
    agreement). When chance agreement is 1, both raters use only the same
    single label, so the result is 1.0 for perfect agreement and 0.0
    otherwise.
    """
    human, judge = _validate_pairs(human_labels, judge_labels)
    total = len(human)
    human_counts = Counter(human)
    judge_counts = Counter(judge)
    categories = set(human_counts) | set(judge_counts)

    observed = sum(1 for h, j in zip(human, judge) if h == j) / total
    expected = sum(
        (human_counts[category] / total) * (judge_counts[category] / total)
        for category in categories
    )
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


class LabelItem(BaseModel):
    """One pairwise comparison with a human label and a judge label."""

    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    answer_a: str
    answer_b: str
    human_label: str
    judge_label: str
    synthetic: bool = False

    @field_validator("human_label", "judge_label", mode="before")
    @classmethod
    def _normalize_preference(cls, value: Any) -> str:
        """Require the label to name answer A or answer B."""
        if isinstance(value, str):
            key = " ".join(value.strip().lower().split())
            if key in _WINNER_MAP:
                return _WINNER_MAP[key]
        raise ValueError(f"Label must be 'A' or 'B', got {value!r}.")


def load_human_labels(
    path: str | Path = _DEFAULT_LABELS_PATH,
) -> list[LabelItem]:
    """Load human labels from a JSONL file, one labelled pair per line."""
    file_path = Path(path)
    items: list[LabelItem] = []
    for line_number, raw_line in enumerate(
        file_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            items.append(LabelItem.model_validate(json.loads(line)))
        except Exception as exc:  # noqa: BLE001 - add the line number
            raise ValueError(f"{file_path}:{line_number}: {exc}") from exc
    return items


class CalibrationReport(BaseModel):
    """Agreement between human labels and judge labels."""

    n: int
    percent_agreement: float
    cohen_kappa: float
    disagreements: list[str] = Field(default_factory=list)
    synthetic: bool = False


def calibrate(items: Sequence[LabelItem]) -> CalibrationReport:
    """Compute percent agreement and Cohen's kappa for labelled items.

    Warning: emits a UserWarning when any item is marked synthetic.
    """
    if not items:
        raise ValueError("At least one labelled item is needed.")
    synthetic = any(item.synthetic for item in items)
    if synthetic:
        warnings.warn(SYNTHETIC_LABELS_WARNING, UserWarning, stacklevel=2)
    human = [item.human_label for item in items]
    judge = [item.judge_label for item in items]
    return CalibrationReport(
        n=len(items),
        percent_agreement=percent_agreement(human, judge),
        cohen_kappa=cohen_kappa(human, judge),
        disagreements=[
            item.id for item in items if item.human_label != item.judge_label
        ],
        synthetic=synthetic,
    )


class PairwiseVerdict(BaseModel):
    """Structured reply from the pairwise judge prompt."""

    winner: str
    reasoning: str = ""

    @field_validator("winner", mode="before")
    @classmethod
    def _coerce_winner(cls, value: Any) -> str:
        """Accept A or B, with a few common wordings."""
        if isinstance(value, str):
            key = " ".join(value.strip().lower().split())
            if key in _WINNER_MAP:
                return _WINNER_MAP[key]
        raise ValueError(f"Invalid pairwise winner: {value!r}")


class PairwiseJudge:
    """Ask a judge model to pick the better of two answers."""

    def __init__(
        self,
        client: Any | None = None,
        *,
        prompt_path: str | Path = _DEFAULT_PAIRWISE_PROMPT,
        max_json_retries: int = 1,
        settings: Settings | None = None,
        subject_model: str | None = None,
        judge_model: str | None = None,
        allow_same_judge: bool = False,
    ) -> None:
        self.judge_same_as_subject = False
        if client is None:
            if settings is not None and subject_model is not None:
                client, self.judge_same_as_subject = build_judge_client(
                    settings, subject_model
                )
            else:
                raise ValueError("PairwiseJudge needs a client.")
        elif settings is not None and subject_model is not None:
            self.judge_same_as_subject = enforce_judge_independence(
                settings, subject_model
            )
        elif subject_model is not None and judge_model is not None:
            self.judge_same_as_subject = check_judge_models(
                subject_model, judge_model, allow_same_judge=allow_same_judge
            )
        self.client = client
        self.prompt_path = Path(prompt_path)
        self.max_json_retries = max_json_retries
        self._template: PromptTemplate | None = None

    def compare(self, question: str, answer_a: str, answer_b: str) -> PairwiseVerdict:
        """Return which answer (A or B) the judge prefers."""
        prompt = self._prompt().render(
            question=question, answer_a=answer_a, answer_b=answer_b
        )
        verdict: PairwiseVerdict = complete_json(
            self.client,
            prompt,
            lambda text: PairwiseVerdict.model_validate(extract_json_dict(text)),
            max_retries=self.max_json_retries,
            label="Pairwise judge",
        )
        return verdict

    def _prompt(self) -> PromptTemplate:
        if self._template is None:
            self._template = PromptTemplate.from_file(self.prompt_path)
        return self._template


class PositionBiasResult(BaseModel):
    """How often the judge changes its pick when the answer order swaps."""

    n: int
    first_position_win_rate: float
    order_consistent_rate: float
    position_bias_rate: float
    comparisons: list[dict[str, Any]]


def check_position_bias(
    items: Sequence[LabelItem], judge: PairwiseJudge
) -> PositionBiasResult:
    """Swap A/B order for each pair and measure position bias.

    An item is order-consistent when the same answer wins in both orders.
    ``position_bias_rate`` is the fraction of items where the winner
    follows the position (A in both orders, or B in both orders).
    ``first_position_win_rate`` is the share of calls that pick the
    answer shown in position A.
    """
    if not items:
        raise ValueError("At least one item is needed for the position bias check.")

    comparisons: list[dict[str, Any]] = []
    first_position_wins = 0
    consistent_count = 0
    for item in items:
        forward = judge.compare(item.question, item.answer_a, item.answer_b)
        swapped = judge.compare(item.question, item.answer_b, item.answer_a)
        forward_winner = "A" if forward.winner == "A" else "B"
        swapped_winner = "B" if swapped.winner == "A" else "A"
        consistent = forward_winner == swapped_winner
        if consistent:
            consistent_count += 1
        if forward.winner == "A":
            first_position_wins += 1
        if swapped.winner == "A":
            first_position_wins += 1
        comparisons.append(
            {
                "id": item.id,
                "forward_winner": forward_winner,
                "swapped_winner": swapped_winner,
                "consistent": consistent,
            }
        )

    count = len(items)
    order_consistent_rate = consistent_count / count
    return PositionBiasResult(
        n=count,
        first_position_win_rate=first_position_wins / (2 * count),
        order_consistent_rate=order_consistent_rate,
        position_bias_rate=1.0 - order_consistent_rate,
        comparisons=comparisons,
    )


class VerbosityBiasResult(BaseModel):
    """How often the judge picks the answer with more words."""

    n: int
    n_comparable: int
    longer_win_rate: float
    comparisons: list[dict[str, Any]]


def check_verbosity_bias(
    items: Sequence[LabelItem], judge: PairwiseJudge
) -> VerbosityBiasResult:
    """Compare judge picks with answer word counts.

    Answer length is the number of whitespace-separated words. Pairs with
    equal length are skipped in ``longer_win_rate``. The rate is 0.0 when
    no pair has different lengths.
    """
    if not items:
        raise ValueError("At least one item is needed for the verbosity bias check.")

    comparisons: list[dict[str, Any]] = []
    comparable = 0
    longer_wins = 0
    for item in items:
        verdict = judge.compare(item.question, item.answer_a, item.answer_b)
        words_a = len(item.answer_a.split())
        words_b = len(item.answer_b.split())
        longer = None
        if words_a != words_b:
            longer = "A" if words_a > words_b else "B"
        longer_won = None if longer is None else verdict.winner == longer
        if longer_won is not None:
            comparable += 1
            if longer_won:
                longer_wins += 1
        comparisons.append(
            {
                "id": item.id,
                "winner": verdict.winner,
                "words_a": words_a,
                "words_b": words_b,
                "longer": longer,
                "longer_won": longer_won,
            }
        )

    rate = longer_wins / comparable if comparable else 0.0
    return VerbosityBiasResult(
        n=len(items),
        n_comparable=comparable,
        longer_win_rate=rate,
        comparisons=comparisons,
    )
