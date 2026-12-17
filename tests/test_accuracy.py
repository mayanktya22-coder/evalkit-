"""Tests for accuracy scorers: normalization, token F1, and judge parsing."""

from pathlib import Path

import pytest

from evalkit.clients.client import Completion
from evalkit.scorers.accuracy import (
    AccuracyScorer,
    normalize_text,
    normalized_exact_match,
    parse_judge_response,
    token_f1,
)


def test_normalize_text_lowercases_and_removes_punctuation() -> None:
    assert normalize_text("  Paris, France!  ") == "paris france"
    assert normalize_text("Hello\nWorld?") == "hello world"


def test_normalize_text_removes_articles() -> None:
    assert normalize_text("The Eiffel Tower is a landmark in an old city.") == (
        "eiffel tower is landmark in old city"
    )
    # Articles inside words must stay.
    assert normalize_text("theatre theme another") == "theatre theme another"


def test_normalize_text_handles_unicode_punctuation() -> None:
    assert normalize_text("Caf\u00e9 \u2014 \u201cParis\u201d") == "caf\u00e9 paris"


def test_normalized_exact_match() -> None:
    assert normalized_exact_match("The Eiffel Tower.", "eiffel tower") == 1.0
    assert normalized_exact_match("Paris, France", "Paris") == 0.0
    assert normalized_exact_match("", "a") == 1.0


def test_token_f1_identical_is_one() -> None:
    assert token_f1("The capital of France is Paris.", "capital of France is Paris") == 1.0


def test_token_f1_partial_overlap() -> None:
    # pred tokens: [capital, of, france, is, paris] (5)
    # ref tokens:  [paris, is, capital, of, france] (5) -> 5 shared -> 1.0
    assert token_f1("Paris is the capital of France", "The capital of France is Paris") == 1.0

    # pred tokens: [paris] (1); ref tokens: [paris, france] (2)
    # precision 1/1, recall 1/2 -> F1 = 0.666...
    assert token_f1("Paris", "Paris, France") == pytest.approx(2 / 3)

    # Repeated tokens use multiset overlap:
    # pred: [cat, cat] (2); ref: [cat, dog] (2); shared = 1
    # precision 1/2, recall 1/2 -> F1 = 0.5
    assert token_f1("cat cat", "cat dog") == pytest.approx(0.5)


def test_token_f1_no_overlap_and_empty() -> None:
    assert token_f1("lion", "tiger") == 0.0
    assert token_f1("", "Paris") == 0.0
    assert token_f1("", "the") == 1.0


def test_exact_match_and_f1_scorer_modes() -> None:
    scorer = AccuracyScorer("exact_match")
    result = scorer.score("The Paris!", reference="PARIS")
    assert result.score == 1.0
    assert result.scorer == "accuracy"

    f1_scorer = AccuracyScorer("f1")
    assert f1_scorer.score("Paris", reference="Paris, France").score == pytest.approx(2 / 3)


def test_accuracy_scorer_rejects_bad_mode_and_missing_reference() -> None:
    with pytest.raises(ValueError, match="Unknown accuracy mode"):
        AccuracyScorer("bleu")
    with pytest.raises(ValueError, match="needs a client"):
        AccuracyScorer("judge")
    with pytest.raises(ValueError, match="needs a reference"):
        AccuracyScorer("f1").score("Paris")


def test_parse_judge_response_accepts_fences_and_words() -> None:
    verdict = parse_judge_response('```json\n{"verdict": "yes", "reasoning": "ok"}\n```')
    assert verdict.verdict is True
    assert verdict.reasoning == "ok"

    verdict = parse_judge_response('Result: {"verdict": false, "reasoning": "wrong"}')
    assert verdict.verdict is False

    with pytest.raises(ValueError):
        parse_judge_response("not json at all")


class FakeJudgeClient:
    """Return a fixed list of replies, one per complete() call."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> Completion:
        self.prompts.append(prompt)
        return Completion(text=self.replies.pop(0), model="fake-judge")


def _judge_prompt(tmp_path: Path) -> Path:
    path = tmp_path / "judge.txt"
    path.write_text("Q={{question}}\nR={{reference}}\nC={{candidate}}", encoding="utf-8")
    return path


def test_judge_returns_structured_verdict(tmp_path: Path) -> None:
    client = FakeJudgeClient(['{"verdict": true, "reasoning": "matches"}'])
    scorer = AccuracyScorer("judge", client=client, prompt_path=_judge_prompt(tmp_path))

    result = scorer.score("Paris", reference="Paris", input="Capital of France?")

    assert result.score == 1.0
    assert result.details["verdict"] is True
    assert result.details["reasoning"] == "matches"
    assert "C=Paris" in client.prompts[0]


def test_judge_retries_once_on_invalid_json(tmp_path: Path) -> None:
    client = FakeJudgeClient(
        ["sorry, I cannot", '{"verdict": false, "reasoning": "wrong city"}']
    )
    scorer = AccuracyScorer("judge", client=client, prompt_path=_judge_prompt(tmp_path))

    result = scorer.score("Lyon", reference="Paris")

    assert len(client.prompts) == 2
    assert client.prompts[1] != client.prompts[0]
    assert result.score == 0.0
    assert result.details["reasoning"] == "wrong city"


def test_judge_fails_after_one_retry(tmp_path: Path) -> None:
    client = FakeJudgeClient(["bad", "still bad"])
    scorer = AccuracyScorer("judge", client=client, prompt_path=_judge_prompt(tmp_path))

    with pytest.raises(ValueError, match="after 2 attempt"):
        scorer.score("Lyon", reference="Paris")
    assert len(client.prompts) == 2
