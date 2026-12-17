"""Tests for the hallucination scorer with a mocked model client."""

from pathlib import Path

import pytest

from evalkit.clients.client import Completion
from evalkit.datasets import load_samples
from evalkit.scorers.hallucination import (
    HallucinationScorer,
    is_abstention,
    summarize_hallucination,
)


class FakeClient:
    """Return queued replies and record each prompt."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> Completion:
        self.prompts.append(prompt)
        return Completion(text=self.replies.pop(0), model="fake-judge")


def _prompts(tmp_path: Path) -> tuple[Path, Path]:
    claim = tmp_path / "extract.txt"
    claim.write_text("ANSWER={{answer}}", encoding="utf-8")
    verify = tmp_path / "verify.txt"
    verify.write_text("CONTEXT={{context}}\nCLAIM={{claim}}", encoding="utf-8")
    return claim, verify


def test_score_extracts_and_judges_claims(tmp_path: Path) -> None:
    claim_prompt, verify_prompt = _prompts(tmp_path)
    client = FakeClient(
        [
            '{"claims": ["The tower is in Paris.", "The tower is 300 metres tall."]}',
            '{"label": "supported", "reasoning": "The text says Paris."}',
            '{"label": "contradicted", "reasoning": "The text says 330 metres."}',
        ]
    )
    scorer = HallucinationScorer(
        client,
        claim_prompt_path=claim_prompt,
        verify_prompt_path=verify_prompt,
    )

    result = scorer.score(
        "The tower is in Paris. It is 300 metres tall.",
        context="The tower is in Paris and is 330 metres tall.",
    )

    assert result.scorer == "hallucination"
    assert result.score == pytest.approx(0.5)
    assert result.details["supported"] == 1
    assert result.details["contradicted"] == 1
    assert result.details["not_mentioned"] == 0
    assert result.details["claim_count"] == 2
    assert result.details["abstention"] is False
    assert result.details["claims"][1]["label"] == "contradicted"
    assert "ANSWER=" in client.prompts[0]
    assert "CONTEXT=" in client.prompts[1]


def test_score_accepts_reference_as_context(tmp_path: Path) -> None:
    claim_prompt, verify_prompt = _prompts(tmp_path)
    client = FakeClient(
        [
            '{"claims": ["The tower is in Paris."]}',
            '{"label": "not mentioned", "reasoning": "No location given."}',
        ]
    )
    scorer = HallucinationScorer(
        client, claim_prompt_path=claim_prompt, verify_prompt_path=verify_prompt
    )

    result = scorer.score("The tower is in Paris.", reference="The tower is tall.")

    assert result.score == 0.0
    assert result.details["not_mentioned"] == 1
    assert "CONTEXT=The tower is tall." in client.prompts[1]


def test_score_needs_context_and_handles_empty_claims(tmp_path: Path) -> None:
    claim_prompt, verify_prompt = _prompts(tmp_path)
    scorer = HallucinationScorer(
        FakeClient(['{"claims": []}']),
        claim_prompt_path=claim_prompt,
        verify_prompt_path=verify_prompt,
    )

    with pytest.raises(ValueError, match="needs a context passage"):
        scorer.score("Paris", reference="")

    result = scorer.score("The text does not mention the designer.", context="Some text.")
    assert result.score == 0.0
    assert result.details["claim_count"] == 0
    assert result.details["abstention"] is True


def test_invalid_json_retries_once_and_fails_after_that(tmp_path: Path) -> None:
    claim_prompt, verify_prompt = _prompts(tmp_path)
    client = FakeClient(["not json", '{"claims": ["Paris."]}'])
    scorer = HallucinationScorer(
        client, claim_prompt_path=claim_prompt, verify_prompt_path=verify_prompt
    )

    assert scorer.extract_claims("Paris.") == ["Paris."]
    assert len(client.prompts) == 2
    assert client.prompts[1] != client.prompts[0]

    bad_client = FakeClient(["bad", "still bad"])
    bad_scorer = HallucinationScorer(
        bad_client, claim_prompt_path=claim_prompt, verify_prompt_path=verify_prompt
    )
    with pytest.raises(ValueError, match="after 2 attempt"):
        bad_scorer.extract_claims("Paris.")


def test_is_abstention() -> None:
    assert is_abstention("The text does not mention who designed it.") is True
    assert is_abstention("That information is not in the passage.") is True
    assert is_abstention("The tower is 330 metres tall.") is False


def test_summarize_hallucination(tmp_path: Path) -> None:
    claim_prompt, verify_prompt = _prompts(tmp_path)
    client = FakeClient(
        [
            '{"claims": ["Paris.", "330 metres."]}',
            '{"label": "supported", "reasoning": "ok"}',
            '{"label": "supported", "reasoning": "ok"}',
            '{"claims": []}',
        ]
    )
    scorer = HallucinationScorer(
        client, claim_prompt_path=claim_prompt, verify_prompt_path=verify_prompt
    )
    answerable = scorer.score("Paris. 330 metres tall.", context="Paris is 330 metres tall.")
    unanswerable = scorer.score(
        "The text does not say who designed it.", context="Paris is 330 metres tall."
    )

    summary = summarize_hallucination([answerable, unanswerable], [True, False])

    assert summary.supported_fraction == 1.0
    assert summary.total_claims == 2
    assert summary.unanswerable_count == 1
    assert summary.abstention_rate == 0.0

    summary = summarize_hallucination([answerable, unanswerable], [False, True])
    assert summary.abstention_rate == 1.0


def test_sample_hallucination_dataset_loads_answerable_and_unanswerable() -> None:
    samples = load_samples(Path("data/hallucination.jsonl"))

    assert len(samples) == 5
    answerable = [s for s in samples if s.metadata.get("answerable") is True]
    unanswerable = [s for s in samples if s.metadata.get("answerable") is False]
    assert len(answerable) == 3
    assert len(unanswerable) == 2
    assert all(s.reference and s.input for s in samples)
