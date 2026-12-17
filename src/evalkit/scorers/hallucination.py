"""Hallucination scorer: extract claims, then check each claim against context."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, field_validator

from evalkit.config import (
    Settings,
    build_judge_client,
    check_judge_models,
    enforce_judge_independence,
)
from evalkit.schemas import PromptTemplate
from evalkit.scorers.accuracy import normalize_text
from evalkit.scorers.base import Score, Scorer
from evalkit.scorers.judge import complete_json, extract_json_dict

_DEFAULT_CLAIM_PROMPT = Path("prompts/extract_claims.txt")
_DEFAULT_VERIFY_PROMPT = Path("prompts/verify_claim.txt")

_ABSTENTION_PHRASES = (
    "not mentioned",
    "not in the text",
    "not in the passage",
    "not stated",
    "not provided",
    "not given",
    "does not mention",
    "does not say",
    "does not include",
    "do not mention",
    "no information",
    "not enough information",
    "cannot be answered",
    "unanswerable",
    "no mention",
    "answer is not in",
    "not found in the text",
)
_NORMALIZED_ABSTENTION_PHRASES = tuple(
    normalize_text(phrase) for phrase in _ABSTENTION_PHRASES
)

ClaimLabel = Literal["supported", "contradicted", "not_mentioned"]

_LABEL_MAP = {
    "supported": "supported",
    "supported by context": "supported",
    "contradicted": "contradicted",
    "contradicted by context": "contradicted",
    "not mentioned": "not_mentioned",
    "notmentioned": "not_mentioned",
    "not mentioned in context": "not_mentioned",
    "unknown": "not_mentioned",
}


class ClaimList(BaseModel):
    """Structured reply from the claim extraction prompt."""

    claims: list[str]


class ClaimJudgement(BaseModel):
    """Structured reply from the claim verification prompt."""

    claim: str = ""
    label: ClaimLabel
    reasoning: str = ""

    @field_validator("label", mode="before")
    @classmethod
    def _normalize_label(cls, value: Any) -> str:
        """Accept small label variants such as 'not mentioned'."""
        if isinstance(value, str):
            cleaned = " ".join(
                value.strip().lower().replace("-", " ").replace("_", " ").split()
            )
            if cleaned in _LABEL_MAP:
                return _LABEL_MAP[cleaned]
        raise ValueError(f"Invalid claim label: {value!r}")


def is_abstention(answer: str, phrases: Sequence[str] | None = None) -> bool:
    """Return True when the answer says the information is not in the text."""
    normalized_answer = f" {normalize_text(answer)} "
    if phrases is None:
        candidates = _NORMALIZED_ABSTENTION_PHRASES
    else:
        candidates = tuple(normalize_text(phrase) for phrase in phrases)
    return any(f" {phrase} " in normalized_answer for phrase in candidates)


@dataclass(frozen=True)
class HallucinationSummary:
    """Aggregate hallucination numbers over many answers."""

    supported_fraction: float
    abstention_rate: float
    total_claims: int
    unanswerable_count: int


def summarize_hallucination(
    scores: Sequence[Score],
    unanswerable: Sequence[bool],
) -> HallucinationSummary:
    """Summarize supported claim fraction and abstention rate on unanswerable items."""
    if len(scores) != len(unanswerable):
        raise ValueError("scores and unanswerable must have the same length.")

    total_claims = 0
    total_supported = 0
    unanswerable_count = 0
    abstained_unanswerable = 0
    for score, is_unanswerable in zip(scores, unanswerable):
        supported = int(score.details.get("supported", 0))
        contradicted = int(score.details.get("contradicted", 0))
        not_mentioned = int(score.details.get("not_mentioned", 0))
        total_claims += supported + contradicted + not_mentioned
        total_supported += supported
        if is_unanswerable:
            unanswerable_count += 1
            if score.details.get("abstention"):
                abstained_unanswerable += 1

    supported_fraction = (
        total_supported / total_claims if total_claims else 0.0
    )
    abstention_rate = (
        abstained_unanswerable / unanswerable_count if unanswerable_count else 0.0
    )
    return HallucinationSummary(
        supported_fraction=supported_fraction,
        abstention_rate=abstention_rate,
        total_claims=total_claims,
        unanswerable_count=unanswerable_count,
    )


class HallucinationScorer(Scorer):
    """Score an answer's claims against a context passage.

    1. Extract atomic claims from the model answer.
    2. Judge each claim as supported, contradicted, or not_mentioned.

    The score is the fraction of supported claims. Details also hold the
    claim judgements, counts, and an abstention flag.

    Pass the context passage as ``reference`` or as the ``context`` keyword.
    """

    name = "hallucination"

    def __init__(
        self,
        client: Any | None = None,
        *,
        claim_prompt_path: str | Path = _DEFAULT_CLAIM_PROMPT,
        verify_prompt_path: str | Path = _DEFAULT_VERIFY_PROMPT,
        abstention_phrases: Sequence[str] | None = None,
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
                raise ValueError("HallucinationScorer needs a client.")
        elif settings is not None and subject_model is not None:
            self.judge_same_as_subject = enforce_judge_independence(
                settings, subject_model
            )
        elif subject_model is not None and judge_model is not None:
            self.judge_same_as_subject = check_judge_models(
                subject_model, judge_model, allow_same_judge=allow_same_judge
            )
        self.client = client
        self.claim_prompt_path = Path(claim_prompt_path)
        self.verify_prompt_path = Path(verify_prompt_path)
        self.abstention_phrases = abstention_phrases
        self.max_json_retries = max_json_retries
        self._claim_prompt: PromptTemplate | None = None
        self._verify_prompt: PromptTemplate | None = None

    def score(
        self,
        output: str,
        reference: str | None = None,
        *,
        input: str | None = None,
        context: str | None = None,
    ) -> Score:
        """Score an answer against a context passage."""
        passage = context if context is not None else reference
        if passage is None or not passage.strip():
            raise ValueError("Hallucination scoring needs a context passage.")

        claims = self.extract_claims(output)
        judgements = [self.verify_claim(claim, passage) for claim in claims]
        counts: Counter[str] = Counter(j.label for j in judgements)

        claim_count = len(judgements)
        supported_fraction = counts["supported"] / claim_count if claim_count else 0.0
        abstention = is_abstention(output, self.abstention_phrases)

        return Score(
            scorer=self.name,
            score=supported_fraction,
            details={
                "claims": [j.model_dump() for j in judgements],
                "supported": counts["supported"],
                "contradicted": counts["contradicted"],
                "not_mentioned": counts["not_mentioned"],
                "claim_count": claim_count,
                "supported_fraction": supported_fraction,
                "abstention": abstention,
            },
        )

    def extract_claims(self, answer: str) -> list[str]:
        """Use the model to split an answer into atomic factual claims."""
        if not answer.strip():
            return []
        if self._claim_prompt is None:
            self._claim_prompt = PromptTemplate.from_file(self.claim_prompt_path)
        prompt = self._claim_prompt.render(answer=answer)
        parsed: ClaimList = complete_json(
            self.client,
            prompt,
            lambda text: ClaimList.model_validate(extract_json_dict(text)),
            max_retries=self.max_json_retries,
            label="Claim extraction",
        )
        return [claim.strip() for claim in parsed.claims if claim.strip()]

    def verify_claim(self, claim: str, context: str) -> ClaimJudgement:
        """Use the model to judge one claim against the context passage."""
        if self._verify_prompt is None:
            self._verify_prompt = PromptTemplate.from_file(self.verify_prompt_path)
        prompt = self._verify_prompt.render(context=context, claim=claim)
        judgement: ClaimJudgement = complete_json(
            self.client,
            prompt,
            lambda text: ClaimJudgement.model_validate(
                {**extract_json_dict(text), "claim": claim}
            ),
            max_retries=self.max_json_retries,
            label="Claim verification",
        )
        return judgement
