"""Scorers: accuracy, hallucination, and consistency."""

from evalkit.scorers.accuracy import (
    AccuracyScorer,
    JudgeVerdict,
    normalize_text,
    normalized_exact_match,
    parse_judge_response,
    token_f1,
)
from evalkit.scorers.base import Score, Scorer
from evalkit.scorers.consistency import (
    ConsistencyScorer,
    ParaphraseList,
    SameAnswerVerdict,
    SentenceTransformerEmbedder,
    cosine_similarity,
    pairwise_agreement,
)
from evalkit.scorers.hallucination import (
    ClaimJudgement,
    ClaimList,
    HallucinationScorer,
    HallucinationSummary,
    is_abstention,
    summarize_hallucination,
)

__all__ = [
    "AccuracyScorer",
    "ClaimJudgement",
    "ClaimList",
    "ConsistencyScorer",
    "HallucinationScorer",
    "HallucinationSummary",
    "JudgeVerdict",
    "ParaphraseList",
    "SameAnswerVerdict",
    "Score",
    "Scorer",
    "SentenceTransformerEmbedder",
    "cosine_similarity",
    "is_abstention",
    "normalize_text",
    "normalized_exact_match",
    "pairwise_agreement",
    "parse_judge_response",
    "summarize_hallucination",
    "token_f1",
]
