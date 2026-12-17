"""Accuracy scorers: normalized exact match, token F1, and LLM judge."""

from __future__ import annotations

import string
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from evalkit.config import (
    Settings,
    build_judge_client,
    check_judge_models,
    enforce_judge_independence,
)
from evalkit.schemas import PromptTemplate
from evalkit.scorers.base import Score, Scorer
from evalkit.scorers.judge import (  # noqa: F401 - JudgeVerdict is re-exported
    JudgeClient,
    JudgeVerdict,
    parse_judge_response,
)

_ARTICLES = frozenset({"a", "an", "the"})
_DEFAULT_JUDGE_PROMPT = Path("prompts/judge_accuracy.txt")
_ACCURACY_RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON. "
    'Reply again with only one valid JSON object with keys "verdict" and "reasoning".'
)


def normalize_text(text: str) -> str:
    """Normalize text for exact match: lowercase, no punctuation, no articles."""
    lowered = text.lower()
    no_punct = "".join(
        ch
        for ch in lowered
        if ch not in string.punctuation
        and not unicodedata.category(ch).startswith("P")
    )
    words = [word for word in no_punct.split() if word not in _ARTICLES]
    return " ".join(words)


def normalized_exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 when normalized prediction equals normalized reference, else 0.0."""
    return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Return token-level F1 between normalized prediction and reference."""
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    overlap = Counter(pred_tokens) & Counter(ref_tokens)
    shared = sum(overlap.values())
    if shared == 0:
        return 0.0

    precision = shared / len(pred_tokens)
    recall = shared / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


class AccuracyScorer(Scorer):
    """Score accuracy with exact match, token F1, or an LLM judge.

    Modes:
    - "exact_match": normalized exact match, scored 0.0 or 1.0.
    - "f1": token-level F1, scored from 0.0 to 1.0.
    - "judge": ask a judge model for JSON {verdict, reasoning}, scored 0.0 or 1.0.
    """

    name = "accuracy"
    modes = ("exact_match", "f1", "judge")

    def __init__(
        self,
        mode: str = "exact_match",
        *,
        client: Any | None = None,
        prompt_path: str | Path = _DEFAULT_JUDGE_PROMPT,
        max_json_retries: int = 1,
        settings: Settings | None = None,
        subject_model: str | None = None,
        judge_model: str | None = None,
        allow_same_judge: bool = False,
    ) -> None:
        if mode not in self.modes:
            raise ValueError(
                f"Unknown accuracy mode: {mode!r}. Use one of {self.modes}."
            )
        self.judge_same_as_subject = False
        if mode == "judge" and client is None:
            if settings is not None and subject_model is not None:
                client, self.judge_same_as_subject = build_judge_client(
                    settings, subject_model
                )
            else:
                raise ValueError("Judge mode needs a client.")
        elif mode == "judge":
            if settings is not None and subject_model is not None:
                self.judge_same_as_subject = enforce_judge_independence(
                    settings, subject_model
                )
            elif subject_model is not None and judge_model is not None:
                self.judge_same_as_subject = check_judge_models(
                    subject_model, judge_model, allow_same_judge=allow_same_judge
                )
        self.mode = mode
        self.client = client
        self.prompt_path = Path(prompt_path)
        self.max_json_retries = max_json_retries
        self._prompt: PromptTemplate | None = None

    def score(
        self,
        output: str,
        reference: str | None = None,
        *,
        input: str | None = None,
    ) -> Score:
        """Score one output against a reference answer."""
        if reference is None:
            raise ValueError("Accuracy scoring needs a reference answer.")

        if self.mode == "exact_match":
            value = normalized_exact_match(output, reference)
            return Score(
                scorer=self.name,
                score=value,
                details={"mode": self.mode},
            )
        if self.mode == "f1":
            value = token_f1(output, reference)
            return Score(
                scorer=self.name,
                score=value,
                details={"mode": self.mode},
            )
        return self._judge(output, reference, input or "")

    def _judge(self, output: str, reference: str, question: str) -> Score:
        """Call the judge model and retry once when the JSON reply is invalid."""
        if self._prompt is None:
            self._prompt = PromptTemplate.from_file(self.prompt_path)
        base_prompt = self._prompt.render(
            question=question,
            reference=reference,
            candidate=output,
        )
        judge = JudgeClient(
            self.client,
            max_json_retries=self.max_json_retries,
            retry_suffix=_ACCURACY_RETRY_SUFFIX,
            label="Judge",
        )
        verdict = judge.complete_json(base_prompt, parse_judge_response)
        return Score(
            scorer=self.name,
            score=1.0 if verdict.verdict else 0.0,
            details={
                "mode": self.mode,
                "verdict": verdict.verdict,
                "reasoning": verdict.reasoning,
            },
        )
