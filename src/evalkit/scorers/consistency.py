"""Consistency scorers: repeated sampling and paraphrase robustness."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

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

_DEFAULT_ANSWER_PROMPT = Path("prompts/qa_direct.txt")
_DEFAULT_PARAPHRASE_PROMPT = Path("prompts/paraphrase_question.txt")
_DEFAULT_JUDGE_PROMPT = Path("prompts/judge_same_answer.txt")
_DEFAULT_EMBEDDER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_TRUE_STRINGS = frozenset({"true", "yes", "y", "same", "1"})
_FALSE_STRINGS = frozenset({"false", "no", "n", "different", "0"})


class ParaphraseList(BaseModel):
    """Structured reply from the paraphrase prompt."""

    paraphrases: list[str]


class SameAnswerVerdict(BaseModel):
    """Structured reply from the same/different judge prompt."""

    same: bool
    reasoning: str = ""

    @field_validator("same", mode="before")
    @classmethod
    def _coerce_same(cls, value: Any) -> bool:
        """Accept a boolean or a common yes/no or same/different word."""
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in _TRUE_STRINGS:
                return True
            if lowered in _FALSE_STRINGS:
                return False
        raise ValueError(f"Invalid same verdict: {value!r}")


class Embedder(Protocol):
    """Anything that turns texts into vectors."""

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one embedding vector per text."""


class SentenceTransformerEmbedder:
    """Local sentence-transformers embedder, loaded on first use."""

    def __init__(self, model_name: str = _DEFAULT_EMBEDDER_MODEL) -> None:
        self.model_name = model_name
        self._model: Any | None = None

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts with a local sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(value) for value in vector] for vector in vectors]


def cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    """Return cosine similarity between two vectors, or 0.0 for a zero vector."""
    if len(first) != len(second):
        raise ValueError("Vectors must have the same length.")
    dot = sum(a * b for a, b in zip(first, second))
    norm_first = sum(a * a for a in first) ** 0.5
    norm_second = sum(b * b for b in second) ** 0.5
    if norm_first == 0.0 or norm_second == 0.0:
        return 0.0
    return dot / (norm_first * norm_second)


def pairwise_agreement(answers: Sequence[str]) -> float:
    """Return the fraction of unordered answer pairs that match after normalization."""
    if not answers:
        raise ValueError("pairwise_agreement needs at least one answer.")
    if len(answers) == 1:
        return 1.0
    normalized = [normalize_text(answer) for answer in answers]
    agreeing = 0
    total = 0
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            total += 1
            if normalized[i] == normalized[j]:
                agreeing += 1
    return agreeing / total


class ConsistencyScorer(Scorer):
    """Score answer consistency in two ways.

    1. Self-consistency: ask the same question ``n`` times at a
       temperature above 0 and report the pairwise agreement rate.
    2. Paraphrase consistency: generate paraphrase questions, answer
       each paraphrase, and compare each answer with a baseline answer
       using embedding cosine similarity and a same/different judge.

    ``n``, ``n_paraphrases``, and ``temperature`` are configurable.
    ``client`` is the model under test and ``judge_client`` is the model
    for paraphrase generation and judging. ``embedder`` defaults to a
    local sentence-transformers model, loaded on first use.

    ``score(output, input=question)`` runs paraphrase consistency with
    ``output`` as the baseline answer.
    """

    name = "consistency"

    def __init__(
        self,
        client: Any,
        judge_client: Any | None = None,
        *,
        n: int = 3,
        n_paraphrases: int = 3,
        temperature: float = 0.7,
        embedding_threshold: float = 0.8,
        embedder: Embedder | None = None,
        embedder_model: str = _DEFAULT_EMBEDDER_MODEL,
        answer_prompt_path: str | Path = _DEFAULT_ANSWER_PROMPT,
        paraphrase_prompt_path: str | Path = _DEFAULT_PARAPHRASE_PROMPT,
        judge_prompt_path: str | Path = _DEFAULT_JUDGE_PROMPT,
        max_json_retries: int = 1,
        settings: Settings | None = None,
        subject_model: str | None = None,
        judge_model: str | None = None,
        allow_same_judge: bool = False,
    ) -> None:
        if n < 1:
            raise ValueError("n must be at least 1.")
        if n_paraphrases < 1:
            raise ValueError("n_paraphrases must be at least 1.")
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0.")
        if not 0.0 <= embedding_threshold <= 1.0:
            raise ValueError("embedding_threshold must be between 0 and 1.")
        self.client = client
        self.judge_client = judge_client
        self.judge_same_as_subject = False
        self._settings = settings
        self._subject_model = subject_model
        if judge_client is not None:
            if settings is not None and subject_model is not None:
                self.judge_same_as_subject = enforce_judge_independence(
                    settings, subject_model
                )
            elif subject_model is not None and judge_model is not None:
                self.judge_same_as_subject = check_judge_models(
                    subject_model, judge_model, allow_same_judge=allow_same_judge
                )
        elif settings is not None and subject_model is not None:
            self.judge_same_as_subject = enforce_judge_independence(
                settings, subject_model
            )
        self.n = n
        self.n_paraphrases = n_paraphrases
        self.temperature = temperature
        self.embedding_threshold = embedding_threshold
        self.embedder = embedder
        self.embedder_model = embedder_model
        self.answer_prompt_path = Path(answer_prompt_path)
        self.paraphrase_prompt_path = Path(paraphrase_prompt_path)
        self.judge_prompt_path = Path(judge_prompt_path)
        self.max_json_retries = max_json_retries
        self._answer_template: PromptTemplate | None = None
        self._paraphrase_template: PromptTemplate | None = None
        self._judge_template: PromptTemplate | None = None

    def score(
        self,
        output: str,
        reference: str | None = None,
        *,
        input: str | None = None,
    ) -> Score:
        """Score paraphrase consistency using output as the baseline answer."""
        if input is None or not input.strip():
            raise ValueError("Consistency scoring needs a question in input.")
        return self.paraphrase_consistency(input, output)

    def self_consistency(
        self,
        question: str,
        *,
        n: int | None = None,
        temperature: float | None = None,
    ) -> Score:
        """Ask one question n times at temperature > 0 and score agreement."""
        count = self.n if n is None else n
        temp = self.temperature if temperature is None else temperature
        if count < 1:
            raise ValueError("n must be at least 1.")
        if temp <= 0:
            raise ValueError("temperature must be greater than 0.")

        prompt = self._answer_prompt().render(input=question)
        answers: list[str] = []
        for index in range(count):
            completion = self.client.complete(
                prompt, params={"temperature": temp, "seed": index}
            )
            answers.append(completion.text)

        agreement = pairwise_agreement(answers)
        return Score(
            scorer=self.name,
            score=agreement,
            details={
                "mode": "self_consistency",
                "question": question,
                "n": count,
                "temperature": temp,
                "agreement_rate": agreement,
                "answers": answers,
            },
        )

    def paraphrase_consistency(
        self,
        question: str,
        output: str,
        *,
        n_paraphrases: int | None = None,
    ) -> Score:
        """Compare a baseline answer with answers to paraphrase questions."""
        paraphrases = self.generate_paraphrases(question, n_paraphrases)

        answers: list[str] = []
        answer_template = self._answer_prompt()
        for paraphrase in paraphrases:
            prompt = answer_template.render(input=paraphrase)
            completion = self.client.complete(prompt)
            answers.append(completion.text)

        vectors = self._embed([output, *answers])
        base_vector = vectors[0]

        comparisons: list[dict[str, Any]] = []
        for paraphrase, answer, vector in zip(paraphrases, answers, vectors[1:]):
            similarity = cosine_similarity(base_vector, vector)
            verdict = self.judge_same(question, output, answer)
            consistent = bool(
                verdict.same or similarity >= self.embedding_threshold
            )
            comparisons.append(
                {
                    "paraphrase": paraphrase,
                    "answer": answer,
                    "similarity": similarity,
                    "judge_same": verdict.same,
                    "reasoning": verdict.reasoning,
                    "consistent": consistent,
                }
            )

        count = len(comparisons)
        agreement_rate = (
            sum(1 for item in comparisons if item["consistent"]) / count
        )
        mean_similarity = sum(item["similarity"] for item in comparisons) / count
        judge_same_rate = sum(1 for item in comparisons if item["judge_same"]) / count

        return Score(
            scorer=self.name,
            score=agreement_rate,
            details={
                "mode": "paraphrase",
                "question": question,
                "base_answer": output,
                "paraphrases": paraphrases,
                "comparisons": comparisons,
                "agreement_rate": agreement_rate,
                "mean_similarity": mean_similarity,
                "judge_same_rate": judge_same_rate,
                "embedding_threshold": self.embedding_threshold,
            },
        )

    def generate_paraphrases(
        self, question: str, n_paraphrases: int | None = None
    ) -> list[str]:
        """Use the judge model to write paraphrase questions."""
        count = self.n_paraphrases if n_paraphrases is None else n_paraphrases
        if count < 1:
            raise ValueError("n_paraphrases must be at least 1.")

        judge_client = self._require_judge_client()
        prompt = self._paraphrase_prompt().render(
            question=question, count=str(count)
        )
        parsed: ParaphraseList = complete_json(
            judge_client,
            prompt,
            lambda text: ParaphraseList.model_validate(extract_json_dict(text)),
            max_retries=self.max_json_retries,
            label="Paraphrase generation",
        )
        paraphrases = [item.strip() for item in parsed.paraphrases if item.strip()]
        if not paraphrases:
            raise ValueError("Paraphrase generation returned no paraphrases.")
        return paraphrases[:count]

    def judge_same(
        self, question: str, answer_a: str, answer_b: str
    ) -> SameAnswerVerdict:
        """Use the judge model to decide if two answers mean the same thing."""
        prompt = self._judge_prompt().render(
            question=question,
            answer_a=answer_a,
            answer_b=answer_b,
        )
        judge_client = self._require_judge_client()
        verdict: SameAnswerVerdict = complete_json(
            judge_client,
            prompt,
            lambda text: SameAnswerVerdict.model_validate(extract_json_dict(text)),
            max_retries=self.max_json_retries,
            label="Same-answer judge",
        )
        return verdict

    def _require_judge_client(self) -> Any:
        """Return the judge client or build one from settings; never reuse the model client."""
        if self.judge_client is None:
            if self._settings is not None and self._subject_model is not None:
                self.judge_client, self.judge_same_as_subject = build_judge_client(
                    self._settings, self._subject_model
                )
            else:
                raise ValueError(
                    "ConsistencyScorer needs a judge_client. Pass a separate judge "
                    "client; it does not fall back to the model client."
                )
        return self.judge_client

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts with the configured or default embedder."""
        embedder = self.embedder or SentenceTransformerEmbedder(self.embedder_model)
        vectors = [
            [float(value) for value in vector] for vector in embedder.embed(texts)
        ]
        if len(vectors) != len(texts):
            raise ValueError("Embedder returned the wrong number of vectors.")
        return vectors

    def _answer_prompt(self) -> PromptTemplate:
        if self._answer_template is None:
            self._answer_template = PromptTemplate.from_file(self.answer_prompt_path)
        return self._answer_template

    def _paraphrase_prompt(self) -> PromptTemplate:
        if self._paraphrase_template is None:
            self._paraphrase_template = PromptTemplate.from_file(
                self.paraphrase_prompt_path
            )
        return self._paraphrase_template

    def _judge_prompt(self) -> PromptTemplate:
        if self._judge_template is None:
            self._judge_template = PromptTemplate.from_file(self.judge_prompt_path)
        return self._judge_template
