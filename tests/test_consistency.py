"""Tests for the consistency scorer with mocked clients and embedder."""

from pathlib import Path

import pytest

from evalkit.clients.client import Completion
from evalkit.scorers.consistency import (
    ConsistencyScorer,
    SameAnswerVerdict,
    SentenceTransformerEmbedder,
    cosine_similarity,
    pairwise_agreement,
)


class FakeClient:
    """Return queued replies and record each prompt and params."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, dict | None]] = []

    def complete(
        self, prompt: str, params: dict | None = None
    ) -> Completion:
        self.calls.append((prompt, params))
        return Completion(text=self.replies.pop(0), model="fake-model")


class FakeEmbedder:
    """Return fixed vectors by text and record all embed batches."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors
        self.batches: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [self.vectors[text] for text in texts]


def _prompts(tmp_path: Path) -> tuple[Path, Path, Path]:
    answer = tmp_path / "answer.txt"
    answer.write_text("Q={{input}}", encoding="utf-8")
    paraphrase = tmp_path / "paraphrase.txt"
    paraphrase.write_text("PARAPHRASE {{count}}: {{question}}", encoding="utf-8")
    judge = tmp_path / "judge.txt"
    judge.write_text(
        "Q={{question}} A={{answer_a}} B={{answer_b}}", encoding="utf-8"
    )
    return answer, paraphrase, judge


def _scorer(
    tmp_path: Path,
    client: FakeClient,
    judge_client: FakeClient | None = None,
    **kwargs: object,
) -> ConsistencyScorer:
    answer, paraphrase, judge = _prompts(tmp_path)
    return ConsistencyScorer(
        client,
        judge_client=judge_client,
        answer_prompt_path=answer,
        paraphrase_prompt_path=paraphrase,
        judge_prompt_path=judge,
        **kwargs,
    )


def test_pairwise_agreement() -> None:
    assert pairwise_agreement(["Paris", "paris.", "Lyon"]) == pytest.approx(1 / 3)
    assert pairwise_agreement(["Paris", "The Paris!"]) == 1.0
    assert pairwise_agreement(["Paris"]) == 1.0
    with pytest.raises(ValueError):
        pairwise_agreement([])


def test_cosine_similarity() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 0.0])


def test_self_consistency_scores_pairwise_agreement(tmp_path: Path) -> None:
    client = FakeClient(["Paris", "Paris.", "Lyon"])
    scorer = _scorer(tmp_path, client, n=3, temperature=0.7)

    result = scorer.self_consistency("Capital of France?")

    assert result.scorer == "consistency"
    assert result.score == pytest.approx(1 / 3)
    assert result.details["mode"] == "self_consistency"
    assert result.details["answers"] == ["Paris", "Paris.", "Lyon"]
    assert result.details["agreement_rate"] == pytest.approx(1 / 3)
    assert len(client.calls) == 3
    prompts = {call[0] for call in client.calls}
    assert prompts == {"Q=Capital of France?"}
    params = [call[1] for call in client.calls]
    assert all(param["temperature"] == 0.7 for param in params)
    assert [param["seed"] for param in params] == [0, 1, 2]


def test_self_consistency_n_and_temperature_are_configurable(
    tmp_path: Path,
) -> None:
    client = FakeClient(["Paris", "Paris", "Paris", "Paris"])
    scorer = _scorer(tmp_path, client)

    result = scorer.self_consistency("Capital of France?", n=4, temperature=1.1)

    assert result.score == 1.0
    assert len(client.calls) == 4
    assert all(call[1]["temperature"] == 1.1 for call in client.calls)

    with pytest.raises(ValueError, match="temperature"):
        scorer.self_consistency("Capital of France?", temperature=0)
    with pytest.raises(ValueError, match="n must"):
        scorer.self_consistency("Capital of France?", n=0)


def test_scorer_validates_settings(tmp_path: Path) -> None:
    client = FakeClient([])
    with pytest.raises(ValueError, match="n must"):
        _scorer(tmp_path, client, n=0)
    with pytest.raises(ValueError, match="n_paraphrases"):
        _scorer(tmp_path, client, n_paraphrases=0)
    with pytest.raises(ValueError, match="temperature"):
        _scorer(tmp_path, client, temperature=0)
    with pytest.raises(ValueError, match="embedding_threshold"):
        _scorer(tmp_path, client, embedding_threshold=1.5)


def test_paraphrase_consistency_uses_embedding_and_judge(tmp_path: Path) -> None:
    model_client = FakeClient(["The capital is Paris.", "Lyon is the capital."])
    judge_client = FakeClient(
        [
            '{"paraphrases": ["What is France\'s capital?", "Name the capital of France."]}',
            '{"same": false, "reasoning": "judge missed it"}',
            '{"same": false, "reasoning": "different city"}',
        ]
    )
    embedder = FakeEmbedder(
        {
            "Paris": [1.0, 0.0],
            "The capital is Paris.": [1.0, 0.0],
            "Lyon is the capital.": [0.0, 1.0],
        }
    )
    scorer = _scorer(
        tmp_path,
        model_client,
        judge_client=judge_client,
        embedder=embedder,
        n_paraphrases=2,
        embedding_threshold=0.8,
    )

    result = scorer.paraphrase_consistency("Capital of France?", "Paris")

    assert result.score == pytest.approx(0.5)
    assert result.details["mode"] == "paraphrase"
    assert result.details["paraphrases"] == [
        "What is France's capital?",
        "Name the capital of France.",
    ]
    first, second = result.details["comparisons"]
    assert first["similarity"] == pytest.approx(1.0)
    assert first["judge_same"] is False
    assert first["consistent"] is True
    assert second["similarity"] == pytest.approx(0.0)
    assert second["judge_same"] is False
    assert second["consistent"] is False
    assert result.details["mean_similarity"] == pytest.approx(0.5)
    assert result.details["judge_same_rate"] == 0.0
    assert embedder.batches == [
        ["Paris", "The capital is Paris.", "Lyon is the capital."]
    ]
    assert "PARAPHRASE 2: Capital of France?" in judge_client.calls[0][0]
    assert "Q=Capital of France? A=Paris B=Lyon is the capital." in (
        judge_client.calls[2][0]
    )
    assert {call[0] for call in model_client.calls} == {
        "Q=What is France's capital?",
        "Q=Name the capital of France.",
    }


def test_judge_can_override_low_similarity_and_count_is_capped(
    tmp_path: Path,
) -> None:
    model_client = FakeClient(["France's capital is Paris."])
    judge_client = FakeClient(
        [
            '{"paraphrases": ["What is the capital of France?", "Extra paraphrase?"]}',
            '{"same": "yes", "reasoning": "same city"}',
        ]
    )
    embedder = FakeEmbedder(
        {"Paris": [1.0, 0.0], "France's capital is Paris.": [0.0, 1.0]}
    )
    scorer = _scorer(
        tmp_path,
        model_client,
        judge_client=judge_client,
        embedder=embedder,
        n_paraphrases=1,
    )

    result = scorer.paraphrase_consistency("Capital of France?", "Paris")

    assert result.score == 1.0
    assert len(result.details["comparisons"]) == 1
    comparison = result.details["comparisons"][0]
    assert comparison["similarity"] == pytest.approx(0.0)
    assert comparison["judge_same"] is True
    assert comparison["consistent"] is True
    assert result.details["paraphrases"] == ["What is the capital of France?"]


def test_score_needs_question_and_invalid_json_retries(tmp_path: Path) -> None:
    model_client = FakeClient(["Paris"])
    judge_client = FakeClient(
        ["not json", '{"paraphrases": ["Capital of France?"]}', '{"same": true}']
    )
    embedder = FakeEmbedder({"Paris": [1.0, 0.0]})
    scorer = _scorer(
        tmp_path,
        model_client,
        judge_client=judge_client,
        embedder=embedder,
        n_paraphrases=1,
    )

    with pytest.raises(ValueError, match="needs a question"):
        scorer.score("Paris")

    result = scorer.score("Paris", input="Capital of France?")
    assert result.score == 1.0
    assert judge_client.calls[1][0] != judge_client.calls[0][0]
    assert len(judge_client.calls) == 3


def test_same_answer_verdict_accepts_words() -> None:
    assert SameAnswerVerdict.model_validate({"same": "yes"}).same is True
    assert SameAnswerVerdict.model_validate({"same": "different"}).same is False
    with pytest.raises(ValueError):
        SameAnswerVerdict.model_validate({"same": "maybe"})


def test_default_prompts_exist_with_placeholders() -> None:
    paraphrase = Path("prompts/paraphrase_question.txt").read_text(encoding="utf-8")
    judge = Path("prompts/judge_same_answer.txt").read_text(encoding="utf-8")
    assert "{{question}}" in paraphrase and "{{count}}" in paraphrase
    assert "{{answer_a}}" in judge and "{{answer_b}}" in judge


def test_sentence_transformer_embedder_is_lazy() -> None:
    embedder = SentenceTransformerEmbedder("some-model")
    assert embedder.model_name == "some-model"
    assert embedder._model is None
