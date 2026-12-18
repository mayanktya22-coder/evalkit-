"""Blind human labeling for real EvalKit results.

The tool samples outputs, hides the judge verdict until every item is
labeled, saves labels atomically, and resumes across sittings.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evalkit.calibration import CalibrationReport, calibrate, load_human_labels
from evalkit.datasets import load_samples
from evalkit.runner import scorer_output_paths
from evalkit.schemas import ExperimentConfig, Sample

DEFAULT_LABELS_PATH = Path("data/human_labels.jsonl")
DEFAULT_STATE_PATH = Path(".cache/evalkit/label_session.json")


class LabelingError(RuntimeError):
    """Raised when the labeling tool must refuse to run."""


@dataclass(frozen=True)
class Candidate:
    """One model output that can be shown for human labeling."""

    id: str
    source: str
    sample_id: str
    model: str
    prompt_name: str
    category: str
    question: str
    reference: str | None
    passage: str | None
    output: str
    judge_label: str
    judge_reveal: str


@dataclass(frozen=True)
class LabelingResult:
    """Outcome of one labeling session."""

    total: int
    labeled_before: int
    labeled_now: int
    completed: bool
    pending: int


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LabelingError(
                f"{path}:{line_number}: existing labels file is not valid JSONL. "
                "Refusing to run."
            ) from exc
        if not isinstance(row, dict):
            raise LabelingError(
                f"{path}:{line_number}: existing labels file has a non-object line. "
                "Refusing to run."
            )
        rows.append(row)
    return rows


def _is_template_row(row: dict[str, Any]) -> bool:
    """True for a placeholder row with no filled label value."""
    human = row.get("human_label")
    legacy = row.get("label")
    return not (isinstance(human, str) and human.strip()) and not (
        isinstance(legacy, str) and legacy.strip()
    )


def _has_prefilled_labels(rows: list[dict[str, Any]]) -> bool:
    """True when the file contains label values that a user did not enter here."""
    return any(not _is_template_row(row) for row in rows)


def collect_candidates(experiment: ExperimentConfig) -> list[Candidate]:
    """Read real results and build label candidates without any API calls."""
    candidates: list[Candidate] = []
    paths = scorer_output_paths(experiment)

    qa_samples: dict[str, Sample] = {}
    qa_path = Path(experiment.dataset)
    if qa_path.exists():
        qa_samples = {sample.id: sample for sample in load_samples(qa_path)}

    accuracy_path = paths["accuracy"]
    if accuracy_path.exists() and qa_samples:
        for row in _read_jsonl_rows(accuracy_path):
            sample = qa_samples.get(str(row.get("sample_id")))
            if sample is None:
                continue
            metadata = row.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            if "judge_accuracy" not in metadata:
                continue
            verdict = float(metadata.get("judge_accuracy") or 0.0) >= 0.5
            reveal = f"judge_accuracy={metadata.get('judge_accuracy')!r}"
            reasoning = metadata.get("judge_reasoning")
            if reasoning:
                reveal += f", reasoning={reasoning!r}"
            sample_id = str(row.get("sample_id"))
            model = str(row.get("model", ""))
            prompt_name = str(row.get("prompt_name", ""))
            candidates.append(
                Candidate(
                    id=f"accuracy:{sample_id}:{model}:{prompt_name}",
                    source="accuracy",
                    sample_id=sample_id,
                    model=model,
                    prompt_name=prompt_name,
                    category=str(sample.metadata.get("category", "uncategorized")),
                    question=sample.input,
                    reference=sample.reference or "",
                    passage=None,
                    output=str(row.get("output", "")),
                    judge_label="A" if verdict else "B",
                    judge_reveal=reveal,
                )
            )

    hall_samples: dict[str, Sample] = {}
    if experiment.hallucination_dataset:
        hall_path = Path(experiment.hallucination_dataset)
        if hall_path.exists():
            hall_samples = {
                sample.id: sample for sample in load_samples(hall_path)
            }
    hallucination_path = paths["hallucination"]
    if hallucination_path.exists() and hall_samples:
        for row in _read_jsonl_rows(hallucination_path):
            sample = hall_samples.get(str(row.get("sample_id")))
            if sample is None:
                continue
            metadata = row.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            if "supported" not in metadata and "contradicted" not in metadata:
                continue
            answerable = bool(
                metadata.get("answerable", sample.metadata.get("answerable", True))
            )
            supported = int(metadata.get("supported", 0))
            contradicted = int(metadata.get("contradicted", 0))
            not_mentioned = int(metadata.get("not_mentioned", 0))
            abstention = bool(metadata.get("abstention", False))
            if answerable:
                faithful = (
                    contradicted == 0 and not_mentioned == 0 and supported > 0
                )
            else:
                faithful = abstention
            reveal = (
                f"answerable={answerable}, supported={supported}, "
                f"contradicted={contradicted}, not_mentioned={not_mentioned}, "
                f"abstention={abstention}"
            )
            sample_id = str(row.get("sample_id"))
            model = str(row.get("model", ""))
            prompt_name = str(row.get("prompt_name", ""))
            passage = str(
                sample.metadata.get("context") or sample.reference or ""
            )
            candidates.append(
                Candidate(
                    id=f"hallucination:{sample_id}:{model}:{prompt_name}",
                    source="hallucination",
                    sample_id=sample_id,
                    model=model,
                    prompt_name=prompt_name,
                    category=str(sample.metadata.get("category", "uncategorized")),
                    question=sample.input,
                    reference=None,
                    passage=passage,
                    output=str(row.get("output", "")),
                    judge_label="A" if faithful else "B",
                    judge_reveal=reveal,
                )
            )

    unique: dict[str, Candidate] = {}
    for candidate in candidates:
        unique.setdefault(candidate.id, candidate)
    return list(unique.values())


def sample_candidates(
    candidates: list[Candidate], n: int, seed: int
) -> list[Candidate]:
    """Pick n outputs stratified by (model, category), deterministically."""
    if n < 1:
        raise ValueError("n must be at least 1")
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for candidate in sorted(candidates, key=lambda item: item.id):
        groups[(candidate.model, candidate.category)].append(candidate)
    keys = sorted(groups)
    for key in keys:
        rng.shuffle(groups[key])
    rng.shuffle(keys)

    selected: list[Candidate] = []
    while len(selected) < n and any(groups[key] for key in keys):
        for key in keys:
            if not groups[key]:
                continue
            selected.append(groups[key].pop())
            if len(selected) >= n:
                break
    return selected


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _write_labels(
    labels_path: Path,
    plan: list[Candidate],
    labels: dict[str, dict[str, Any]],
) -> None:
    lines = [
        json.dumps(labels[item.id], ensure_ascii=False)
        for item in plan
        if item.id in labels
    ]
    text = ("\n".join(lines) + "\n") if lines else ""
    _atomic_write_text(labels_path, text)


def _save_state(
    state_path: Path,
    labels_path: Path,
    seed: int,
    n: int,
    plan: list[Candidate],
) -> None:
    payload = {
        "labels_path": str(labels_path),
        "seed": seed,
        "n": n,
        "items": [asdict(item) for item in plan],
    }
    _atomic_write_text(state_path, json.dumps(payload, indent=2))


def _load_state(state_path: Path) -> dict[str, Any] | None:
    if not state_path.exists():
        return None
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelingError(
            f"Could not read label session state: {state_path}. Refusing to run."
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise LabelingError(
            f"Label session state is invalid: {state_path}. Refusing to run."
        )
    return payload


def _validate_existing_labels(
    rows: list[dict[str, Any]], plan: list[Candidate]
) -> dict[str, dict[str, Any]]:
    plan_by_id = {item.id: item for item in plan}
    labels: dict[str, dict[str, Any]] = {}
    for row in rows:
        if _is_template_row(row):
            continue
        item_id = row.get("id")
        if not isinstance(item_id, str) or item_id not in plan_by_id:
            raise LabelingError(
                "Refusing to run: the labels file has records that are not part of "
                "this labeling session (pre-filled labels)."
            )
        if row.get("synthetic") is not False:
            raise LabelingError(
                "Refusing to run: existing labels must have synthetic=false. "
                "Pre-filled or synthetic labels were found."
            )
        human_label = str(row.get("human_label", "")).strip().upper()
        if human_label not in ("A", "B"):
            raise LabelingError(
                "Refusing to run: existing labels file has a filled label that is "
                "not A or B (pre-filled labels)."
            )
        expected_judge = plan_by_id[item_id].judge_label
        if row.get("judge_label") != expected_judge:
            raise LabelingError(
                "Refusing to run: existing labels file does not match this session's "
                "saved plan. Pre-filled labels were found."
            )
        if item_id in labels:
            raise LabelingError(
                "Refusing to run: existing labels file has duplicate ids."
            )
        labels[item_id] = row
    return labels


def _candidate_label_row(candidate: Candidate, human_label: str) -> dict[str, Any]:
    answer_b = (
        candidate.passage if candidate.source == "hallucination" else candidate.reference
    )
    return {
        "id": candidate.id,
        "question": candidate.question,
        "answer_a": candidate.output,
        "answer_b": answer_b or "",
        "human_label": human_label,
        "judge_label": candidate.judge_label,
        "synthetic": False,
    }


def _display_candidate(
    candidate: Candidate, position: int, total: int, output_fn: Callable[[str], None]
) -> None:
    output_fn("")
    output_fn(f"Item {position}/{total}")
    output_fn(f"Question: {candidate.question}")
    if candidate.source == "hallucination":
        output_fn(f"Passage: {candidate.passage or ''}")
    else:
        output_fn(f"Reference answer: {candidate.reference or ''}")
    output_fn(f"Model output: {candidate.output}")
    output_fn("Judge verdict: hidden until all labels are done.")


def _show_calibration(
    labels_path: Path,
    labels: dict[str, dict[str, Any]],
    plan: list[Candidate],
    output_fn: Callable[[str], None],
) -> CalibrationReport:
    items = load_human_labels(labels_path)
    report = calibrate(items)
    output_fn(f"Labels complete: {report.n}")
    output_fn(f"Percent agreement: {report.percent_agreement:.1f}%")
    output_fn(f"Cohen's kappa: {report.cohen_kappa:.3f}")
    if report.disagreements:
        output_fn("Disagreements (your label vs judge):")
        plan_by_id = {candidate.id: candidate for candidate in plan}
        for item_id in report.disagreements:
            row = labels.get(item_id, {})
            candidate = plan_by_id.get(item_id)
            reveal = candidate.judge_reveal if candidate is not None else ""
            output_fn(
                f"  {item_id}: human={row.get('human_label')} "
                f"judge={row.get('judge_label')} ({reveal})"
            )
    else:
        output_fn("No disagreements.")
    return report


def run_labeling(
    experiment: ExperimentConfig,
    *,
    n: int = 50,
    seed: int = 0,
    labels_path: str | Path = DEFAULT_LABELS_PATH,
    state_path: str | Path = DEFAULT_STATE_PATH,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> LabelingResult:
    """Run the blind labeling session and save each label atomically."""
    if n < 1:
        raise ValueError("n must be at least 1")
    labels_file = Path(labels_path)
    state_file = Path(state_path)

    existing_rows = _read_jsonl_rows(labels_file)
    state = _load_state(state_file)

    if state is None:
        if _has_prefilled_labels(existing_rows):
            raise LabelingError(
                "Refusing to run: the labels file already has filled labels but no "
                "saved labeling session. Pre-filled labels are not allowed."
            )
        candidates = collect_candidates(experiment)
        if not candidates:
            raise LabelingError(
                "No real result rows with judge verdicts were found. Run accuracy "
                "or hallucination first, then run this command again."
            )
        plan = sample_candidates(candidates, n, seed)
        _save_state(state_file, labels_file, seed, n, plan)
        labels: dict[str, dict[str, Any]] = {}
    else:
        saved_labels_path = str(state.get("labels_path", ""))
        if Path(saved_labels_path) != labels_file:
            raise LabelingError(
                "Refusing to run: the saved labeling session belongs to "
                f"{saved_labels_path}, not {labels_file}."
            )
        try:
            plan = [Candidate(**item) for item in state["items"]]
        except TypeError as exc:
            raise LabelingError(
                "Refusing to run: the saved labeling session is invalid."
            ) from exc
        labels = _validate_existing_labels(existing_rows, plan)

    labeled_before = len(labels)
    pending = [item for item in plan if item.id not in labels]

    output_fn("Blind human labeling for real results.")
    output_fn("Judge verdicts stay hidden until all labels are done.")
    output_fn(
        f"Session items: {len(plan)}; already labeled: {labeled_before}; "
        f"left: {len(pending)}"
    )
    output_fn(
        "Label scheme: A = model output is correct/faithful to the reference or "
        "passage; B = incorrect/unfaithful."
    )
    output_fn("Type A or B. Type q to stop and resume later.")

    labeled_now = 0
    stopped_early = False
    for position, candidate in enumerate(plan, start=1):
        if candidate.id in labels:
            continue
        _display_candidate(candidate, position, len(plan), output_fn)
        while True:
            try:
                answer = input_fn("Your label [A/B/q]: ")
            except (EOFError, KeyboardInterrupt):
                output_fn("")
                stopped_early = True
                break
            cleaned = answer.strip().lower()
            if cleaned in ("q", "quit", "exit"):
                stopped_early = True
                break
            if cleaned in ("a", "b"):
                human_label = cleaned.upper()
                break
            output_fn("Please type A, B, or q.")
        if stopped_early:
            break
        row = _candidate_label_row(candidate, human_label)
        labels[candidate.id] = row
        _write_labels(labels_file, plan, labels)
        labeled_now += 1
        output_fn(f"Saved label {len(labels)}/{len(plan)}.")

    completed = len(labels) == len(plan)
    if completed:
        _show_calibration(labels_file, labels, plan, output_fn)
    else:
        output_fn(f"Stopped with {len(labels)}/{len(plan)} labels saved.")
        output_fn(
            "To resume later, run the same label command again. "
            "Judge verdicts stay hidden until all labels are done."
        )

    return LabelingResult(
        total=len(plan),
        labeled_before=labeled_before,
        labeled_now=labeled_now,
        completed=completed,
        pending=len(plan) - len(labels),
    )
