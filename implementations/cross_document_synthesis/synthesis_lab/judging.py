"""Judged answer correctness for RI #2 reports, with the shared answer judge.

Lexical scores (exact match, token F1) and ``numeric_recall`` cannot tell whether
a sentence-length financial answer is right. This module asks a model, using
the shared judge in :mod:`aieng.advanced_rag.evaluation.answers`: the same
prompt, verdict fields, and aggregate report the other reference
implementations use, so judged correctness compares across implementations
when the judge model and evidence budget are held fixed.

For each answered question the judge sees the question, the reference answer,
the passages the reader was given (the record's ``generation_ids``), and the
answer. It returns ``correct``, ``grounded``, ``abstained``, and a one-sentence
``reason``. Two kinds of record need no judge call, which keeps the verdicts
deterministic and the cost down:

- An abstention or failure on an answerable question is incorrect.
- An abstention or failure on an unanswerable question is correct.

An answer to an unanswerable question is judged for grounding but is always
incorrect, matching ``abstention_correct``. Abstentions count as grounded, as in
the shared :class:`~aieng.advanced_rag.evaluation.answers.AnswerReport`, whose
hallucination rate excludes them.

Verdicts are kept in a sidecar file beside each report
(``<report>.judged.json``), not in the report, so a resumed or repeated run
never discards verdicts already paid for. Judging only fills in questions the
sidecar lacks, and a judge call that fails leaves its question unjudged for the
next attempt instead of recording a guess.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aieng.advanced_rag.evaluation.answers import (
    JUDGE_PROMPT,
    AnswerCase,
    AnswerJudgement,
    AnswerReport,
    judge_answers,
)
from aieng.advanced_rag.graphrag.evidence import Evidence
from aieng.advanced_rag.provenance import Provenance

from .corpora import Corpus, Question
from .dense_baseline import passage_text


# The reply is a short JSON object; 400 matches regulatory_policy_qa's judge.
JUDGE_TOKENS = 400
# Passages reach the judge whole, as the reader saw them. The shared default
# truncates at 1,200 characters, which would cut the end of a full-size chunk
# once its title is prepended.
JUDGE_MAX_CHARS: int | None = None
EVIDENCE_BUDGET = 5
SIDECAR_SUFFIX = ".judged.json"


def sidecar_path(report_path: Path) -> Path:
    """Return where a report's verdicts are stored."""
    return Path(report_path).with_name(Path(report_path).stem + SIDECAR_SUFFIX)


def judge_settings(model: str) -> dict[str, Any]:
    """Return the settings a set of verdicts is only valid under."""
    return {
        "judge_model": model,
        "judge_prompt_sha256": hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest(),
        "max_tokens": JUDGE_TOKENS,
        "temperature": 0,
        "max_chars": JUDGE_MAX_CHARS,
        "evidence_budget": EVIDENCE_BUDGET,
    }


def _abstained(record: Mapping[str, Any]) -> bool:
    return bool(record.get("abstained", True)) or bool(record.get("failure"))


def _evidence(corpus: Corpus, record: Mapping[str, Any]) -> list[Evidence]:
    by_id = {p.passage_id: p for p in corpus.passages}
    evidence = []
    for pid in list(record.get("generation_ids", []))[:EVIDENCE_BUDGET]:
        passage = by_id.get(pid)
        if passage is not None:
            doc_id = pid.split("::", 1)[0]
            evidence.append(Evidence(passage_text(passage), Provenance(doc_id=doc_id, chunk_id=pid)))
    return evidence


def plan_cases(
    corpus: Corpus, records: Iterable[Mapping[str, Any]]
) -> tuple[list[AnswerCase], dict[str, AnswerJudgement]]:
    """Split records into judge calls and verdicts decided without one."""
    questions = {q.question_id: q for q in corpus.questions}
    cases: list[AnswerCase] = []
    decided: dict[str, AnswerJudgement] = {}
    for record in records:
        q = questions.get(record["question_id"])
        if q is None:
            continue
        if _abstained(record):
            decided[q.question_id] = AnswerJudgement(
                q.question_id,
                correct=not q.answerable,
                grounded=True,
                abstained=True,
                reason="method abstained" if q.answerable else "abstained on an unanswerable question",
            )
            continue
        cases.append(
            AnswerCase(
                q.question_id, q.question, str(record.get("answer", "")), q.answers[0], _evidence(corpus, record)
            )
        )
    return cases, decided


def _finalise(question: Question, verdict: AnswerJudgement) -> AnswerJudgement:
    if question.answerable:
        return verdict
    reason = "answered an unanswerable question"
    return AnswerJudgement(verdict.query_id, False, verdict.grounded, verdict.abstained, reason)


def load_verdicts(report_path: Path, model: str) -> dict[str, dict[str, Any]]:
    """Return stored verdicts made under the current judge settings, else none."""
    path = sidecar_path(report_path)
    if not path.exists():
        return {}
    stored = json.loads(path.read_text())
    if stored.get("settings") != judge_settings(model):
        return {}
    verdicts: dict[str, dict[str, Any]] = stored.get("verdicts", {})
    return verdicts


def _one_at_a_time(complete: Callable[[str], str]) -> Callable[[str], str]:
    """Hide any ``batch`` attribute so ``judge_answers`` sends prompts in turn.

    RI #2's ``CachedProxyCompletion`` exposes its underlying ``ProxyBatch`` as
    ``batch``, which is not the ``batch(prompts)`` method ``judge_answers`` looks
    for. Sending in turn keeps every call cached, metered, and under the spend
    guard.
    """

    def send(prompt: str) -> str:
        return complete(prompt)

    return send


def read_sidecar(report_path: Path) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]]]:
    """Return a report's stored judge settings and verdicts without calling a model."""
    path = sidecar_path(report_path)
    if not path.exists():
        return None, {}
    stored = json.loads(path.read_text())
    return stored.get("settings"), stored.get("verdicts", {})


def judge_report(
    corpus: Corpus,
    records: Sequence[Mapping[str, Any]],
    complete: Callable[[str], str],
    report_path: Path,
    *,
    model: str,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Judge every record the sidecar lacks, save, and return all verdicts.

    ``complete`` takes a prompt and returns the judge's reply; pass a cached,
    metered client on the judging model. Verdicts stored under different judge
    settings (another model or prompt) are discarded rather than mixed in.
    """
    verdicts = load_verdicts(report_path, model)
    todo = [r for r in records if r["question_id"] not in verdicts]
    cases, decided = plan_cases(corpus, todo)
    questions = {q.question_id: q for q in corpus.questions}
    for qid, verdict in decided.items():
        verdicts[qid] = asdict(verdict)
    if cases:
        replies = judge_answers(cases, _one_at_a_time(complete), JUDGE_MAX_CHARS, on_progress=on_progress)
        for case, verdict in zip(cases, replies, strict=True):
            if verdict is not None:
                verdicts[case.query_id] = asdict(_finalise(questions[case.query_id], verdict))
    path = sidecar_path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"settings": judge_settings(model), "verdicts": verdicts}, indent=1))
    return verdicts


def with_verdicts(
    records: Sequence[Mapping[str, Any]], verdicts: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return copies of ``records`` carrying their verdict under ``judgement``.

    Raises
    ------
    ValueError
        When a record has no verdict, so a partial judging is never scored as
        if it were complete. Judge again to fill the gaps; replies are cached.
    """
    missing = [r["question_id"] for r in records if r["question_id"] not in verdicts]
    if missing:
        raise ValueError(f"{len(missing)} records have no verdict, e.g. {missing[:3]}; judge again to fill them")
    return [{**r, "judgement": dict(verdicts[r["question_id"]])} for r in records]


def answer_report(method: str, records: Sequence[Mapping[str, Any]]) -> AnswerReport:
    """Return the shared aggregate of correctness, grounding, and abstention."""
    judgements = [AnswerJudgement(**r["judgement"]) for r in records]
    answered = sum(1 for j in judgements if not j.abstained)
    return AnswerReport(method, EVIDENCE_BUDGET, answered, judgements)


__all__ = [
    "EVIDENCE_BUDGET",
    "JUDGE_MAX_CHARS",
    "JUDGE_TOKENS",
    "answer_report",
    "judge_report",
    "judge_settings",
    "load_verdicts",
    "plan_cases",
    "read_sidecar",
    "sidecar_path",
    "with_verdicts",
]
