"""Paired evaluation of answer quality, retrieved evidence, failures, and cost."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

import numpy as np
from aieng.advanced_rag.evaluation.multihop import exact_match, token_f1

from .corpora import Question


_FIGURE = re.compile(r"(?<![A-Za-z\d])\$?\(?-?\d[\d,]*(?:\.\d+)?")


def figures(text: str) -> list[tuple[float, int]]:
    """Return the figures in a text as (absolute value, decimal places).

    Signs and accounting parentheses are dropped: a reference "(5,944)" and a
    prediction "-5,944" or "5,944 outflow" state the same figure. A bare
    four-digit integer between 1900 and 2100 is read as a year and skipped, and
    so is a number glued to letters, such as the year in "FY2022".
    """
    out = []
    for match in _FIGURE.finditer(text):
        token = match.group(0).lstrip("$(-")
        digits = token.replace(",", "")
        try:
            value = abs(float(digits))
        except ValueError:
            continue
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        if decimals == 0 and "," not in token and len(digits) == 4 and 1900 <= value <= 2100:
            continue
        out.append((value, decimals))
    return out


def numeric_recall(prediction: str, reference: str) -> float | None:
    """Return the share of the reference's figures that the prediction states.

    A predicted figure matches when it is within 1% of the reference figure, or
    the two agree after rounding to the less precise one's decimal places (18.04
    matches a reference of 18.0, and 3.4 matches 3.36; a bare 3 does not). None
    when the reference has no figures. It is a heuristic: a reference that shows
    its working lists intermediate figures an answer need not repeat.
    """
    wanted = figures(reference)
    if not wanted:
        return None
    stated = figures(prediction)
    hits = 0
    for value, decimals in wanted:
        if any(
            abs(p - value) <= 0.01 * value
            or round(p, decimals) == round(value, decimals)
            or (p_decimals >= 1 and round(value, p_decimals) == p)
            for p, p_decimals in stated
        ):
            hits += 1
    return hits / len(wanted)


def _keys(ids: Sequence[str], support_map: Mapping[str, tuple[str, ...]] | None) -> set[str]:
    """Return the evidence keys a set of passage IDs covers."""
    if support_map is None:
        return set(ids)
    return {key for pid in ids for key in support_map.get(pid, ())}


def question_scores(
    question: Question,
    row: Mapping[str, Any],
    support_map: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, float]:
    """Failures remain in the denominator with zero answer/evidence credit.

    A committed record carries ``exact_match`` and ``token_f1`` in place of the
    answer text; those stored scores are used when the record has no answer.

    With ``support_map`` (FinanceBench), supporting IDs are page keys: retrieved
    and generation passages are mapped to the pages they cover before recall is
    taken, and two metrics are added. ``numeric_recall`` is the share of the
    reference's figures the answer states (token F1 for a reference with no
    figures). ``abstention_correct`` is 1 when the method abstained exactly when
    the question is unanswerable. An unanswerable question earns full answer
    credit for abstaining and none for answering.

    A row carrying a ``judgement`` from :mod:`synthesis_lab.judging` adds
    ``answer_correct`` and ``answer_grounded``.
    """
    abstained = bool(row.get("abstained", True)) or bool(row.get("failure"))
    if not question.answerable:
        credit = float(abstained)
        answer_em = answer_f1 = numeric = credit
    elif "answer" in row or "token_f1" not in row:
        prediction = "" if abstained else row["answer"]
        answer_em, answer_f1 = float(exact_match(prediction, question.answers)), token_f1(prediction, question.answers)
        recall = numeric_recall(prediction, question.answers[0]) if question.answers else None
        numeric = answer_f1 if recall is None else recall
    else:
        answer_em, answer_f1 = float(row["exact_match"]), float(row["token_f1"])
        numeric = answer_f1
    gold = set(question.supporting_ids)
    ranked = row.get("retrieved_ids", []) if not row.get("failure") else []
    generation_ids = row.get("generation_ids", []) if not row.get("failure") else []
    generation = _keys(generation_ids, support_map)
    citations = row.get("citation_ids", []) if not row.get("failure") else []

    def share(found: set[str]) -> float:
        return len(gold & found) / len(gold) if gold else 1.0

    result = {
        "exact_match": answer_em,
        "token_f1": answer_f1,
        "generation_recall": share(generation),
        "generation_all_supports": float(gold <= generation),
        "abstained": float(row.get("abstained", True)),
        "failure": float(bool(row.get("failure"))),
        "answered_with_valid_citations": float(
            bool(citations)
            and not row.get("abstained", True)
            and len(citations) == len(set(citations))
            and set(citations) <= set(generation_ids)
            and not row.get("dropped_citations")
        ),
    }
    for k in (5, 10, 20):
        found = _keys(ranked[:k], support_map)
        result[f"recall_at_{k}"] = share(found)
        result[f"all_supports_at_{k}"] = float(gold <= found)
    if support_map is not None:
        result["numeric_recall"] = numeric
        result["abstention_correct"] = float(abstained != question.answerable)
    if "judgement" in row:
        # Verdicts from the shared answer judge (synthesis_lab.judging).
        result["answer_correct"] = float(bool(row["judgement"]["correct"]))
        result["answer_grounded"] = float(bool(row["judgement"]["grounded"]))
    return result


def summarize(
    questions: Sequence[Question],
    records: Sequence[dict[str, Any]],
    support_map: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Require exact coverage; report all categories and wording variants."""
    by_id = {r["question_id"]: r for r in records}
    if not questions or len(by_id) != len(records) or set(by_id) != {q.question_id for q in questions}:
        raise ValueError("scores require exactly one record per selected question")
    groups = {"overall": list(questions)}
    groups.update({c: [q for q in questions if q.category == c] for c in sorted({q.category for q in questions})})
    if {q.wording for q in questions} != {"original"}:
        groups.update({w: [q for q in questions if q.wording == w] for w in sorted({q.wording for q in questions})})
    report = {}
    for label, selected in groups.items():
        values = [question_scores(q, by_id[q.question_id], support_map) for q in selected]
        usage = [by_id[q.question_id].get("usage", {}) for q in selected]
        report[label] = {
            "questions": len(selected),
            "metrics": {key: mean(v[key] for v in values) for key in values[0]},
            "usage": {
                key: sum(u.get(key, 0) for u in usage)
                for key in (
                    "calls",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "tool_calls",
                    "cache_hits",
                    "service_seconds",
                    "calls_missing_usage",
                )
            },
            "stop_reasons": dict(Counter(by_id[q.question_id].get("stop_reason", "unknown") for q in selected)),
            "summed_question_wall_seconds": sum(by_id[q.question_id].get("elapsed_seconds", 0) for q in selected),
        }
    return report


def paired_comparison(
    questions: Sequence[Question],
    arm: Sequence[dict[str, Any]],
    control: Sequence[dict[str, Any]],
    *,
    samples: int = 5000,
    support_map: Mapping[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Bootstrap original question IDs, retaining paired wording variants together."""
    summarize(questions, arm, support_map)
    summarize(questions, control, support_map)
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    a, b = ({r["question_id"]: r for r in rows} for rows in (arm, control))
    clusters: dict[str, list[Question]] = {}
    for q in questions:
        clusters.setdefault(q.original_id or q.question_id, []).append(q)
    if len({len(group) for group in clusters.values()}) != 1:
        raise ValueError("paired clusters must have the same number of wording variants")
    rng = np.random.default_rng(20261020)
    result: dict[str, Any] = {
        "questions": len(questions),
        "original_ids": len(clusters),
        "samples": samples,
        "interval": "paired cluster percentile 95%",
        "differences": {},
    }
    keys = ["exact_match", "token_f1", "recall_at_5", "generation_all_supports"]
    if support_map is not None:
        keys += ["numeric_recall", "abstention_correct"]
    judged = all("judgement" in r for r in [*arm, *control])
    if judged:
        keys += ["answer_correct", "answer_grounded"]
    for key in keys:
        differences = np.asarray(
            [
                mean(
                    question_scores(q, a[q.question_id], support_map)[key]
                    - question_scores(q, b[q.question_id], support_map)[key]
                    for q in group
                )
                for group in clusters.values()
            ]
        )
        draws = np.concatenate(
            [
                differences[rng.integers(0, len(differences), size=(min(250, samples - i), len(differences)))].mean(
                    axis=1
                )
                for i in range(0, samples, 250)
            ]
        )
        low, high = np.quantile(draws, [0.025, 0.975])
        result["differences"][key] = {"mean": float(differences.mean()), "low": float(low), "high": float(high)}
    # Lexical F1 under-credits sentence-length financial answers, so FinanceBench
    # corpora judge quality on the figures the answer states.
    quality_key = "answer_correct" if judged else "numeric_recall" if support_map is not None else "token_f1"
    result["quality_metric"] = quality_key
    result["quality_improvement_supported"] = result["differences"][quality_key]["low"] > 0
    result["added_calls"] = sum(r.get("usage", {}).get("calls", 0) for r in arm) - sum(
        r.get("usage", {}).get("calls", 0) for r in control
    )
    result["added_calls_plus_cache_hits"] = sum(
        r.get("usage", {}).get("calls", 0) + r.get("usage", {}).get("cache_hits", 0) for r in arm
    ) - sum(r.get("usage", {}).get("calls", 0) + r.get("usage", {}).get("cache_hits", 0) for r in control)
    result["cost_note"] = (
        "Added calls are observed live responses. Compare cache hits separately; differing cache warmth is not a cold-cost saving."
    )
    return result
