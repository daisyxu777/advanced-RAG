"""FinanceBench dense retrieval and single-pass answering.

Adapted from the supplied MuSiQue dense_baseline.py. Reuse the exact passages,
document vectors, query encoder and answer completion used by the decomposition
experiment. Gold labels are never included in the retrieval query or answer prompt.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
import json
import time
from pathlib import Path
from typing import Any
from types import ModuleType

import numpy as np
from aieng.advanced_rag.corpora.musique import Passage
from aieng.advanced_rag.evaluation.runner import ArmResult, Experiment
from aieng.advanced_rag.graphrag.evidence import Evidence
from aieng.advanced_rag.metering import UsageMeter
from aieng.advanced_rag.pipeline.answering import SingleShotPolicy
from aieng.advanced_rag.pipeline.grading import HeuristicGrader
from aieng.advanced_rag.pipeline.spine import SpineConfig
from aieng.advanced_rag.provenance import Provenance
from aieng.advanced_rag.retrieval.index import DenseIndex
from aieng.advanced_rag.retrieval.interface import Hints, ScopeUnsupported


ANSWER_TEMPLATE = """Answer the question using only the numbered sources.
Give the shortest answer that identifies the requested entity, date, or value.
Combine facts across sources when necessary. Do not explain your reasoning.
If the sources do not support an answer, set not_stated to true.
Return one JSON object: {{"answer": "short answer", "sources": [1, 2], "not_stated": false}}.

Question: {query}

Sources:
{sources}
"""


def passage_text(passage: Passage) -> str:
    """Return the same title-plus-text representation for embedding and answering."""
    return f"{passage.title}\n{passage.text}"


@dataclass(frozen=True)
class FinanceBenchQuestion:
    """Evaluation record; only ID and question text enter the answering harness."""

    question_id: str
    question: str
    answer: str
    hops: int
    multihop_type: str
    answerable: bool
    supporting_ids: frozenset[str]


def adapt_questions(rows: Sequence[Mapping[str, Any]]) -> list[FinanceBenchQuestion]:
    questions = []
    for row in rows:
        answerable = row["answerable"]
        if not isinstance(answerable, bool):
            raise ValueError("Use JSONL rows with a Boolean answerable field")
        questions.append(FinanceBenchQuestion(
            question_id=row["financebench_id"],
            question=row["question"],
            answer=row["answer"],
            hops=int(row["hop_count"]),
            multihop_type=row["multihop_type"],
            answerable=answerable,
            supporting_ids=frozenset(
                f"{e['doc_name']}::page_{e['evidence_page_num']}"
                for e in row["evidence"]
            ),
        ))
    if not questions or len({q.question_id for q in questions}) != len(questions):
        raise ValueError("Questions must be non-empty with unique IDs")
    return questions


def load_questions(path: str | Path) -> list[FinanceBenchQuestion]:
    """Optional JSONL loader for a separate notebook."""
    with Path(path).open(encoding="utf-8") as f:
        return adapt_questions([json.loads(line) for line in f if line.strip()])


@dataclass
class HarnessQuestion:
    """A gold-free question record for corpus-wide harness execution."""

    query_id: str
    question: str

    @property
    def is_answerable(self) -> bool:
        """Keep the original harness gold-free; score actual answerability separately."""
        return True


class DensePassageRetriever:
    """Serve precomputed dense rankings through the shared retrieval interface.

    Only ranked IDs and passage text reach this adapter. Gold supports, answers,
    and decompositions stay with the scorer. Query vectors are encoded locally
    before ranking, so concurrent answering does not share a model forward pass.
    """

    name = "dense-bge-small"

    def __init__(self, passages: Sequence[Passage], rankings: Mapping[str, Sequence[str]]) -> None:
        self.passages = {p.passage_id: p for p in passages}
        if len(self.passages) != len(passages):
            raise ValueError("duplicate corpus passage IDs")
        self.rankings = {question: tuple(ids) for question, ids in rankings.items()}
        for ids in self.rankings.values():
            if len(set(ids)) != len(ids) or not set(ids) <= self.passages.keys():
                raise ValueError("rankings contain duplicate or unknown passage IDs")

    def retrieve(
        self,
        question: str,
        k: int = 10,
        *,
        scope: str | None = None,
        hints: Hints | None = None,
    ) -> list[Evidence]:
        """Return ranked corpus passages; reject document scope for this baseline."""
        if scope is not None:
            raise ScopeUnsupported("FinanceBench baseline searches the entire corpus")
        if k < 1:
            raise ValueError("k must be positive")
        ranking = self.rankings[question]
        if k > len(ranking):
            raise ValueError("requested depth exceeds the precomputed ranking")
        return [
            Evidence(
                text=passage_text(self.passages[pid]),
                provenance=Provenance(doc_id=pid, chunk_id=pid),
                retriever=self.name,
            )
            for pid in ranking[:k]
        ]

    def __call__(self, question: str, scope: str | None = None, k: int = 10) -> list[Evidence]:
        """Implement the shared spine's callable retrieval contract."""
        return self.retrieve(question, k, scope=scope)

    async def aretrieve(
        self,
        question: str,
        k: int = 10,
        *,
        scope: str | None = None,
        hints: Hints | None = None,
    ) -> list[Evidence]:
        """Expose the same ranked sources through the asynchronous interface."""
        return self.retrieve(question, k, scope=scope, hints=hints)


def rank_questions(
    passages: Sequence[Passage],
    questions: Sequence[FinanceBenchQuestion],
    document_vectors: np.ndarray,
    query_vectors: np.ndarray,
    k: int,
) -> dict[str, list[str]]:
    """Rank every original question against the full corpus with shared DenseIndex."""
    if k < 1 or k > len(passages):
        raise ValueError("k must be within the corpus size")
    if (
        document_vectors.ndim != 2
        or query_vectors.ndim != 2
        or document_vectors.shape[0] != len(passages)
        or query_vectors.shape != (len(questions), document_vectors.shape[1])
    ):
        raise ValueError("vector shapes do not match passages and questions")
    if not np.isfinite(document_vectors).all() or not np.isfinite(query_vectors).all():
        raise ValueError("vectors must be finite")
    index = DenseIndex([p.passage_id for p in passages], document_vectors)
    rankings = index.search(query_vectors, k=k)
    return {q.question_id: list(ids) for q, ids in zip(questions, rankings, strict=True)}


def answer_baseline(
    questions: Sequence[FinanceBenchQuestion],
    retriever: DensePassageRetriever,
    complete: Callable[[str], str],
    meter: UsageMeter,
    evidence_budget: int = 5,
) -> ArmResult:
    """Run single-pass generation in Experiment, with no corrective retries.

    The heuristic grade is recorded only: SingleShotPolicy always generates from
    available evidence. The actual FinanceBench answerability labels are used only for external scoring.
    """
    experiment = Experiment(
        queries=[HarnessQuestion(q.question_id, q.question) for q in questions],
        qrels={q.question_id: set(q.supporting_ids) for q in questions},
        retrieve=retriever,
        grader=HeuristicGrader(),
        complete=complete,
        k=evidence_budget,
        spine={
            "config": SpineConfig(top_k=evidence_budget, evidence_budget=evidence_budget, max_attempts=1),
            "policy": SingleShotPolicy(),
            "template": ANSWER_TEMPLATE,
            "max_chars": None,
        },
    )
    return experiment.run("dense-single-pass", meter=meter)


@dataclass
class PreparedBaseline:
    questions: list[FinanceBenchQuestion]
    rankings: dict[str, list[str]]
    retriever: DensePassageRetriever
    retrieval_df: Any
    retrieval_depth: int
    evidence_budget: int
    preparation_seconds: float


def prepare_financebench_baseline(
    rows: Sequence[Mapping[str, Any]],
    passages: Sequence[Passage],
    passage_vectors: np.ndarray,
    encode_queries: Callable[[Sequence[str]], list[list[float]]],
    *,
    retrieval_depth: int = 20,
    evidence_budget: int = 5,
) -> PreparedBaseline:
    """Rank original questions once using the existing DenseIndex; no LLM calls."""
    import pandas as pd

    if not 1 <= evidence_budget <= retrieval_depth <= len(passages):
        raise ValueError("Require 1 <= evidence <= retrieval <= corpus size")
    if evidence_budget != 5:
        raise ValueError("This matched evaluation uses exactly five evidence pages")
    questions = adapt_questions(rows)
    corpus_ids = {p.passage_id for p in passages}
    if len(corpus_ids) != len(passages):
        raise ValueError("Duplicate passage IDs")
    missing = {q.question_id: sorted(q.supporting_ids - corpus_ids)
               for q in questions if q.supporting_ids - corpus_ids}
    if missing:
        raise ValueError(f"Gold pages missing from corpus: {missing}")
    if any(q.answerable and not q.supporting_ids for q in questions):
        raise ValueError("Answerable questions must have gold supporting pages")
    started = time.perf_counter()
    query_vectors = np.asarray(encode_queries([q.question for q in questions]), dtype=np.float32)
    rankings = rank_questions(passages, questions, np.asarray(passage_vectors),
                              query_vectors, retrieval_depth)
    # rank_questions returns question-ID keys; the original retriever accepts text keys.
    by_text = {q.question: rankings[q.question_id] for q in questions}
    retriever = DensePassageRetriever(passages, by_text)
    preparation_seconds = time.perf_counter() - started
    records = []
    for q in questions:
        ids = rankings[q.question_id][:evidence_budget]
        gold = q.supporting_ids
        records.append({
            "question_id": q.question_id,
            "question": q.question,
            "hop_count": q.hops,
            "multihop_type": q.multihop_type,
            "answerable": q.answerable,
            "expected_answer": q.answer,
            "retrieved_ids": ids,
            "recall_at_5": len(set(ids) & gold) / len(gold) if q.answerable else None,
            "all_supports_at_5": int(gold <= set(ids)) if q.answerable else None,
        })
    # Column names intentionally match the existing decomposition results.
    return PreparedBaseline(questions, rankings, retriever, pd.DataFrame(records),
                            retrieval_depth, evidence_budget, preparation_seconds)


def _member(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _children(obj: Any):
    """Inspect structured result containers without reparsing the model output."""
    if isinstance(obj, Mapping):
        yield from obj.values()
    elif isinstance(obj, (list, tuple)):
        yield from obj
    elif is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            yield getattr(obj, field.name)
    elif hasattr(obj, "__dict__"):
        yield from vars(obj).values()


def extract_shared_answer(arm: ArmResult) -> dict[str, Any]:
    """Find the shared parsed answer in a SINGLE-question ArmResult.

    The provided sample does not define ArmResult's storage layout. Accept only
    structured parsed results carrying text, citation IDs and an explicit
    abstention flag. Fail visibly if this repository revision exposes none.
    No independent JSON parsing or fabricated answer metrics are used.
    """
    seen: set[int] = set()
    matches: list[dict[str, Any]] = []
    queue = [arm]
    while queue:
        obj = queue.pop(0)
        if id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool, type(None), np.ndarray, type, ModuleType)) or callable(obj):
            continue
        seen.add(id(obj))
        answer = _member(obj, "answer")
        # Known shared Answerer shape: result.answer.text / .chunk_ids,
        # result.abstained. Also accept equivalent serialized dictionaries.
        if answer is not None:
            text = answer if isinstance(answer, str) else _member(answer, "text")
            ids = _member(obj, "chunk_ids") if isinstance(answer, str) else _member(answer, "chunk_ids")
            abstained = _member(obj, "abstained", _member(obj, "not_stated"))
            if abstained is None:
                abstained = _member(answer, "not_stated")
            if isinstance(text, str) and isinstance(ids, (list, tuple, set, frozenset)) and isinstance(abstained, (bool, np.bool_)):
                if all(isinstance(pid, str) for pid in ids):
                    matches.append({"generated_answer": text, "cited_ids": list(ids), "abstained": bool(abstained)})
        # Some harness versions expose the parsed result directly.
        text = _member(obj, "text")
        ids = _member(obj, "chunk_ids")
        abstained = _member(obj, "abstained", _member(obj, "not_stated"))
        if isinstance(text, str) and isinstance(ids, (list, tuple, set, frozenset)) and isinstance(abstained, (bool, np.bool_)):
            if all(isinstance(pid, str) for pid in ids):
                matches.append({"generated_answer": text, "cited_ids": list(ids), "abstained": bool(abstained)})
        queue.extend(_children(obj))
    unique = {(m["generated_answer"], tuple(sorted(set(m["cited_ids"]))), m["abstained"]): m for m in matches}
    if len(unique) != 1:
        raise ValueError(
            f"Expected one parsed answer in ArmResult, found {len(unique)}. "
            "Inspect the single-question arm with vars(arm) or inspect.getsource(type(arm)); "
            "do not substitute raw-response parsing for the shared answer parser."
        )
    return next(iter(unique.values()))


def run_one_dense_question(
    prepared: PreparedBaseline,
    question: FinanceBenchQuestion,
    complete: Callable[[str], str],
    meter: UsageMeter,
) -> tuple[ArmResult, float]:
    """Original single-pass Experiment harness, one question for trace/latency."""
    started = time.perf_counter()
    arm = answer_baseline([question], prepared.retriever, complete, meter,
                          evidence_budget=prepared.evidence_budget)
    return arm, time.perf_counter() - started


def run_financebench_baseline(
    prepared: PreparedBaseline,
    complete: Callable[[str], str],
    *,
    meter: UsageMeter | None = None,
    limit: int | None = None,
    answer_extractor: Callable[[ArmResult], dict[str, Any]] = extract_shared_answer,
):
    """Return a decomposition-compatible dataframe, original ArmResults and meter.

    Uses the original shared Experiment/SingleShotPolicy/template, not a custom
    prompt or planner. Query embedding/ranking is precomputed, so elapsed_seconds
    covers the single-pass harness only. Pass a fresh UsageMeter by default.
    """
    import pandas as pd

    if limit is not None and not 1 <= limit <= len(prepared.questions):
        raise ValueError("limit must be between 1 and the number of questions")
    if meter is None:
        meter = UsageMeter()
    rows = []
    arms = {}
    retrieval_rows = prepared.retrieval_df.set_index("question_id", drop=False)
    selected = prepared.questions if limit is None else prepared.questions[:limit]
    for q in selected:
        arm, elapsed = run_one_dense_question(prepared, q, complete, meter)
        arms[q.question_id] = arm
        parsed = answer_extractor(arm)
        row = retrieval_rows.loc[q.question_id].to_dict()
        cited = set(parsed["cited_ids"])
        if not cited <= set(row["retrieved_ids"]):
            raise ValueError(f"Shared answer cited IDs outside supplied evidence: {q.question_id}")
        row.update(parsed)
        row.update({
            "citation_recall": len(cited & q.supporting_ids) / len(q.supporting_ids) if q.answerable else None,
            "elapsed_seconds": elapsed,
            "plan_outcome": "not_applicable_dense",
        })
        rows.append(row)
        print(f"Completed {len(rows)}/{len(selected)}: {q.question_id}", flush=True)
    return pd.DataFrame(rows), arms, meter


def compare_methods(dense_df, decomposition_df):
    """Matched question-level comparison; answer correctness requires grading."""
    import pandas as pd

    for name, df in (("dense", dense_df), ("decomposition", decomposition_df)):
        if df["question_id"].duplicated().any():
            raise ValueError(f"Duplicate question IDs in {name}")
    if set(dense_df["question_id"]) != set(decomposition_df["question_id"]):
        raise ValueError("Both methods must contain exactly the same questions")
    other = decomposition_df.set_index("question_id").loc[dense_df["question_id"]]
    if list(dense_df["answerable"]) != list(other["answerable"]):
        raise ValueError("Answerability labels differ across methods")
    records = []
    for method, df in (("dense", dense_df), ("decomposition", decomposition_df)):
        answerable = df[df["answerable"]]
        unanswerable = df[~df["answerable"]]
        records.append({
            "method": method,
            "questions": len(df),
            "recall_at_5": answerable["recall_at_5"].mean(),
            "all_supports_at_5": answerable["all_supports_at_5"].mean(),
            "citation_recall": answerable["citation_recall"].mean(),
            "answerable_abstention_rate": answerable["abstained"].mean(),
            "unanswerable_abstention_rate": unanswerable["abstained"].mean(),
            "avg_elapsed_seconds": df["elapsed_seconds"].mean(),
        })
    return pd.DataFrame(records).set_index("method")
