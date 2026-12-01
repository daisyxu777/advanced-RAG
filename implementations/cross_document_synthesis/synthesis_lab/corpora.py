"""Corpus-neutral benchmark annotations; methods receive only passages and text."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aieng.advanced_rag.corpora.musique import (
    MUSIQUE_CORPUS,
    MUSIQUE_QUESTIONS,
    MUSIQUE_REVISION,
    Passage,
    fetch_musique,
    load_musique,
)
from aieng.advanced_rag.corpora.natural_questions import (
    NQ_CORPUS,
    NQ_QUESTIONS,
    NQ_REVISION,
    fetch_nq,
    load_nq,
)


@dataclass(frozen=True)
class Question:
    """Evaluation annotation excluded from the Answerer constructor."""

    question_id: str
    question: str
    answers: tuple[str, ...]
    supporting_ids: tuple[str, ...]
    category: str
    original_id: str = ""
    wording: str = "original"
    answerable: bool = True


@dataclass(frozen=True)
class Corpus:
    """Verified corpus identity, passages and scorer-only annotations."""

    name: str
    passages: tuple[Passage, ...]
    questions: tuple[Question, ...]
    provenance: dict[str, Any]
    # Passage ID -> the evidence keys it covers, for corpora judged above passage
    # level (FinanceBench judges pages, and one page can span several chunks).
    # None means supporting IDs are passage IDs, as in MuSiQue and NQ.
    support_map: Mapping[str, tuple[str, ...]] | None = None


def load_corpus(
    name: str,
    cache: Path,
    *,
    ruling: Path | None = None,
    financebench_root: Path | None = None,
    multihop_files: Sequence[Path] = (),
) -> Corpus:
    """Load the available corpora; MultiHop-RAG articles need a rights record.

    The FinanceBench corpora (``financebench``, ``financebench-synthetic``,
    ``financebench-plus``) are documented in :mod:`synthesis_lab.financebench`.
    ``financebench_root`` overrides where RI #3's section folders are read from,
    and ``multihop_files`` adds question files in the FinanceBench-extension
    schema, such as the real-evidence multi-hop set.
    """
    if name.startswith("financebench"):
        return load_financebench(name, financebench_root=financebench_root, multihop_files=multihop_files)
    if name == "musique":
        passages, questions = load_musique(fetch_musique(dest=cache / "corpus"))
        return Corpus(
            name,
            tuple(passages),
            tuple(
                Question(q.question_id, q.question, (q.answer, *q.answer_aliases), q.supporting_ids, f"{q.hops}-hop")
                for q in questions
            ),
            {
                "revision": MUSIQUE_REVISION,
                "questions_sha256": MUSIQUE_QUESTIONS.sha256,
                "corpus_sha256": MUSIQUE_CORPUS.sha256,
            },
        )
    if name == "nq":
        passages, nq = load_nq(fetch_nq(dest=cache / "corpus"))
        return Corpus(
            name,
            tuple(passages),
            tuple(Question(q.question_id, q.question, q.answers, q.supporting_ids, "single-hop") for q in nq),
            {
                "revision": NQ_REVISION,
                "questions_sha256": NQ_QUESTIONS.sha256,
                "corpus_sha256": NQ_CORPUS.sha256,
            },
        )
    if name == "multihop-rag" and ruling is not None:
        from aieng.advanced_rag.corpora.multihop_articles import load_articles, read_approval  # noqa: PLC0415
        from aieng.advanced_rag.corpora.multihop_rag import MULTIHOP_QUERIES  # noqa: PLC0415

        approval = read_approval(ruling)
        passages, records = load_articles(ruling=ruling, dest=cache / "corpus")
        return Corpus(
            name,
            tuple(passages),
            tuple(Question(q.question_id, q.question, (q.answer,), q.supporting_ids, q.category) for q in records),
            {
                "revision": approval.source.url,
                "questions_sha256": MULTIHOP_QUERIES.sha256,
                "corpus_sha256": approval.source.sha256,
                "article_ruling": approval.reference,
                "redistribution": approval.redistribution,
            },
        )
    raise ValueError(
        f"corpus unavailable: {name}; the article text is outside ODC-BY, so pass --article-ruling with a rights record"
    )


def load_financebench(
    name: str,
    *,
    financebench_root: Path | None = None,
    multihop_files: Sequence[Path] = (),
    originals: Path | None = None,
) -> Corpus:
    """Build a FinanceBench corpus with page-level judgments.

    - ``financebench``: RI #3's ingested filings, the 150 original questions, and
      any ``multihop_files``.
    - ``financebench-synthetic``: the committed synthetic filings and their 38
      questions. Needs no ingestion and no download.
    - ``financebench-plus``: real and synthetic filings in one collection, so the
      real filings act as distractors for the synthetic questions; the 150
      originals, the 38 synthetic questions, and any ``multihop_files``.
    """
    from . import financebench as fb  # noqa: PLC0415

    if name not in fb.CORPORA:
        raise ValueError(f"unknown FinanceBench corpus {name!r}; choose from {fb.CORPORA}")
    filings: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {"chunking": f"table_aware/{fb.MAX_CHARS}", "judgment": "page"}
    if name in ("financebench", "financebench-plus"):
        filings.update(fb.chunk_real(financebench_root or fb.default_ingestion_root()))
        rows += fb.original_questions(originals)
        from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_COMMIT  # noqa: PLC0415

        provenance["financebench_commit"] = FINANCEBENCH_COMMIT
    if name in ("financebench-synthetic", "financebench-plus"):
        filings.update(fb.chunk_synthetic())
        meta.update(fb.synthetic_meta())
        rows += fb.multihop_questions(fb.SYNTHETIC_QUESTIONS)
        provenance["synthetic_pages_sha256"] = fb.file_digest(fb.SYNTHETIC_PAGES)
        provenance["synthetic_questions_sha256"] = fb.file_digest(fb.SYNTHETIC_QUESTIONS)
    for path in multihop_files:
        rows += fb.multihop_questions(path)
        provenance.setdefault("multihop_files", {})[Path(path).name] = fb.file_digest(path)
    passages, support = fb.filings_to_passages(filings, meta)
    covered = {key for keys in support.values() for key in keys}
    questions, uncovered = [], []
    for r in rows:
        # A gold page that produced no chunk (an image-only page, or a filing not
        # in this collection) makes the question unanswerable before retrieval.
        if r["answerable"] and not set(r["supporting_ids"]) <= covered:
            uncovered.append(r["question_id"])
            continue
        questions.append(
            Question(
                r["question_id"],
                r["question"],
                (r["answer"],),
                r["supporting_ids"],
                r["category"],
                answerable=r["answerable"],
            )
        )
    if len({q.question_id for q in questions}) != len(questions):
        raise ValueError("duplicate question IDs across FinanceBench question files")
    provenance["corpus_sha256"] = fb.passages_digest(passages)
    provenance["questions_sha256"] = hashlib.sha256(json.dumps([q.question_id for q in questions]).encode()).hexdigest()
    provenance["uncovered_questions"] = uncovered
    return Corpus(name, tuple(passages), tuple(questions), provenance, support_map=support)


def load_rewrites(path: Path, corpus: Corpus) -> Corpus:
    """Load a version and paired question_id/plain/obfuscated rewrite records."""
    payload = json.loads(path.read_bytes())
    if (
        set(payload) != {"version", "pairs"}
        or not isinstance(payload["version"], str)
        or not payload["version"].strip()
    ):
        raise ValueError("rewrites require a version and pairs")
    if corpus.name != "musique" or not isinstance(payload["pairs"], list) or not payload["pairs"]:
        raise ValueError("rewrites require nonempty MuSiQue pairs")
    known = {q.question_id: q for q in corpus.questions}
    seen: set[str] = set()
    records = []
    for pair in payload["pairs"]:
        if not isinstance(pair, dict) or set(pair) != {"question_id", "plain", "obfuscated"}:
            raise ValueError("each rewrite requires exactly question_id, plain, obfuscated")
        qid = pair["question_id"]
        if qid not in known or qid in seen:
            raise ValueError("unknown or duplicate rewrite ID")
        seen.add(qid)
        for wording in ("plain", "obfuscated"):
            text = pair[wording]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("rewrite pair is incomplete")
            records.append(
                replace(
                    known[qid], question_id=f"{qid}::{wording}", question=text.strip(), original_id=qid, wording=wording
                )
            )
    return replace(
        corpus,
        questions=tuple(records),
        provenance=corpus.provenance
        | {
            "rewrite_version": payload["version"],
            "rewrite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
