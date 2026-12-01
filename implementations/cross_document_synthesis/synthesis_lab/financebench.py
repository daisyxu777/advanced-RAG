"""FinanceBench corpora for RI #2: real filings, a synthetic multi-hop set, or both.

RI #2's methods see passages and question text only. This module builds both from
RI #3's substrate so the multi-hop methods run over filings instead of Wikipedia
paragraphs:

- Real filings are the section folders RI #3's ``ingest_financebench.py`` writes.
  Each filing is chunked with RI #3's table-aware chunker, so a split table repeats
  its header rows and a figure stays with its period and row label.
- Synthetic filings ship in ``data/financebench_synthetic/``. They are already
  paginated text with pipe tables, so they skip Docling: each page is turned into
  the same items ``serialise`` produces, and the same chunker runs over them.

Judgments are page-level. FinanceBench and both multi-hop sets cite evidence as
``(doc_name, zero-based page)``, and one page can be split across several chunks,
so a question's ``supporting_ids`` are page keys such as ``COCACOLA_2022_10K#62``,
and :attr:`synthesis_lab.corpora.Corpus.support_map` says which page keys each
passage covers. :func:`synthesis_lab.evaluation.question_scores` uses that map to
score retrieval by page instead of by passage identifier.

Licence: FinanceBench is CC BY-NC 4.0. As in RI #3, nothing derived from its
filings or annotations is committed; the loader reads RI #3's local cache. The
synthetic corpus and its questions are original and are committed.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aieng.advanced_rag.corpora.musique import Passage
from aieng.advanced_rag.retrieval.chunkers import Item, table_aware_chunks
from aieng.advanced_rag.retrieval.filings import FilingChunks, chunk_pages
from aieng.advanced_rag.retrieval.tables import TableGrid


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "financebench_synthetic"
SYNTHETIC_PAGES = DATA_DIR / "corpus_pages.jsonl"
SYNTHETIC_QUESTIONS = DATA_DIR / "questions.jsonl"
MAX_CHARS = 1200
SEPARATOR = "\n\n"
CORPORA = ("financebench", "financebench-synthetic", "financebench-plus")

_DOC_TYPE = re.compile(r"_(\d{4})(Q\d)?_(10K|10Q|8K|EARNINGS)", re.IGNORECASE)


def page_key(doc_name: str, page: int) -> str:
    """Return the identifier a question's evidence page is judged by."""
    return f"{doc_name}#{int(page)}"


@dataclass(frozen=True)
class FilingMeta:
    """What a passage title says about its filing, for corpus-wide search."""

    company: str
    doc_type: str
    period: str

    def title(self, heading: str) -> str:
        """Return the passage title: filing identity first, then the section."""
        head = f"{self.company} {self.doc_type} {self.period}".strip()
        return f"{head}: {heading}" if heading else head


def meta_from_name(doc_name: str) -> FilingMeta:
    """Derive filing metadata from a FinanceBench-style document name.

    ``COCACOLA_2022_10K`` -> Cocacola, 10-K, FY2022. Used when no document
    information record is available; the company spelling is the name's.
    """
    match = _DOC_TYPE.search(doc_name)
    if not match:
        return FilingMeta(doc_name.replace("_", " ").title(), "", "")
    company = doc_name[: match.start()].replace("_", " ").title()
    year, quarter, kind = match.group(1), match.group(2), match.group(3).upper()
    doc_type = {"10K": "10-K", "10Q": "10-Q", "8K": "8-K", "EARNINGS": "earnings"}[kind]
    return FilingMeta(company, doc_type, f"FY{year}{quarter or ''}")


# --------------------------------------------------------------------- synthetic


def _grid_from_pipe_table(lines: Sequence[str]) -> TableGrid:
    """Build a ``TableGrid`` from markdown pipe rows; the first row is the header."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in lines
        if not re.fullmatch(r"\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?", line.strip())
    ]
    width = max(len(r) for r in rows)
    cells = [
        SimpleNamespace(
            text=value,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
            column_header=r == 0,
            row_header=c == 0 and r > 0,
        )
        for r, row in enumerate(rows)
        for c, value in enumerate(row)
    ]
    return TableGrid(cells, len(rows), width)


def page_blocks(text: str) -> list[tuple[str, str, TableGrid | None]]:
    """Split one synthetic page into heading, text, and table blocks.

    A table block in the synthetic corpus is a title line followed by pipe rows.
    The title becomes a heading so the chunker carries it into every table part.
    """
    blocks: list[tuple[str, str, TableGrid | None]] = []
    for raw in re.split(r"\n\s*\n", text.strip()):
        lines = [line for line in raw.splitlines() if line.strip()]
        if not lines:
            continue
        pipe = [i for i, line in enumerate(lines) if line.lstrip().startswith("|")]
        if pipe:
            first = pipe[0]
            if first:
                blocks.append(("heading", " ".join(lines[:first]).strip(), None))
            grid = _grid_from_pipe_table(lines[first:])
            blocks.append(("table", grid.to_markdown(), grid))
        else:
            blocks.append(("text", " ".join(line.strip() for line in lines), None))
    return blocks


def synthetic_items(pages: Sequence[Mapping[str, Any]]) -> list[Item]:
    """Serialise one synthetic document's pages into chunker items.

    ``Item.page`` is one-based, as Docling records it, so RI #3's
    :func:`~aieng.advanced_rag.retrieval.filings.chunk_pages` maps it back to the
    zero-based page number the questions cite.
    """
    items: list[Item] = []
    cursor = 0
    for page in sorted(pages, key=lambda p: int(p["page_num"])):
        # Each synthetic page is a separate excerpt, so a table title on one page
        # must not become the section heading of text on the next.
        heading = ""
        for kind, text, grid in page_blocks(str(page["text"])):
            if kind == "heading":
                # Carried on the table item instead of emitted as an item: as an
                # item it would be absorbed into the preceding text chunk, which
                # would then claim the table's page without holding the table.
                heading = text
                continue
            items.append(
                Item(
                    kind=kind,
                    text=text,
                    start=cursor,
                    end=cursor + len(text),
                    page=int(page["page_num"]) + 1,
                    grid=grid,
                    heading=heading,
                )
            )
            cursor += len(text) + len(SEPARATOR)
    return items


def chunk_synthetic(pages_path: Path = SYNTHETIC_PAGES, *, max_chars: int = MAX_CHARS) -> dict[str, FilingChunks]:
    """Chunk every synthetic document with RI #3's table-aware chunker."""
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for line in pages_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            by_doc.setdefault(record["doc_name"], []).append(record)
    filings: dict[str, FilingChunks] = {}
    for doc_name, pages in sorted(by_doc.items()):
        items = synthetic_items(pages)
        chunks = table_aware_chunks(doc_name, items, max_chars=max_chars)
        filings[doc_name] = FilingChunks(doc_name, chunks, chunk_pages(chunks, items), items)
    return filings


def synthetic_meta(pages_path: Path = SYNTHETIC_PAGES) -> dict[str, FilingMeta]:
    """Return each synthetic document's metadata from its page records."""
    meta: dict[str, FilingMeta] = {}
    for line in pages_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["doc_name"] not in meta:
                kind = {"10k": "10-K", "10q": "10-Q", "8k": "8-K"}.get(r["doc_type"], r["doc_type"])
                meta[r["doc_name"]] = FilingMeta(r["company"], kind, f"FY{r['doc_period']}")
    return meta


# ------------------------------------------------------------------- real filings


def chunk_real(root: Path, *, max_chars: int = MAX_CHARS) -> dict[str, FilingChunks]:
    """Chunk every filing RI #3 ingested under ``root``.

    Raises
    ------
    FileNotFoundError
        When RI #3's ingestion has not been run.
    """
    from aieng.advanced_rag.retrieval.filings import chunk_filing, load_document  # noqa: PLC0415

    folders = {path.parent.name: path.parent for path in sorted(Path(root).glob("*/ingestion.json"))}
    if not folders:
        raise FileNotFoundError(
            f"no ingested filings under {root}; run "
            "implementations/table_structured_reasoning/ingest_financebench.py first"
        )
    return {
        doc: chunk_filing(doc, load_document(folder), strategy="table_aware", max_chars=max_chars)
        for doc, folder in folders.items()
    }


def default_ingestion_root() -> Path:
    """Return where RI #3's ingestion script writes section folders."""
    from aieng.advanced_rag.cache.paths import root as cache_root  # noqa: PLC0415

    return Path(cache_root()) / "ingestion" / "financebench"


# ---------------------------------------------------------------------- passages


def filings_to_passages(
    filings: Mapping[str, FilingChunks], meta: Mapping[str, FilingMeta]
) -> tuple[list[Passage], dict[str, tuple[str, ...]]]:
    """Turn chunks into RI #2 passages and record the page keys each covers."""
    passages: list[Passage] = []
    support: dict[str, tuple[str, ...]] = {}
    for doc_name in sorted(filings):
        filing = filings[doc_name]
        info = meta.get(doc_name) or meta_from_name(doc_name)
        items_by_start = sorted(filing.items, key=lambda i: i.start)
        for chunk in filing.chunks:
            heading = next((i.heading for i in items_by_start if i.start <= chunk.start < i.end + 2), "")
            passages.append(Passage(chunk.chunk_id, info.title(heading), chunk.text))
            support[chunk.chunk_id] = tuple(page_key(doc_name, p) for p in sorted(filing.pages[chunk.chunk_id]))
    return passages, support


def passages_digest(passages: Iterable[Passage]) -> str:
    """Return a digest of passage identifiers and text, the vector cache identity."""
    h = hashlib.sha256()
    for p in passages:
        for part in (p.passage_id, p.title, p.text):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
    return h.hexdigest()


# --------------------------------------------------------------------- questions


def multihop_questions(path: Path) -> list[dict[str, Any]]:
    """Read a multi-hop question file in the FinanceBench-extension schema."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append(
                {
                    "question_id": r["financebench_id"],
                    "question": r["question"],
                    "answer": r["answer"],
                    "supporting_ids": tuple(
                        dict.fromkeys(page_key(e["doc_name"], e["evidence_page_num"]) for e in r["evidence"])
                    ),
                    "category": r.get("multihop_type") or "multihop",
                    "answerable": bool(r.get("answerable", True)),
                }
            )
    return rows


def original_questions(path: Path | None = None) -> list[dict[str, Any]]:
    """Read FinanceBench's 150 single-filing questions through RI #3's loader."""
    from aieng.advanced_rag.corpora.financebench import load_queries  # noqa: PLC0415

    return [
        {
            "question_id": q.query_id,
            "question": q.question,
            "answer": q.answer,
            "supporting_ids": tuple(page_key(q.doc_id, p) for p in q.gold_pages),
            "category": "single-filing",
            "answerable": True,
        }
        for q in load_queries(path)
    ]


def file_digest(path: Path) -> str:
    """Return a file's SHA-256."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


__all__ = [
    "CORPORA",
    "DATA_DIR",
    "SYNTHETIC_PAGES",
    "SYNTHETIC_QUESTIONS",
    "FilingMeta",
    "chunk_real",
    "chunk_synthetic",
    "default_ingestion_root",
    "file_digest",
    "filings_to_passages",
    "meta_from_name",
    "multihop_questions",
    "original_questions",
    "page_blocks",
    "page_key",
    "passages_digest",
    "synthetic_items",
    "synthetic_meta",
]
