"""FinanceBench corpora for RI #2: real filings, synthetic filings, or both.

RI #2's methods see passages and question text only. This module builds both
from FinanceBench and from the committed synthetic set, so the multi-hop methods
run over financial filings instead of Wikipedia paragraphs.

Real filings come from one of two sources:

- ``ingested``: the section folders RI #3's ``ingest_financebench.py`` writes
  from all 84 PDFs (about 11,700 pages). Each filing is chunked with RI #3's
  table-aware chunker, so a split table repeats its header rows. This is the
  realistic setting: every page of every filing competes for retrieval.
- ``evidence-pages``: the full text of the pages FinanceBench cites as
  evidence (about 170), read from the pinned annotation file RI #3 already
  downloads. Needs no PDF download or Docling run, so it is a quick start, but
  every page in it is a gold page for some question and the rest of each
  filing is missing, so retrieval scores are optimistic. The page text is
  unstructured PDF text, so it is chunked into plain overlapping windows.

``auto`` uses ``ingested`` when the section folders exist and falls back to
``evidence-pages`` with a warning. The source is recorded in the corpus
provenance, so reports from the two never compare as the same experiment.

Synthetic filings ship in ``data/financebench_synthetic/``. They are paginated
text with pipe tables, so they skip Docling: each page becomes the items
``serialise`` would produce and RI #3's table-aware chunker runs over them.

Judgments are page-level. Every question set cites evidence as
``(doc_name, zero-based page)`` and one page can be split across several
chunks, so ``supporting_ids`` are page keys such as ``COCACOLA_2022_10K#62`` and
:attr:`synthesis_lab.corpora.Corpus.support_map` records the page keys each
passage covers. :func:`synthesis_lab.evaluation.question_scores` scores
retrieval by page through that map.

Question categories name their source so results break down by it:
``single-filing:<question_type>`` for FinanceBench's 150 questions,
``real:<type>`` for the real-evidence multi-hop set, and ``synthetic:<type>``
for the synthetic set, where ``<type>`` is the row's ``multihop_type``.

Licence: FinanceBench is CC BY-NC 4.0. Its filings and annotations are read
from the local cache and never written into the repository by this module.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aieng.advanced_rag.corpora.chunking import chunk_document
from aieng.advanced_rag.corpora.musique import Passage
from aieng.advanced_rag.retrieval.chunkers import Item, table_aware_chunks
from aieng.advanced_rag.retrieval.filings import FilingChunks, chunk_pages
from aieng.advanced_rag.retrieval.tables import TableGrid


LAB_DATA = Path(__file__).resolve().parent.parent / "data"
DATA_DIR = LAB_DATA / "financebench_synthetic"
SYNTHETIC_PAGES = DATA_DIR / "corpus_pages.jsonl"
SYNTHETIC_QUESTIONS = DATA_DIR / "questions.jsonl"
REAL_MULTIHOP = LAB_DATA / "financebench" / "financebench_multihop_real_evidence.jsonl"
MAX_CHARS = 1200
OVERLAP_CHARS = 200
SEPARATOR = "\n\n"
CORPORA = ("financebench", "financebench-synthetic", "financebench-plus")
SOURCES = ("auto", "ingested", "evidence-pages")

_DOC_TYPE = re.compile(r"_(\d{4})(Q\d)?_(10K|10Q|8K|EARNINGS)", re.IGNORECASE)
_TYPE_LABEL = {"10k": "10-K", "10q": "10-Q", "8k": "8-K", "earnings": "earnings"}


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
    year, quarter, kind = match.group(1), match.group(2), match.group(3).lower()
    return FilingMeta(company, _TYPE_LABEL[kind], f"FY{year}{quarter or ''}")


def _meta(record: Mapping[str, Any]) -> FilingMeta:
    kind = str(record.get("doc_type", ""))
    return FilingMeta(str(record["company"]), _TYPE_LABEL.get(kind.lower(), kind), f"FY{record.get('doc_period', '')}")


def document_meta(path: Path) -> dict[str, FilingMeta]:
    """Read FinanceBench's document information file into filing metadata."""
    meta = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            meta[record["doc_name"]] = _meta(record)
    return meta


@dataclass(frozen=True)
class PassageSpec:
    """One chunk before it becomes a passage: where it came from and its text."""

    doc_name: str
    chunk_id: str
    heading: str
    text: str
    pages: tuple[int, ...]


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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def chunk_synthetic(pages_path: Path = SYNTHETIC_PAGES, *, max_chars: int = MAX_CHARS) -> dict[str, FilingChunks]:
    """Chunk every synthetic document with RI #3's table-aware chunker."""
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for record in _read_jsonl(pages_path):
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
    for record in _read_jsonl(pages_path):
        meta.setdefault(record["doc_name"], _meta(record))
    return meta


# ------------------------------------------------------------------- real filings


def default_ingestion_root() -> Path:
    """Return where RI #3's ingestion script writes section folders."""
    from aieng.advanced_rag.cache.paths import root as cache_root  # noqa: PLC0415

    return Path(cache_root()) / "ingestion" / "financebench"


def has_ingestion(root: Path) -> bool:
    """Return whether ``root`` holds at least one RI #3 section folder."""
    return any(Path(root).glob("*/ingestion.json"))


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


def fetch_annotations(dest: Path | None = None) -> tuple[Path, Path]:
    """Download and verify FinanceBench's question and document files only.

    Uses the same pinned, digest-checked sources as RI #3, without the PDFs.
    """
    from aieng.advanced_rag.corpora.financebench import (  # noqa: PLC0415
        FINANCEBENCH_DOCUMENT_INFORMATION,
        FINANCEBENCH_OPEN_SOURCE,
    )
    from aieng.advanced_rag.corpora.sources import cache_dir, fetch  # noqa: PLC0415

    root = cache_dir(dest)
    return fetch(FINANCEBENCH_OPEN_SOURCE, dest=root), fetch(FINANCEBENCH_DOCUMENT_INFORMATION, dest=root)


def clean_page(text: str) -> str:
    """Collapse PDF-extraction padding so a window holds text, not whitespace.

    FinanceBench's page text keeps the PDF's runs of spaces and dot leaders
    ("Net income........ 629,551"); they would fill much of a 1,200-character
    window. Line breaks are kept, since they separate table cells.
    """
    text = re.sub(r"\.{4,}", " ", text)
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def evidence_pages(open_source: Path) -> dict[tuple[str, int], str]:
    """Return the cleaned text of every page FinanceBench cites, keyed by page."""
    pages: dict[tuple[str, int], str] = {}
    for record in _read_jsonl(open_source):
        for ev in record["evidence"]:
            text = clean_page(ev.get("evidence_text_full_page") or "")
            if text:
                pages[(ev["doc_name"], int(ev["evidence_page_num"]))] = text
    return pages


def specs_from_evidence(
    pages: Mapping[tuple[str, int], str], *, max_chars: int = MAX_CHARS, overlap_chars: int = OVERLAP_CHARS
) -> list[PassageSpec]:
    """Chunk evidence pages into plain windows, one page per chunk.

    Each page is chunked on its own, so every chunk covers exactly one page.
    """
    specs: list[PassageSpec] = []
    for (doc_name, page), text in sorted(pages.items()):
        windows = chunk_document(f"{doc_name}::p{page:03d}", text, chunk_chars=max_chars, overlap_chars=overlap_chars)
        specs.extend(
            PassageSpec(doc_name, w.chunk_id, f"page {page + 1}", text[w.start : w.end], (page,)) for w in windows
        )
    return specs


# ---------------------------------------------------------------------- passages


def specs_from_filings(filings: Mapping[str, FilingChunks]) -> list[PassageSpec]:
    """Return a spec per table-aware chunk, with its section heading and pages."""
    specs: list[PassageSpec] = []
    for doc_name in sorted(filings):
        filing = filings[doc_name]
        items = sorted(filing.items, key=lambda i: i.start)
        for chunk in filing.chunks:
            heading = next((i.heading for i in items if i.start <= chunk.start < i.end + len(SEPARATOR)), "")
            specs.append(
                PassageSpec(doc_name, chunk.chunk_id, heading, chunk.text, tuple(sorted(filing.pages[chunk.chunk_id])))
            )
    return specs


def build_passages(
    specs: Iterable[PassageSpec], meta: Mapping[str, FilingMeta]
) -> tuple[list[Passage], dict[str, tuple[str, ...]]]:
    """Turn specs into RI #2 passages and record the page keys each covers."""
    passages: list[Passage] = []
    support: dict[str, tuple[str, ...]] = {}
    for spec in specs:
        info = meta.get(spec.doc_name) or meta_from_name(spec.doc_name)
        passages.append(Passage(spec.chunk_id, info.title(spec.heading), spec.text))
        support[spec.chunk_id] = tuple(page_key(spec.doc_name, p) for p in spec.pages)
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


def _source_label(record: Mapping[str, Any]) -> str:
    return "synthetic" if "SYNTHETIC" in str(record.get("dataset_subset_label", "")).upper() else "real"


def multihop_questions(path: Path) -> list[dict[str, Any]]:
    """Read a multi-hop question file in the FinanceBench-extension schema.

    The category is ``<source>:<multihop_type>``, where the source comes from
    ``dataset_subset_label``: ``synthetic`` for the synthetic set, else ``real``.
    """
    rows = []
    for r in _read_jsonl(path):
        rows.append(
            {
                "question_id": r["financebench_id"],
                "question": r["question"],
                "answer": r["answer"],
                "supporting_ids": tuple(
                    dict.fromkeys(page_key(e["doc_name"], e["evidence_page_num"]) for e in r["evidence"])
                ),
                "category": f"{_source_label(r)}:{r.get('multihop_type') or 'multihop'}",
                "answerable": bool(r.get("answerable", True)),
            }
        )
    return rows


def original_questions(path: Path) -> list[dict[str, Any]]:
    """Read FinanceBench's 150 single-filing questions from the annotation file.

    The category is ``single-filing:<question_type>`` (domain-relevant,
    metrics-generated, or novel-generated), so a per-category slice samples all
    three kinds. Evidence page numbers are already zero-based.
    """
    return [
        {
            "question_id": r["financebench_id"],
            "question": r["question"],
            "answer": str(r["answer"]),
            "supporting_ids": tuple(
                dict.fromkeys(page_key(e["doc_name"], e["evidence_page_num"]) for e in r["evidence"])
            ),
            "category": f"single-filing:{r.get('question_type') or 'unknown'}",
            "answerable": True,
        }
        for r in _read_jsonl(path)
    ]


def file_digest(path: Path) -> str:
    """Return a file's SHA-256."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------- build


@dataclass(frozen=True)
class FinanceBenchBuild:
    """Passages, page map, question rows, and provenance for one corpus."""

    passages: list[Passage]
    support: dict[str, tuple[str, ...]]
    rows: list[dict[str, Any]]
    provenance: dict[str, Any]


def resolve_source(source: str, root: Path) -> str:
    """Resolve ``auto`` to ``ingested`` or ``evidence-pages``."""
    if source not in SOURCES:
        raise ValueError(f"unknown FinanceBench source {source!r}; choose from {SOURCES}")
    if source != "auto":
        return source
    if has_ingestion(root):
        return "ingested"
    warnings.warn(
        f"no RI #3 section folders under {root}; using FinanceBench's evidence pages only. "
        "Every page in that corpus is a gold page for some question, so retrieval scores "
        "are optimistic. Run ingest_financebench.py for the full filings.",
        stacklevel=3,
    )
    return "evidence-pages"


def build(
    name: str,
    *,
    source: str = "auto",
    financebench_root: Path | None = None,
    multihop_files: Sequence[Path] | None = None,
    open_source: Path | None = None,
    document_information: Path | None = None,
) -> FinanceBenchBuild:
    """Assemble passages, page map, and questions for a FinanceBench corpus.

    ``multihop_files`` of None means the defaults: the real-evidence multi-hop set
    for corpora with real filings, when its file exists. Pass an explicit list,
    possibly empty, to replace them. ``open_source`` and
    ``document_information`` override the downloaded annotation files.
    """
    if name not in CORPORA:
        raise ValueError(f"unknown FinanceBench corpus {name!r}; choose from {CORPORA}")
    real = name in ("financebench", "financebench-plus")
    specs: list[PassageSpec] = []
    meta: dict[str, FilingMeta] = {}
    rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {"judgment": "page"}
    if real:
        root = financebench_root or default_ingestion_root()
        resolved = resolve_source(source, root)
        if resolved == "ingested" and not has_ingestion(root):
            raise FileNotFoundError(
                f"no ingested filings under {root}; run "
                "implementations/table_structured_reasoning/ingest_financebench.py first"
            )
        if open_source is None or document_information is None:
            fetched = fetch_annotations()
            open_source = open_source or fetched[0]
            document_information = document_information or fetched[1]
        meta.update(document_meta(document_information))
        if resolved == "ingested":
            specs += specs_from_filings(chunk_real(root))
            provenance["real_chunking"] = f"table_aware/{MAX_CHARS}"
        else:
            specs += specs_from_evidence(evidence_pages(open_source))
            provenance["real_chunking"] = f"plain/{MAX_CHARS}/{OVERLAP_CHARS}"
        rows += original_questions(open_source)
        from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_COMMIT  # noqa: PLC0415

        provenance.update(financebench_source=resolved, financebench_commit=FINANCEBENCH_COMMIT)
        provenance["financebench_questions_sha256"] = file_digest(open_source)
    if name in ("financebench-synthetic", "financebench-plus"):
        filings = chunk_synthetic()
        specs += specs_from_filings(filings)
        meta.update(synthetic_meta())
        rows += multihop_questions(SYNTHETIC_QUESTIONS)
        provenance["synthetic_chunking"] = f"table_aware/{MAX_CHARS}"
        provenance["synthetic_pages_sha256"] = file_digest(SYNTHETIC_PAGES)
        provenance["synthetic_questions_sha256"] = file_digest(SYNTHETIC_QUESTIONS)
    if multihop_files is None:
        multihop_files = [REAL_MULTIHOP] if real and REAL_MULTIHOP.exists() else []
    for path in multihop_files:
        rows += multihop_questions(path)
        provenance.setdefault("multihop_files", {})[Path(path).name] = file_digest(path)
    passages, support = build_passages(specs, meta)
    return FinanceBenchBuild(passages, support, rows, provenance)


__all__ = [
    "CORPORA",
    "DATA_DIR",
    "REAL_MULTIHOP",
    "SOURCES",
    "SYNTHETIC_PAGES",
    "SYNTHETIC_QUESTIONS",
    "FilingMeta",
    "FinanceBenchBuild",
    "PassageSpec",
    "build",
    "build_passages",
    "chunk_real",
    "chunk_synthetic",
    "clean_page",
    "default_ingestion_root",
    "document_meta",
    "evidence_pages",
    "fetch_annotations",
    "file_digest",
    "has_ingestion",
    "meta_from_name",
    "multihop_questions",
    "original_questions",
    "page_blocks",
    "page_key",
    "passages_digest",
    "resolve_source",
    "specs_from_evidence",
    "specs_from_filings",
    "synthetic_items",
    "synthetic_meta",
]
