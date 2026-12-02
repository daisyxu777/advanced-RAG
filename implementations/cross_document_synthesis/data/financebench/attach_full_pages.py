"""Fill in full page text and document links for a multi-hop question file.

The real-evidence multi-hop set stores short evidence excerpts. This writes a
copy with ``evidence_text_full_page`` and ``doc_link`` filled from FinanceBench's
pinned, digest-checked annotation files, the same ones RI #3 and
``synthesis_lab.financebench`` read. From the repository root, with
``PYTHONPATH=aieng-advanced-rag:implementations/cross_document_synthesis``, run
this script with the question file as its argument (default: the real-evidence
set beside it).

The output, ``<input>_full.jsonl``, quotes FinanceBench pages under CC BY-NC 4.0
and is not committed. RI #2's loader does not need it: it reads page text from
the annotation cache directly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from synthesis_lab.financebench import fetch_annotations


def attach(src: Path) -> tuple[Path, int]:
    """Write ``<src>_full.jsonl`` and return its path and the missing-page count."""
    open_source, information = fetch_annotations()
    pages: dict[tuple[str, int], str] = {}
    for line in open_source.read_text(encoding="utf-8").splitlines():
        for ev in json.loads(line)["evidence"]:
            pages[(ev["doc_name"], int(ev["evidence_page_num"]))] = ev["evidence_text_full_page"]
    links = {
        record["doc_name"]: record["doc_link"]
        for record in map(json.loads, information.read_text(encoding="utf-8").splitlines())
    }
    dst = src.with_name(src.stem + "_full.jsonl")
    missing = 0
    with src.open(encoding="utf-8") as f, dst.open("w", encoding="utf-8") as out:
        for line in f:
            row = json.loads(line)
            for ev in row["evidence"]:
                ev["evidence_text_full_page"] = pages.get((ev["doc_name"], int(ev["evidence_page_num"])))
                missing += ev["evidence_text_full_page"] is None
            row["doc_link"] = " | ".join(links.get(d.strip(), "") for d in row["doc_name"].split("|"))
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dst, missing


if __name__ == "__main__":
    default = Path(__file__).with_name("financebench_multihop_real_evidence.jsonl")
    path, missing = attach(Path(sys.argv[1]) if len(sys.argv) > 1 else default)
    print(f"wrote {path}; missing pages: {missing}")
