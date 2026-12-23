"""Fill evidence_text_full_page and doc_link in financebench_multihop_real_evidence.jsonl
from the PatronusAI/financebench dataset itself (streams it; nothing is saved besides the output file).

    pip install datasets
    python attach_full_pages.py financebench_multihop_real_evidence.jsonl
"""

import json
import sys

from datasets import load_dataset


src = sys.argv[1] if len(sys.argv) > 1 else "financebench_multihop_real_evidence.jsonl"
dst = src.replace(".jsonl", "_full.jsonl")

fb = load_dataset("PatronusAI/financebench", split="train")
pages, links = {}, {}
for row in fb:
    links[row["doc_name"]] = row["doc_link"]
    for ev in row["evidence"]:
        pages[(ev["doc_name"], ev["evidence_page_num"])] = ev["evidence_text_full_page"]

missing = 0
with open(src) as f, open(dst, "w") as out:
    for line in f:
        r = json.loads(line)
        for ev in r["evidence"]:
            ev["evidence_text_full_page"] = pages.get((ev["doc_name"], ev["evidence_page_num"]))
            missing += ev["evidence_text_full_page"] is None
        r["doc_link"] = " | ".join(links.get(d.strip(), "") for d in r["doc_name"].split("|"))
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"wrote {dst}; missing pages: {missing}")
