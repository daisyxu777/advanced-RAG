# Synthetic FinanceBench multi-hop set

Original, fictional filings and questions for testing multi-hop retrieval over
financial documents. Nothing here is derived from FinanceBench's filings or
annotations, so it is committed; the schema matches FinanceBench's so the rows
load next to the original questions.

| File | Contents |
| --- | --- |
| `corpus_pages.jsonl` | 11 filings from 6 fictional companies (10-K, 10-Q, 8-K, earnings), 44 pages, one record per page |
| `questions.jsonl` | 38 questions; 30 need two to four filings, 8 need several pages of one filing, 3 are unanswerable |

Each question carries `multihop_type` (bridge entity, temporal, conflicting
sources, guidance vs actual, cross-company comparison, counterparty
reconciliation, multi-page compute, aggregation, unanswerable), `sub_questions`,
and `answerable`. Evidence entries cite `(doc_name, evidence_page_num)`, which RI
#2 judges at page level.

Some documents disagree on purpose: a restated prior-year figure, an announced
versus final deal price, preliminary versus audited sales, GAAP versus non-GAAP
guidance, and a loan margin stated only in the 8-K. Every answer was computed in
code from the page figures.

`synthesis_lab.financebench` reads both files; see the RI #2 README for how to run
them.
