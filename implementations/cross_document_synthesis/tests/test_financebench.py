"""FinanceBench corpora: synthetic ingestion, page-level judgments, and scoring."""

import json
from pathlib import Path

import pytest
from synthesis_lab import financebench as fb
from synthesis_lab.corpora import Question, load_corpus
from synthesis_lab.evaluation import figures, numeric_recall, paired_comparison, question_scores, summarize


@pytest.fixture(scope="module")
def synthetic():
    return load_corpus("financebench-synthetic", Path("unused"))


def _row(qid, *, ranked=(), generation=(), answer="", abstained=False):
    return {
        "question_id": qid,
        "answer": answer,
        "abstained": abstained,
        "retrieved_ids": list(ranked),
        "generation_ids": list(generation),
        "citation_ids": list(generation[:1]),
    }


# ----------------------------------------------------------------- synthetic corpus


def test_synthetic_corpus_covers_every_gold_page(synthetic):
    assert len(synthetic.questions) == 38
    assert synthetic.provenance["uncovered_questions"] == []
    covered = {key for keys in synthetic.support_map.values() for key in keys}
    for q in synthetic.questions:
        assert set(q.supporting_ids) <= covered, q.question_id
    assert len({p.passage_id for p in synthetic.passages}) == len(synthetic.passages)
    assert set(synthetic.support_map) == {p.passage_id for p in synthetic.passages}


def test_unanswerable_rows_keep_their_flag(synthetic):
    flags = {q.question_id: q.answerable for q in synthetic.questions}
    assert sum(not v for v in flags.values()) == 3
    assert all(q.category == "unanswerable" for q in synthetic.questions if not q.answerable)


def test_passage_titles_carry_filing_identity(synthetic):
    income = next(p for p in synthetic.passages if p.passage_id == "NORTHWIND_2023_10K::0001")
    assert income.title.startswith("Northwind Robotics 10-K FY2023: ")
    assert "| Net revenue | 2,905 | 2,385 |" in income.text
    assert synthetic.support_map[income.passage_id] == ("NORTHWIND_2023_10K#47",)


def test_table_titles_do_not_leak_pages_into_text_chunks(synthetic):
    # A table's title rides on the table chunk, so the text chunk before it must
    # not claim the table's page.
    first = synthetic.support_map["NORTHWIND_2023_10K::0000"]
    assert "NORTHWIND_2023_10K#47" not in first


def test_page_blocks_split_heading_text_and_table():
    page = "Intro paragraph\nwrapped.\n\nTABLE TITLE\n| Item | 2023 |\n|---|---|\n| Revenue | 10 |"
    blocks = fb.page_blocks(page)
    assert [b[0] for b in blocks] == ["text", "heading", "table"]
    assert blocks[0][1] == "Intro paragraph wrapped."
    grid = blocks[2][2]
    assert grid.header_rows == [0]
    assert grid.row_label(1) == "Revenue"


def test_split_table_repeats_header_and_heading():
    rows = "\n".join(f"| Line item {i:03d} with a long label | {i},000 | {i},500 |" for i in range(60))
    page = {"page_num": 4, "text": f"BIG TABLE (in millions)\n| Item | 2023 | 2022 |\n|---|---|---|\n{rows}"}
    items = fb.synthetic_items([page])
    chunks = fb.table_aware_chunks("DOC", items, max_chars=600)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("BIG TABLE (in millions)\n| Item | 2023 | 2022 |")
    pages = fb.chunk_pages(chunks, items)
    assert all(p == frozenset({4}) for p in pages.values())


def test_meta_from_name():
    assert fb.meta_from_name("COCACOLA_2022_10K") == fb.FilingMeta("Cocacola", "10-K", "FY2022")
    assert fb.meta_from_name("AMCOR_2023Q4_EARNINGS").doc_type == "earnings"
    assert fb.meta_from_name("AMCOR_2023Q4_EARNINGS").period == "FY2023Q4"
    assert fb.meta_from_name("JOHNSON_JOHNSON_2023_8K_dated-2023-08-30").company == "Johnson Johnson"


def test_real_corpus_requires_ri3_ingestion(tmp_path):
    with pytest.raises(FileNotFoundError, match="ingest_financebench"):
        load_corpus("financebench", tmp_path, financebench_root=tmp_path)


def test_extra_question_files_report_uncovered_pages(tmp_path):
    record = {
        "financebench_id": "extra_00001",
        "question": "Q?",
        "answer": "A",
        "evidence": [{"doc_name": "NOT_IN_CORPUS_2022_10K", "evidence_page_num": 3}],
        "multihop_type": "bridge_entity",
        "answerable": True,
    }
    path = tmp_path / "extra.jsonl"
    path.write_text(json.dumps(record) + "\n")
    corpus = load_corpus("financebench-synthetic", tmp_path, multihop_files=[path])
    assert corpus.provenance["uncovered_questions"] == ["extra_00001"]
    assert "extra.jsonl" in corpus.provenance["multihop_files"]
    assert len(corpus.questions) == 38


def test_original_questions_map_gold_pages(tmp_path):
    record = {
        "financebench_id": "financebench_id_00001",
        "question": "Capex?",
        "answer": "$1577.00",
        "doc_name": "3M_2018_10K",
        "question_type": "metrics-generated",
        "evidence": [{"doc_name": "3M_2018_10K", "evidence_page_num": 59, "evidence_text": "x"}],
    }
    path = tmp_path / "open.jsonl"
    path.write_text(json.dumps(record) + "\n")
    (row,) = fb.original_questions(path)
    assert row["supporting_ids"] == ("3M_2018_10K#59",)
    assert row["category"] == "single-filing"


# ---------------------------------------------------------------------- scoring

SUPPORT = {"A::0": ("A#1",), "A::1": ("A#1",), "B::0": ("B#7", "B#8"), "C::0": ("C#2",)}
TWO_HOP = Question("q1", "Q?", ("Revenue rose 21.8% to $2,905M.",), ("A#1", "B#7"), "bridge_entity")


def test_page_level_recall_credits_any_chunk_of_a_gold_page():
    row = _row("q1", ranked=["A::1", "C::0", "B::0"], generation=["A::1", "B::0"], answer="Up 21.8% to 2,905")
    scores = question_scores(TWO_HOP, row, SUPPORT)
    assert scores["recall_at_5"] == 1.0
    assert scores["all_supports_at_5"] == 1.0
    assert scores["generation_all_supports"] == 1.0
    assert scores["numeric_recall"] == 1.0
    assert scores["abstention_correct"] == 1.0


def test_page_level_recall_counts_missing_hops():
    row = _row("q1", ranked=["A::0", "A::1", "C::0"], generation=["A::0"])
    scores = question_scores(TWO_HOP, row, SUPPORT)
    assert scores["recall_at_5"] == 0.5
    assert scores["all_supports_at_5"] == 0.0


def test_unanswerable_questions_reward_abstention():
    q = Question("q2", "Q?", ("Not answerable from the corpus.",), ("C#2",), "unanswerable", answerable=False)
    declined = question_scores(q, _row("q2", abstained=True), SUPPORT)
    answered = question_scores(q, _row("q2", answer="$45M"), SUPPORT)
    assert declined["exact_match"] == declined["numeric_recall"] == declined["abstention_correct"] == 1.0
    assert answered["exact_match"] == answered["numeric_recall"] == answered["abstention_correct"] == 0.0


def test_scores_without_support_map_are_unchanged():
    q = Question("m1", "Q?", ("Paris",), ("p1",), "2-hop")
    scores = question_scores(q, _row("m1", ranked=["p1"], generation=["p1"], answer="Paris"))
    assert "numeric_recall" not in scores and "abstention_correct" not in scores
    assert scores["exact_match"] == 1.0 and scores["recall_at_5"] == 1.0


def test_summary_and_paired_comparison_use_page_judgments():
    arm = [_row("q1", ranked=["A::0", "B::0"], generation=["A::0", "B::0"], answer="21.8% and 2,905")]
    control = [_row("q1", ranked=["C::0"], generation=["C::0"], answer="no idea")]
    summary = summarize([TWO_HOP], arm, SUPPORT)["overall"]["metrics"]
    assert summary["all_supports_at_5"] == 1.0 and summary["numeric_recall"] == 1.0
    paired = paired_comparison([TWO_HOP], arm, control, samples=10, support_map=SUPPORT)
    assert paired["quality_metric"] == "numeric_recall"
    assert paired["differences"]["numeric_recall"]["mean"] == 1.0


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        ("$1,577 million", "$1577.00", 1.0),
        ("about 3.4x", "3.36x", 1.0),
        ("3x", "3.36x", 0.0),
        ("an outflow of 5,944", "(5,944)", 1.0),
        ("18.04%", "18.0%", 1.0),
        ("19%", "18.0%", 0.0),
        ("FY2022 revenue of 43,004", "Revenue fell to $43,004M in FY2022", 1.0),
    ],
)
def test_numeric_recall(prediction, reference, expected):
    assert numeric_recall(prediction, reference) == expected


def test_figures_skip_years_and_letter_glued_numbers():
    assert figures("In 2023 and FY2022 the margin was 18.0% on 2,905") == [(18.0, 1), (2905.0, 0)]
    assert numeric_recall("anything", "Copperline Materials Corp.") is None
