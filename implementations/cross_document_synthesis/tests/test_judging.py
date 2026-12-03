"""Judged answer correctness: case planning, sidecar caching, and scoring."""

import json
from pathlib import Path

import pytest
from synthesis_lab import judging
from synthesis_lab.corpora import load_corpus
from synthesis_lab.evaluation import paired_comparison, question_scores, summarize


@pytest.fixture(scope="module")
def corpus():
    return load_corpus("financebench-synthetic", Path("unused"))


class FakeJudge:
    """Reply with a fixed verdict per question and count the calls."""

    def __init__(self, correct=True, grounded=True, fail=()):
        self.correct, self.grounded, self.fail = correct, grounded, set(fail)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if any(f in prompt for f in self.fail):
            raise RuntimeError("proxy error")
        verdict = {"correct": self.correct, "grounded": self.grounded, "abstained": False, "reason": "ok"}
        return json.dumps(verdict)


def _record(q, corpus, *, answer="An answer", abstained=False, n=7):
    ids = [p.passage_id for p in corpus.passages[:n]]
    return {
        "question_id": q.question_id,
        "answer": "" if abstained else answer,
        "abstained": abstained,
        "retrieved_ids": ids,
        "generation_ids": ids[:5],
        "citation_ids": ids[:1],
    }


def _pick(corpus):
    answerable = [q for q in corpus.questions if q.answerable]
    unanswerable = [q for q in corpus.questions if not q.answerable]
    return answerable, unanswerable


def test_abstentions_are_decided_without_a_judge_call(corpus):
    (a, *_), (u, *_) = _pick(corpus)
    cases, decided = judging.plan_cases(
        corpus, [_record(a, corpus, abstained=True), _record(u, corpus, abstained=True)]
    )
    assert cases == []
    assert decided[a.question_id].correct is False
    assert decided[u.question_id].correct is True
    assert all(v.abstained and v.grounded for v in decided.values())


def test_answered_cases_carry_the_readers_passages(corpus):
    (a, *_), _ = _pick(corpus)
    (case,), decided = judging.plan_cases(corpus, [_record(a, corpus)])
    assert decided == {}
    assert case.reference == a.answers[0]
    assert len(case.evidence) == judging.EVIDENCE_BUDGET
    first = corpus.passages[0]
    assert case.evidence[0].text == f"{first.title}\n{first.text}"
    assert case.evidence[0].provenance.chunk_id == first.passage_id


def test_judge_report_caches_verdicts_and_forces_unanswerable_answers_wrong(tmp_path, corpus):
    answerable, unanswerable = _pick(corpus)
    records = [_record(answerable[0], corpus), _record(answerable[1], corpus, abstained=True)]
    records.append(_record(unanswerable[0], corpus, answer="$45M"))
    report = tmp_path / "dense.json"
    judge = FakeJudge(correct=True)
    verdicts = judging.judge_report(corpus, records, judge, report, model="judge-a")
    assert len(judge.prompts) == 2  # the abstention needs no call
    assert verdicts[answerable[0].question_id]["correct"] is True
    assert verdicts[answerable[1].question_id]["correct"] is False
    assert verdicts[unanswerable[0].question_id]["correct"] is False
    settings, stored = judging.read_sidecar(report)
    assert settings == judging.judge_settings("judge-a")
    assert stored == verdicts

    again = FakeJudge()
    judging.judge_report(corpus, records, again, report, model="judge-a")
    assert again.prompts == []

    other_model = FakeJudge()
    judging.judge_report(corpus, records, other_model, report, model="judge-b")
    assert len(other_model.prompts) == 2


def test_failed_calls_stay_unjudged_until_retried(tmp_path, corpus):
    answerable, _ = _pick(corpus)
    records = [_record(answerable[0], corpus), _record(answerable[1], corpus)]
    report = tmp_path / "decomp.json"
    flaky = FakeJudge(fail=[answerable[1].question])
    verdicts = judging.judge_report(corpus, records, flaky, report, model="judge-a")
    assert answerable[1].question_id not in verdicts
    with pytest.raises(ValueError, match="no verdict"):
        judging.with_verdicts(records, verdicts)
    retry = FakeJudge()
    verdicts = judging.judge_report(corpus, records, retry, report, model="judge-a")
    assert len(retry.prompts) == 1
    assert len(judging.with_verdicts(records, verdicts)) == 2


def test_judged_rows_add_correctness_to_scores_and_comparisons(tmp_path, corpus):
    answerable, unanswerable = _pick(corpus)
    questions = [answerable[0], answerable[1], unanswerable[0]]
    arm = [
        _record(answerable[0], corpus),
        _record(answerable[1], corpus),
        _record(unanswerable[0], corpus, abstained=True),
    ]
    control = [_record(q, corpus) for q in questions]
    arm_v = judging.judge_report(corpus, arm, FakeJudge(correct=True), tmp_path / "a.json", model="j")
    control_v = judging.judge_report(corpus, control, FakeJudge(correct=False), tmp_path / "c.json", model="j")
    arm_rows = judging.with_verdicts(arm, arm_v)
    control_rows = judging.with_verdicts(control, control_v)

    scores = question_scores(questions[0], arm_rows[0], corpus.support_map)
    assert scores["answer_correct"] == 1.0 and scores["answer_grounded"] == 1.0
    metrics = summarize(questions, arm_rows, corpus.support_map)["overall"]["metrics"]
    assert metrics["answer_correct"] == 1.0
    paired = paired_comparison(questions, arm_rows, control_rows, samples=20, support_map=corpus.support_map)
    assert paired["quality_metric"] == "answer_correct"
    assert paired["differences"]["answer_correct"]["mean"] == 1.0


def test_unjudged_rows_keep_previous_scores(corpus):
    (a, *_), _ = _pick(corpus)
    scores = question_scores(a, _record(a, corpus), corpus.support_map)
    assert "answer_correct" not in scores


def test_answer_report_matches_shared_semantics(tmp_path, corpus):
    answerable, _ = _pick(corpus)
    records = [_record(answerable[0], corpus), _record(answerable[1], corpus, abstained=True)]
    verdicts = judging.judge_report(
        corpus, records, FakeJudge(correct=True, grounded=False), tmp_path / "r.json", model="j"
    )
    report = judging.answer_report("dense", judging.with_verdicts(records, verdicts))
    assert report.total == 2 and report.answered == 1
    assert report.correctness == 0.5
    assert report.abstention == 0.5
    assert report.hallucination == 1.0  # the one attempted answer was ungrounded
    assert report.evidence_budget == judging.EVIDENCE_BUDGET
