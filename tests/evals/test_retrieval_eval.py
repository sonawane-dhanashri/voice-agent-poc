from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from voice_agent.evals.retrieval_eval import (
    ALL_LANGUAGES,
    DEFAULT_GOLD_FILE,
    CaseOutcome,
    GoldCase,
    Thresholds,
    failures,
    format_report,
    judge,
    load_gold_set,
    score,
    scores_by_language,
    threshold_breaches,
)
from voice_agent.knowledge.chunking import PolicyChunk
from voice_agent.knowledge.retriever import RetrievalResult

ANSWERABLE = GoldCase(
    tenant="acme", language="en", question="refund?", source="refunds.md", section="Timelines"
)
UNANSWERABLE = GoldCase(tenant="acme", language="hi", question="joke?", expect="no_answer")


def _chunk(section: str, source: str = "refunds.md") -> PolicyChunk:
    return PolicyChunk(
        chunk_id=section,
        tenant_id="acme",
        document_title="Refunds",
        section_title=section,
        text="...",
        source=source,
    )


def _result(*sections: str, confident: bool = True) -> RetrievalResult:
    return RetrievalResult(
        chunks=[_chunk(section) for section in sections],
        is_confident=confident,
        best_dense_score=0.6 if confident else 0.1,
    )


def _outcome(case: GoldCase, **flags: bool) -> CaseOutcome:
    values = {"hit_at_1": False, "hit_at_k": False, "refused": False, **flags}
    return CaseOutcome(case=case, best_dense_score=0.5, top_section=None, **values)


def test_shipped_gold_file_is_valid_and_covers_every_language() -> None:
    gold = load_gold_set(DEFAULT_GOLD_FILE)

    assert {case.language for case in gold.cases} == {"en", "hi", "hinglish"}
    assert any(not case.expects_answer for case in gold.cases)


def test_a_case_needs_exactly_one_expectation() -> None:
    with pytest.raises(ValidationError, match="either source and section"):
        GoldCase(tenant="acme", language="en", question="q")
    with pytest.raises(ValidationError, match="either source and section"):
        GoldCase(
            tenant="acme",
            language="en",
            question="q",
            source="a.md",
            section="S",
            expect="no_answer",
        )


def test_judge_distinguishes_first_place_from_anywhere_in_the_results() -> None:
    first = judge(ANSWERABLE, _result("Timelines", "Other"))
    later = judge(ANSWERABLE, _result("Other", "Timelines"))
    missing = judge(ANSWERABLE, _result("Other"))

    assert (first.hit_at_1, first.hit_at_k) == (True, True)
    assert (later.hit_at_1, later.hit_at_k) == (False, True)
    assert (missing.hit_at_1, missing.hit_at_k) == (False, False)


def test_judge_requires_the_right_document_not_just_the_section_name() -> None:
    result = RetrievalResult(
        chunks=[_chunk("Timelines", source="other.md")], is_confident=True, best_dense_score=0.6
    )
    assert not judge(ANSWERABLE, result).hit_at_k


def test_judge_marks_a_refusal() -> None:
    assert judge(UNANSWERABLE, _result(confident=False)).refused
    assert not judge(UNANSWERABLE, _result("Timelines")).refused


def test_scores_separate_answerable_and_unanswerable_cases() -> None:
    outcomes = [
        _outcome(ANSWERABLE, hit_at_1=True, hit_at_k=True),
        _outcome(ANSWERABLE, hit_at_k=True),
        _outcome(UNANSWERABLE, refused=True),
        _outcome(UNANSWERABLE),
    ]

    result = score(outcomes)

    assert (result.answerable, result.hit_at_1, result.hit_at_k) == (2, 0.5, 1.0)
    assert (result.unanswerable, result.refusal_accuracy) == (2, 0.5)


def test_refusal_accuracy_is_absent_when_no_case_expects_a_refusal() -> None:
    assert score([_outcome(ANSWERABLE, hit_at_k=True)]).refusal_accuracy is None


def test_scores_are_reported_per_language_and_overall() -> None:
    by_language = scores_by_language(
        [_outcome(ANSWERABLE, hit_at_1=True, hit_at_k=True), _outcome(UNANSWERABLE)]
    )
    assert list(by_language) == ["en", "hi", ALL_LANGUAGES]


def test_failures_lists_misses_and_wrongly_answered_cases() -> None:
    hit = _outcome(ANSWERABLE, hit_at_k=True)
    miss = _outcome(ANSWERABLE)
    answered_when_it_should_not = _outcome(UNANSWERABLE)
    refused = _outcome(UNANSWERABLE, refused=True)

    assert failures([hit, miss, answered_when_it_should_not, refused]) == [
        miss,
        answered_when_it_should_not,
    ]


def test_threshold_breaches_name_each_failing_metric() -> None:
    overall = score([_outcome(ANSWERABLE), _outcome(UNANSWERABLE)])
    strict = Thresholds(hit_at_1=0.9, hit_at_k=0.9, refusal_accuracy=0.9)
    lenient = Thresholds(hit_at_1=0.0, hit_at_k=0.0, refusal_accuracy=0.0)

    assert len(threshold_breaches(overall, strict)) == 3
    assert threshold_breaches(overall, lenient) == []


def test_report_lists_failures_with_the_question(tmp_path: Path) -> None:
    report = format_report([_outcome(ANSWERABLE)], top_k=3)
    assert "hit@3" in report and "refund?" in report and "wanted 'Timelines'" in report
