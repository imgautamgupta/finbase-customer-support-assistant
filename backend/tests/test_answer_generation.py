from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import Settings
from app.schemas.retrieval_schema import RetrievalConfigUsed, RetrievalResponse, RetrievalResult
from app.services.answer_generation_service import (
    AnswerCitationValidationError,
    AnswerGenerationService,
    AnswerProviderUnavailableError,
    _build_prompt,
    _select_prompt_results,
    assess_evidence,
)
from app.services.llm.base import LLMProviderUnavailableError, LLMResponse, LLMResponseFormatError, LLMTimeoutError
from app.services.retrieval_service import RetrievalInputError


class FakeProvider:
    name = "fake"

    def __init__(self, text: str):
        self.text = text
        self.calls = []

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append({"system": system_prompt, "user": user_prompt})
        return LLMResponse(text=self.text, provider="fake", model="fake-model")


class TimeoutProvider:
    name = "fake"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise LLMTimeoutError("timeout")


class BadFormatProvider:
    name = "fake"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        return LLMResponse(text="not json", provider="fake", model="fake-model")


class UnavailableProvider:
    name = "fake"

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        raise LLMProviderUnavailableError("down")


def make_result(**overrides):
    base = dict(
        rank=1,
        chunk_id="chk_1",
        text="UPI failed transaction refund is processed within T+1 business days as per policy.",
        source="sample_2.pdf",
        category="payments_upi",
        page_number=7,
        section="UPI",
        subsection=None,
        policy_reference="POL-UPI-001",
        clause_references=[],
        content_type="narrative",
        data_quality_flags=[],
        needs_manual_review=False,
        distance=0.1,
        relevance_score=0.9,
        ranking_score=0.9,
        is_reliable_for_exact_amount=True,
        citation="sample_2.pdf, page 7 | section: UPI | policy ref: POL-UPI-001",
    )
    base.update(overrides)
    return RetrievalResult(**base)


def make_retrieval(results, **overrides):
    base = dict(
        original_query="q",
        prepared_query="q",
        results=results,
        relevant_evidence_found=bool(results),
        has_quality_warnings=any(r.needs_manual_review for r in results),
        only_uncertain_evidence=bool(results) and all(r.needs_manual_review for r in results),
        evidence_status="clean_evidence" if results and not any(r.needs_manual_review for r in results) else ("uncertain_evidence_only" if results else "no_relevant_evidence"),
        uncertainty_notice=None,
        duplicates_collapsed=0,
        retrieval_config=RetrievalConfigUsed(
            collection_name="finbase_policy_chunks",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            distance_space="cosine",
            top_k=5,
            candidate_pool_size=20,
            min_relevance=0.35,
            configured_max_distance=None,
            effective_max_distance=0.65,
            flagged_penalty=0.02,
            duplicate_similarity_threshold=0.92,
        ),
    )
    base.update(overrides)
    return RetrievalResponse(**base)


class SequenceProvider:
    """Return a fixed sequence of responses and record every call."""

    name = "fake"

    def __init__(self, *texts: str):
        self.texts = list(texts)
        self.calls: list[dict[str, str]] = []

    def generate(self, *, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append({"system": system_prompt, "user": user_prompt})
        index = min(len(self.calls) - 1, len(self.texts) - 1)
        return LLMResponse(text=self.texts[index], provider="fake", model="fake-model")


def _payload(
    answer: str,
    citations,
    status: str = "answered",
) -> str:
    return json.dumps({"answer": answer, "citations": citations, "status": status})


class FakeRetrievalService:
    def __init__(self, response: RetrievalResponse):
        self._response = response
        self.calls: list[str] = []

    def search(self, *, question: str, top_k=None, **kwargs):
        self.calls.append(question)
        self._response.original_query = question
        self._response.prepared_query = question
        return self._response


def test_correct_answer_from_clean_evidence():
    retrieval = make_retrieval([make_result()])
    provider = FakeProvider('{"answer":"Refunds are processed within T+1 business days for failed UPI debits.","citations":[{"chunk_id":"chk_1","quote":"UPI failed transaction refund is processed within T+1 business days as per policy."}],"status":"answered"}')
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=provider)
    resp = svc.answer_question(question="When will my failed UPI refund come?")
    assert resp.answer_status == "answered"
    assert resp.abstained is False
    assert resp.citations[0].source == "sample_2.pdf"
    assert resp.citations[0].page_number == 7


def test_multiple_citations():
    r1 = make_result(chunk_id="chk_1")
    r2 = make_result(chunk_id="chk_2", source="sample_2.pdf", page_number=9, citation="sample_2.pdf, page 9 | section: UPI | policy ref: POL-UPI-001", text="For failed UPI debits, reversal may take up to T+1 business days.")
    retrieval = make_retrieval([r1, r2])
    provider = FakeProvider('{"answer":"Failed UPI debits are reversed within T+1 business days.","citations":[{"chunk_id":"chk_1","quote":"UPI failed transaction refund is processed within T+1 business days as per policy."},{"chunk_id":"chk_2","quote":"For failed UPI debits, reversal may take up to T+1 business days."}],"status":"answered"}')
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=provider)
    resp = svc.answer_question(question="When will my failed UPI refund come?")
    assert len(resp.citations) == 2


def test_unsupported_question_no_evidence():
    retrieval = make_retrieval([], relevant_evidence_found=False, evidence_status="no_relevant_evidence")
    provider = FakeProvider('{"answer":"should not be used","citations":[],"status":"answered"}')
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=provider)
    resp = svc.answer_question(question="What is FinBase CEO salary?")
    assert resp.answer_status == "unsupported_question"
    assert resp.abstained is True
    assert provider.calls == []


def test_ceo_salary_semantically_related_but_not_answering():
    # Related FinBase chunks but weak/irrelevant to actual question.
    retrieval = make_retrieval([make_result(chunk_id="c1", text="FinBase offers digital savings accounts.", relevance_score=0.40, ranking_score=0.40, distance=0.6, source="sample_4.pdf", page_number=1, citation="sample_4.pdf, page 1")])
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=FakeProvider('{"answer":"x","citations":[{"chunk_id":"c1","quote":"FinBase offers digital savings accounts."}],"status":"answered"}'))
    resp = svc.answer_question(question="What is the CEO salary at FinBase?")
    assert resp.abstained is True
    assert resp.answer_status in {"insufficient_evidence", "unsupported_question"}


def test_conflicting_upi_refund_timelines_abstains():
    r1 = make_result(chunk_id="chk_1", text="Refund is processed within T+1 business days.", page_number=7)
    r2 = make_result(chunk_id="chk_2", text="Refund is processed within T+5 business days.", page_number=9, citation="sample_2.pdf, page 9 | section: UPI | policy ref: POL-UPI-001")
    retrieval = make_retrieval([r1, r2])
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=FakeProvider('{"answer":"T+1","citations":[{"chunk_id":"chk_1","quote":"Refund is processed within T+1 business days."}],"status":"answered"}'))
    resp = svc.answer_question(question="When will my failed UPI refund come?")
    assert resp.answer_status == "conflicting_evidence"
    assert resp.has_conflicting_evidence is True
    assert resp.abstained is True


def test_truncated_amount_abstains_for_exact_amount():
    r1 = make_result(chunk_id="chk_amt", text="Fee is I5,00 for premium plan.", data_quality_flags=["truncated_amount"], needs_manual_review=True, is_reliable_for_exact_amount=False, source="sample_4.pdf", page_number=2, citation="sample_4.pdf, page 2")
    retrieval = make_retrieval([r1], has_quality_warnings=True, only_uncertain_evidence=True, evidence_status="uncertain_evidence_only")
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=FakeProvider('{"answer":"500","citations":[{"chunk_id":"chk_amt","quote":"Fee is I5,00 for premium plan."}],"status":"answered"}'))
    resp = svc.answer_question(question="What is the exact fee amount?")
    assert resp.abstained is True
    assert resp.has_quality_warnings is True
    assert "exact" in resp.answer.lower() or "can't" in resp.answer.lower() or "cannot" in resp.answer.lower()


def test_currency_glyph_warning_and_ambiguous_table():
    r1 = make_result(chunk_id="chk_cur", text="Balance limit is I5,00,000.", data_quality_flags=["currency_glyph_encoding", "ambiguous_table"], needs_manual_review=True, is_reliable_for_exact_amount=False)
    retrieval = make_retrieval([r1], has_quality_warnings=True, only_uncertain_evidence=True, evidence_status="uncertain_evidence_only")
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=FakeProvider('{"answer":"I5,00,000","citations":[{"chunk_id":"chk_cur","quote":"Balance limit is I5,00,000."}],"status":"answered"}'))
    resp = svc.answer_question(question="What is the exact balance limit?")
    assert resp.has_quality_warnings is True
    assert resp.abstained is True


def test_suspicious_page_evidence_marks_partial():
    r1 = make_result(chunk_id="chk_s", text="Video KYC is available 10:00 AM to 6:00 PM.", data_quality_flags=["suspicious_text_page"], needs_manual_review=True, is_reliable_for_exact_amount=False)
    retrieval = make_retrieval([r1], has_quality_warnings=True, only_uncertain_evidence=True, evidence_status="uncertain_evidence_only")
    provider = FakeProvider('{"answer":"Video KYC is available 10:00 AM to 6:00 PM, but the source has extraction warnings.","citations":[{"chunk_id":"chk_s","quote":"Video KYC is available 10:00 AM to 6:00 PM."}],"status":"partially_answered"}')
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=provider)
    resp = svc.answer_question(question="When is Video KYC available?")
    assert resp.has_quality_warnings is True
    assert resp.answer_status in {"partially_answered", "insufficient_evidence"}


def test_fabricated_citation_rejected():
    retrieval = make_retrieval([make_result()])
    provider = FakeProvider('{"answer":"Refund in T+1 days.","citations":[{"chunk_id":"bad","quote":"Refund in T+1 days."}],"status":"answered"}')
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=provider)
    with pytest.raises(Exception):
        svc.answer_question(question="When will my failed UPI refund come?")


def test_missing_citation_rejected():
    retrieval = make_retrieval([make_result()])
    provider = FakeProvider('{"answer":"Refund in T+1 days.","citations":[],"status":"answered"}')
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=provider)
    with pytest.raises(Exception):
        svc.answer_question(question="When will my failed UPI refund come?")


def test_provider_timeout_maps_to_error():
    retrieval = make_retrieval([make_result()])
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=TimeoutProvider())
    with pytest.raises(AnswerProviderUnavailableError):
        svc.answer_question(question="When will my failed UPI refund come?")


def test_provider_unavailable_maps_to_error():
    retrieval = make_retrieval([make_result()])
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=UnavailableProvider())
    with pytest.raises(AnswerProviderUnavailableError):
        svc.answer_question(question="When will my failed UPI refund come?")


def test_invalid_llm_response_format():
    retrieval = make_retrieval([make_result()])
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=BadFormatProvider())
    with pytest.raises(LLMResponseFormatError):
        svc.answer_question(question="When will my failed UPI refund come?")


def test_missing_provider_configuration_returns_controlled_response():
    from app.services.llm.base import DisabledLLMProvider
    retrieval = make_retrieval([make_result()])
    svc = AnswerGenerationService(settings=Settings(), retrieval_service=FakeRetrievalService(retrieval), llm_provider=DisabledLLMProvider())
    resp = svc.answer_question(question="When will my failed UPI refund come?")
    assert resp.answer_status == "provider_unavailable"
    assert resp.abstained is True


def test_retrieval_failure_bubbles():
    class BadRetrieval:
        def search(self, **kwargs):
            raise RetrievalInputError("bad")

    svc = AnswerGenerationService(settings=Settings(), retrieval_service=BadRetrieval(), llm_provider=FakeProvider("{}"))
    with pytest.raises(RetrievalInputError):
        svc.answer_question(question="x")


def test_api_ask_endpoint_validation_and_provider_unavailable_response(monkeypatch):
    app = create_app(Settings())
    client = TestClient(app)

    bad = client.post("/api/chat/ask", json={"question": ""})
    assert bad.status_code == 422

    from app.routes import chat as chat_route

    class FixedService:
        @classmethod
        def from_settings(cls, settings):
            return AnswerGenerationService(
                settings=settings,
                retrieval_service=FakeRetrievalService(make_retrieval([make_result()])),
                llm_provider=__import__('app.services.llm.base', fromlist=['DisabledLLMProvider']).DisabledLLMProvider(),
            )

    monkeypatch.setattr(chat_route, "AnswerGenerationService", FixedService)
    ok = client.post("/api/chat/ask", json={"question": "When will my failed UPI refund come?"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["answer_status"] == "provider_unavailable"
    assert body["abstained"] is True
    assert "answer" in body


# ---------------------------------------------------------------------------
# Phase A: evidence/status, thresholds, citation repair and diagnostics
# ---------------------------------------------------------------------------


def _mixed_retrieval(*results):
    return make_retrieval(
        list(results),
        has_quality_warnings=any(r.needs_manual_review for r in results),
        only_uncertain_evidence=all(r.needs_manual_review for r in results),
        evidence_status=(
            "clean_evidence"
            if not any(r.needs_manual_review for r in results)
            else (
                "uncertain_evidence_only"
                if all(r.needs_manual_review for r in results)
                else "mixed_quality_evidence"
            )
        ),
    )


def test_unrelated_lower_ranked_flagged_chunk_does_not_downgrade_clean_answer():
    clean = make_result(
        chunk_id="chk_clean",
        text="Fixed deposits offer flexible tenure options and premature withdrawal.",
        relevance_score=0.80,
        ranking_score=0.80,
        distance=0.20,
    )
    unrelated_flagged = make_result(
        chunk_id="chk_unrelated_flag",
        rank=2,
        text="TDS is deducted when interest exceeds the threshold amount I10,000.",
        source="sample_1.pdf",
        page_number=3,
        data_quality_flags=["currency_glyph_encoding"],
        needs_manual_review=True,
        is_reliable_for_exact_amount=False,
        relevance_score=0.55,
        ranking_score=0.53,
        distance=0.45,
    )
    retrieval = _mixed_retrieval(clean, unrelated_flagged)
    question = "What are the features and benefits of a fixed deposit?"
    assessment = assess_evidence(retrieval, question, min_relevance=0.45)
    assert assessment.status == "answered"
    assert assessment.abstain is False
    assert assessment.has_quality_warnings is False

    provider = FakeProvider(
        _payload(
            "Fixed deposits offer flexible tenure options and premature withdrawal.",
            [{"chunk_id": "chk_clean", "quote": clean.text}],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )
    resp = svc.answer_question(question=question)

    assert resp.answer_status == "answered"
    assert resp.abstained is False
    assert resp.has_quality_warnings is False
    assert resp.evidence_status == "clean_evidence"
    assert [c.chunk_id for c in resp.citations] == ["chk_clean"]


def test_unexplained_partial_downgrade_is_blocked_for_clean_cited_evidence():
    retrieval = make_retrieval([make_result()])
    provider = FakeProvider(
        _payload(
            "Refunds are processed within T+1 business days for failed UPI debits.",
            [{"chunk_id": "chk_1", "quote": make_result().text}],
            status="partially_answered",
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question="When will my failed UPI refund come?")

    assert resp.answer_status == "answered"
    assert resp.abstained is False
    assert resp.has_quality_warnings is False


def test_cited_flagged_chunk_produces_partial_answer_with_warnings():
    clean = make_result(chunk_id="chk_clean", relevance_score=0.50, ranking_score=0.50, distance=0.50)
    flagged = make_result(
        chunk_id="chk_flagged",
        rank=2,
        text="TDS threshold is I10,000 per financial year for fixed deposits.",
        data_quality_flags=["currency_glyph_encoding"],
        needs_manual_review=True,
        is_reliable_for_exact_amount=False,
        relevance_score=0.75,
        ranking_score=0.73,
        distance=0.25,
    )
    retrieval = _mixed_retrieval(flagged, clean)
    provider = FakeProvider(
        _payload(
            "The TDS threshold is I10,000 per financial year.",
            [{"chunk_id": "chk_flagged", "quote": flagged.text}],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(
        question="What are the features and benefits of a fixed deposit?"
    )

    assert resp.answer_status == "partially_answered"
    assert resp.abstained is False
    assert resp.has_quality_warnings is True
    assert resp.evidence_status == "uncertain_evidence_only"


def test_corrupted_currency_evidence_for_exact_amount_conservatively_abstains():
    clean = make_result(
        chunk_id="chk_clean_general",
        text="Fixed deposit fees depend on the applicable schedule.",
        relevance_score=0.80,
        ranking_score=0.80,
        distance=0.20,
    )
    flagged = make_result(
        chunk_id="chk_corrupt_fee",
        rank=2,
        text="The exact fee amount is I5,00 for the premium plan.",
        data_quality_flags=["currency_glyph_encoding"],
        needs_manual_review=True,
        is_reliable_for_exact_amount=False,
        relevance_score=0.70,
        ranking_score=0.68,
        distance=0.30,
    )
    retrieval = _mixed_retrieval(clean, flagged)
    provider = FakeProvider(
        _payload(
            "The exact fee is 500.",
            [{"chunk_id": "chk_corrupt_fee", "quote": flagged.text}],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question="What is the exact fee amount?")

    assert resp.answer_status == "insufficient_evidence"
    assert resp.abstained is True
    assert resp.has_quality_warnings is True
    assert "quality warnings" in resp.answer.lower() or "exact figure" in resp.answer.lower()


@pytest.mark.parametrize(
    "bad_result",
    [
        make_result(
            chunk_id="chk_heading",
            rank=1,
            text="Section 23: Fixed Deposits & Wealth FAQ Directory (Items 1 - 100)",
            relevance_score=0.95,
            ranking_score=0.95,
            distance=0.05,
        ),
        make_result(
            chunk_id="chk_q_only",
            rank=1,
            text="Q010: What is the replacement card fee? (Card operational case 10)",
            content_type="faq",
            relevance_score=0.95,
            ranking_score=0.95,
            distance=0.05,
        ),
        make_result(
            chunk_id="chk_orphan",
            rank=1,
            text="When money is debited from a customer's account but the transaction fails:",
            relevance_score=0.95,
            ranking_score=0.95,
            distance=0.05,
        ),
        make_result(
            chunk_id="chk_front",
            rank=1,
            text="FinBase policy document index and edition metadata.",
            content_type="front_matter",
            relevance_score=0.95,
            ranking_score=0.95,
            distance=0.05,
        ),
    ],
)
def test_non_supporting_evidence_alone_cannot_authorize_answer(bad_result):
    retrieval = make_retrieval([bad_result])
    question = "What is the replacement card fee?"
    assessment = assess_evidence(retrieval, question, min_relevance=0.45)
    assert assessment.status == "insufficient_evidence"
    assert assessment.abstain is True

    provider = FakeProvider(
        _payload(
            "The fee is 200.",
            [{"chunk_id": bad_result.chunk_id, "quote": bad_result.text}],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question=question)

    assert resp.answer_status == "insufficient_evidence"
    assert resp.abstained is True
    assert provider.calls == []


def test_prompt_excludes_non_supporting_context_but_retrieval_keeps_it():
    heading = make_result(
        chunk_id="chk_heading",
        rank=1,
        text="Section 23: Fixed Deposits & Wealth FAQ Directory (Items 1 - 100)",
        relevance_score=0.95,
        ranking_score=0.95,
        distance=0.05,
    )
    orphan = make_result(
        chunk_id="chk_orphan",
        rank=2,
        text="When money is debited from a customer's account but the transaction fails:",
        relevance_score=0.90,
        ranking_score=0.90,
        distance=0.10,
    )
    q_only = make_result(
        chunk_id="chk_q_only",
        rank=3,
        text="Q010: What is the replacement card fee?",
        content_type="faq",
        relevance_score=0.85,
        ranking_score=0.85,
        distance=0.15,
    )
    supporting = make_result(
        chunk_id="chk_support",
        rank=4,
        text="A fixed deposit offers flexible tenure options and premature withdrawal.",
        relevance_score=0.70,
        ranking_score=0.70,
        distance=0.30,
    )
    retrieval = _mixed_retrieval(heading, orphan, q_only, supporting)
    question = "What are the features and benefits of a fixed deposit?"
    assessment = assess_evidence(retrieval, question, min_relevance=0.45)
    assert assessment.status == "answered"

    selected = _select_prompt_results(retrieval, min_relevance=0.45)
    assert [r.chunk_id for r in selected] == ["chk_support"]
    _, user_prompt = _build_prompt(question, retrieval, assessment, min_relevance=0.45)
    assert "chk_support" in user_prompt
    for excluded in ("chk_heading", "chk_orphan", "chk_q_only"):
        assert excluded not in user_prompt

    provider = FakeProvider(
        _payload(
            "Fixed deposits offer flexible tenure options and premature withdrawal.",
            [{"chunk_id": "chk_support", "quote": supporting.text}],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )
    resp = svc.answer_question(question=question)

    assert resp.answer_status == "answered"
    assert resp.retrieval is not None
    assert {r.chunk_id for r in resp.retrieval.results} >= {
        "chk_heading",
        "chk_orphan",
        "chk_q_only",
        "chk_support",
    }
    assert [c.chunk_id for c in resp.citations] == ["chk_support"]


def test_answer_threshold_boundary_and_configured_value_control_answerability():
    exact = make_result(relevance_score=0.45, ranking_score=0.45, distance=0.55)
    below = make_result(relevance_score=0.4499, ranking_score=0.4499, distance=0.5501)
    question = "What are the features and benefits of a fixed deposit?"

    assert assess_evidence(make_retrieval([exact]), question, min_relevance=0.45).status == "answered"
    below_assessment = assess_evidence(make_retrieval([below]), question, min_relevance=0.45)
    assert below_assessment.status == "insufficient_evidence"
    assert below_assessment.abstain is True

    result = make_result(
        chunk_id="chk_fd",
        text="Fixed deposits offer flexible tenure options and premature withdrawal.",
        relevance_score=0.50,
        ranking_score=0.50,
        distance=0.50,
    )
    payload = _payload(
        "Fixed deposits offer flexible tenure options and premature withdrawal.",
        [{"chunk_id": "chk_fd", "quote": result.text}],
    )

    high_provider = FakeProvider(payload)
    high_svc = AnswerGenerationService(
        settings=Settings(answer_min_relevance=0.55),
        retrieval_service=FakeRetrievalService(make_retrieval([result])),
        llm_provider=high_provider,
    )
    high_resp = high_svc.answer_question(question=question)
    assert high_resp.answer_status == "insufficient_evidence"
    assert high_resp.abstained is True
    assert high_provider.calls == []

    low_provider = FakeProvider(payload)
    low_svc = AnswerGenerationService(
        settings=Settings(answer_min_relevance=0.50),
        retrieval_service=FakeRetrievalService(make_retrieval([result])),
        llm_provider=low_provider,
    )
    low_resp = low_svc.answer_question(question=question)
    assert low_resp.answer_status == "answered"
    assert low_resp.abstained is False
    assert len(low_provider.calls) == 1


def test_citation_below_answer_threshold_is_rejected_and_repaired():
    eligible = make_result(
        chunk_id="chk_eligible",
        rank=1,
        text="Fixed deposits offer flexible tenure options and premature withdrawal.",
        relevance_score=0.80,
        ranking_score=0.80,
        distance=0.20,
    )
    weak = make_result(
        chunk_id="chk_weak",
        rank=2,
        text="Fixed deposits also support nomination facilities for account holders.",
        relevance_score=0.40,
        ranking_score=0.40,
        distance=0.60,
    )
    retrieval = make_retrieval([eligible, weak])
    provider = SequenceProvider(
        _payload(
            "Fixed deposits support nomination facilities.",
            [{"chunk_id": "chk_weak", "quote": weak.text}],
        ),
        _payload(
            "Fixed deposits offer flexible tenure options and premature withdrawal.",
            [{"chunk_id": "chk_eligible", "quote": eligible.text}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(
        question="What are the features and benefits of a fixed deposit?"
    )

    assert resp.answer_status == "answered"
    assert [c.chunk_id for c in resp.citations] == ["chk_eligible"]
    assert len(provider.calls) == 2
    assert "citation_below_answer_threshold" in provider.calls[1]["user"]
    assert "chk_eligible" in provider.calls[1]["user"]
    assert "chk_weak" not in provider.calls[1]["user"]


def test_invalid_chunk_id_gets_one_bounded_repair_and_can_recover():
    retrieval = make_retrieval([make_result(chunk_id="chk_valid")])
    retrieval_service = FakeRetrievalService(retrieval)
    provider = SequenceProvider(
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_fabricated", "quote": "Refund in T+1 business days."}],
        ),
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_valid", "quote": make_result().text}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=retrieval_service,
        llm_provider=provider,
    )

    resp = svc.answer_question(question="When will my failed UPI refund come?")

    assert resp.answer_status == "answered"
    assert [c.chunk_id for c in resp.citations] == ["chk_valid"]
    assert len(provider.calls) == 2
    assert retrieval_service.calls == ["When will my failed UPI refund come?"]
    assert "unknown_chunk_id" in provider.calls[1]["user"]
    assert "chk_valid" in provider.calls[1]["user"]
    assert "chk_fabricated" not in provider.calls[1]["user"]


def test_failed_citation_repair_raises_sanitized_structured_error(caplog):
    retrieval = make_retrieval([make_result(chunk_id="chk_valid")])
    provider = SequenceProvider(
        _payload(
            "Secret answer text should never be logged.",
            [{"chunk_id": "chk_fake_one", "quote": "secret quote one"}],
        ),
        _payload(
            "Secret answer text should never be logged.",
            [{"chunk_id": "chk_fake_two", "quote": "secret quote two"}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    with caplog.at_level(logging.WARNING):
        with pytest.raises(AnswerCitationValidationError) as excinfo:
            svc.answer_question(question="When will my failed UPI refund come?")

    error = excinfo.value
    assert error.reason_code == "unknown_chunk_id"
    assert error.stage == "repair"
    assert error.repair_attempted is True
    assert len(provider.calls) == 2
    assert "chk_fake_one" not in str(error)
    assert "secret quote" not in str(error)
    assert "secret quote" not in caplog.text
    assert "chk_fake_one" not in caplog.text
    assert (
        "answer_response_repair_attempted reason_code=unknown_chunk_id stage=initial"
        in caplog.text
    )
    assert (
        "answer_citation_validation_failed reason_code=unknown_chunk_id stage=repair repair_attempted=true"
        in caplog.text
    )


def test_quote_not_in_retrieved_evidence_is_rejected_after_repair():
    retrieval = make_retrieval([make_result(chunk_id="chk_valid")])
    bad_quote = "This sentence was never present in the retrieved source chunk."
    provider = SequenceProvider(
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_valid", "quote": bad_quote}],
        ),
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_valid", "quote": bad_quote}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    with pytest.raises(AnswerCitationValidationError) as excinfo:
        svc.answer_question(question="When will my failed UPI refund come?")

    assert excinfo.value.reason_code == "quote_not_found"
    assert excinfo.value.stage == "repair"
    assert excinfo.value.repair_attempted is True
    assert len(provider.calls) == 2
    assert bad_quote not in str(excinfo.value)


def test_quote_not_found_repair_can_recover_with_exact_source_quote():
    source = make_result(chunk_id="chk_valid")
    retrieval = make_retrieval([source])
    provider = SequenceProvider(
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_valid", "quote": "Refund in T+1 days."}],
        ),
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_valid", "quote": source.text}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question="When will my failed UPI refund come?")

    assert resp.answer_status == "answered"
    assert resp.citations[0].quote == source.text
    assert len(provider.calls) == 2


def test_quote_normalization_tolerates_formatting_but_displays_original_source():
    source_text = (
        "Under RBI guidelines, failed transactions must be reversed within "
        "**T+2 business days** and FinBase pays I100 per calendar day; "
        "see \u201cFair Use\u201d policy \u2014 contact support."
    )
    source = make_result(
        chunk_id="chk_quote",
        text=source_text,
        data_quality_flags=["currency_glyph_encoding"],
        needs_manual_review=True,
        is_reliable_for_exact_amount=False,
    )
    retrieval = make_retrieval([source])
    provider = FakeProvider(
        _payload(
            "Failed transactions are reversed within T+2 business days and FinBase pays per day of delay.",
            [
                {
                    "chunk_id": "chk_quote",
                    "quote": (
                        "Under RBI guidelines,\n failed transactions must be reversed "
                        'within T+2 business days and FinBase pays ₹100 per calendar day; '
                        'see "Fair Use" policy - contact support.'
                    ),
                }
            ],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question="When will my failed UPI refund come?")

    assert resp.answer_status == "partially_answered"
    assert resp.has_quality_warnings is True
    citation_quote = resp.citations[0].quote
    assert citation_quote in source_text
    assert "I100" in citation_quote
    assert "₹" not in citation_quote
    assert "\u201cFair Use\u201d" in citation_quote
    assert "T+2 business days" in citation_quote
    assert resp.retrieval is not None
    assert resp.retrieval.results[0].text == source_text


def test_chunk_level_question_only_citation_is_rejected():
    supporting = make_result(
        chunk_id="chk_full_faq",
        rank=1,
        text=(
            "Q010: What is the replacement card fee? (Card operational case 10) "
            "The replacement card fee is I200. [Reference: CC-OPS-010]."
        ),
        content_type="faq",
        relevance_score=0.90,
        ranking_score=0.90,
        distance=0.10,
    )
    question_only = make_result(
        chunk_id="chk_q_only",
        rank=2,
        text="Q010: What is the replacement card fee? (Card operational case 10)",
        content_type="faq",
        relevance_score=0.80,
        ranking_score=0.80,
        distance=0.20,
    )
    retrieval = make_retrieval([supporting, question_only])
    provider = SequenceProvider(
        _payload(
            "The replacement card fee is I200.",
            [{"chunk_id": "chk_q_only", "quote": question_only.text}],
        ),
        _payload(
            "The replacement card fee is I200.",
            [{"chunk_id": "chk_q_only", "quote": question_only.text}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    with pytest.raises(AnswerCitationValidationError) as excinfo:
        svc.answer_question(question="What is the replacement card fee?")

    assert excinfo.value.reason_code == "non_supporting_question_only_faq"
    assert excinfo.value.stage == "repair"
    assert len(provider.calls) == 2


def test_quote_containing_only_faq_question_stem_is_rejected_then_repaired():
    source = make_result(
        chunk_id="chk_full_faq",
        text=(
            "Q010: What is the replacement card fee? (Card operational case 10) "
            "The replacement card fee is I200. [Reference: CC-OPS-010]."
        ),
        content_type="faq",
        relevance_score=0.90,
        ranking_score=0.90,
        distance=0.10,
    )
    retrieval = make_retrieval([source])
    provider = SequenceProvider(
        _payload(
            "The replacement card fee is I200.",
            [{"chunk_id": "chk_full_faq", "quote": "Q010: What is the replacement card fee"}],
        ),
        _payload(
            "The replacement card fee is I200.",
            [
                {
                    "chunk_id": "chk_full_faq",
                    "quote": "The replacement card fee is I200.",
                }
            ],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question="What is the replacement card fee?")

    assert resp.answer_status == "answered"
    assert len(provider.calls) == 2
    assert "non_supporting_question_only_faq" in provider.calls[1]["user"]
    assert resp.citations[0].quote == "The replacement card fee is I200."


@pytest.mark.parametrize(
    "bad_citation, expected_reason",
    [
        ("not-a-list", "invalid_citations_type"),
        ([{"chunk_id": "chk_1"}], "missing_quote"),
        ([{"quote": "UPI failed transaction refund is processed within T+1 business days as per policy."}], "missing_chunk_id"),
        (["not-an-object"], "invalid_citation_item"),
    ],
)
def test_malformed_citation_response_is_repaired_once(
    bad_citation, expected_reason, caplog
):
    retrieval = make_retrieval([make_result()])
    provider = SequenceProvider(
        _payload("Refund in T+1 business days.", bad_citation),
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_1", "quote": make_result().text}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    with caplog.at_level(logging.WARNING):
        resp = svc.answer_question(question="When will my failed UPI refund come?")

    assert resp.answer_status == "answered"
    assert len(provider.calls) == 2
    assert expected_reason in provider.calls[1]["user"]
    assert len(resp.citations) == 1


def test_malformed_repair_response_raises_structured_citation_error():
    retrieval = make_retrieval([make_result()])
    provider = SequenceProvider(
        _payload(
            "Refund in T+1 business days.",
            [{"chunk_id": "chk_not_retrieved", "quote": "Refund in T+1 days."}],
        ),
        "this repair response is not valid JSON",
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    with pytest.raises(AnswerCitationValidationError) as excinfo:
        svc.answer_question(question="When will my failed UPI refund come?")

    assert excinfo.value.reason_code == "repair_malformed_response"
    assert excinfo.value.stage == "repair"
    assert excinfo.value.repair_attempted is True
    assert len(provider.calls) == 2
    assert "not valid JSON" not in str(excinfo.value)


def test_explicit_safe_abstention_with_empty_citations_is_preserved():
    retrieval = make_retrieval([make_result()])
    provider = FakeProvider(
        _payload(
            "The evidence is insufficient to answer this exact question.",
            [],
            status="insufficient_evidence",
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question="When will my failed UPI refund come?")

    assert resp.answer_status == "insufficient_evidence"
    assert resp.abstained is True
    assert resp.citations == []
    assert len(provider.calls) == 1


def test_upi_success_but_receiver_money_missing_answers_from_supporting_policy():
    orphan = make_result(
        chunk_id="chk_upi_orphan",
        rank=1,
        text=(
            "When money is debited from a customer's account but the transaction fails "
            "or the beneficiary does not receive the credit:"
        ),
        relevance_score=0.95,
        ranking_score=0.95,
        distance=0.05,
    )
    policy = make_result(
        chunk_id="chk_upi_policy",
        rank=2,
        text=(
            "from a customer's account but the transaction fails or the beneficiary does "
            "not receive the credit:\n• Mandatory Auto-Reversal TAT: failed transactions "
            "must be automatically reversed and credited back within T+2 business days."
        ),
        relevance_score=0.88,
        ranking_score=0.88,
        distance=0.12,
    )
    retrieval = _mixed_retrieval(orphan, policy)
    question = (
        "What happens if my UPI transaction is successful but the receiver "
        "doesn't receive the money?"
    )
    provider = SequenceProvider(
        _payload(
            "Failed transactions are auto-reversed within T+2 business days.",
            [{"chunk_id": "chk_upi_orphan", "quote": orphan.text}],
        ),
        _payload(
            "Failed transactions are auto-reversed within T+2 business days.",
            [{"chunk_id": "chk_upi_policy", "quote": policy.text}],
        ),
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question=question)

    assert resp.answer_status == "answered"
    assert resp.abstained is False
    assert resp.has_quality_warnings is False
    assert [c.chunk_id for c in resp.citations] == ["chk_upi_policy"]
    assert len(provider.calls) == 2
    assert "chk_upi_policy" in provider.calls[0]["user"]
    assert "chk_upi_orphan" not in provider.calls[0]["user"]
    assert "non_supporting_orphan_lead_in" in provider.calls[1]["user"]
    assert "chk_upi_orphan" not in provider.calls[1]["user"]
    assert "chk_upi_policy" in provider.calls[1]["user"]


def test_card_lost_or_stolen_answers_from_emergency_blocking_section():
    policy_text = (
        "Section 6: Emergency Account & Card Blocking Protocols\n"
        "• Instant In-App Freeze: Open FinBase App -> Security -> Toggle 'Freeze All Cards'.\n"
        "• Emergency Helpline: 1800-FIN-BASE (1800-346-2273)."
    )
    policy = make_result(
        chunk_id="chk_card_block",
        text=policy_text,
        source="sample_6.pdf",
        page_number=2,
        section="Section 6: Emergency Account & Card Blocking Protocols",
        category="kyc_security",
        relevance_score=0.81,
        ranking_score=0.81,
        distance=0.19,
    )
    retrieval = make_retrieval([policy])
    question = "What should I do if my credit card is lost or stolen?"
    provider = FakeProvider(
        _payload(
            "Freeze all cards in the FinBase App under Security and call the emergency helpline.",
            [{"chunk_id": "chk_card_block", "quote": policy_text}],
        )
    )
    svc = AnswerGenerationService(
        settings=Settings(),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    resp = svc.answer_question(question=question)

    assert resp.answer_status == "answered"
    assert resp.abstained is False
    assert resp.has_quality_warnings is False
    assert resp.evidence_status == "clean_evidence"
    assert [c.chunk_id for c in resp.citations] == ["chk_card_block"]
    assert len(provider.calls) == 1


def test_chat_route_returns_sanitized_citation_diagnostic_and_logs(caplog, monkeypatch):
    retrieval = make_retrieval([make_result(chunk_id="chk_valid")])
    provider = SequenceProvider(
        _payload(
            "Secret answer must not leak.",
            [{"chunk_id": "chk_secret_fake_id", "quote": "secret fabricated quote"}],
        ),
        _payload(
            "Secret answer must not leak.",
            [{"chunk_id": "chk_secret_fake_id", "quote": "secret fabricated quote"}],
        ),
    )
    real_service = AnswerGenerationService(
        settings=Settings(environment="test"),
        retrieval_service=FakeRetrievalService(retrieval),
        llm_provider=provider,
    )

    from app.routes import chat as chat_route

    class FixedService:
        @classmethod
        def from_settings(cls, settings):
            return real_service

    monkeypatch.setattr(chat_route, "AnswerGenerationService", FixedService)
    client = TestClient(create_app(Settings(environment="test")))

    with caplog.at_level(logging.WARNING):
        response = client.post(
            "/api/chat/ask",
            json={"question": "When will my failed UPI refund come?"},
        )

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert "reason_code=unknown_chunk_id" in detail
    assert "stage=repair" in detail
    assert "repair_attempted=true" in detail
    assert "chk_secret_fake_id" not in response.text
    assert "secret fabricated quote" not in response.text
    assert "Secret answer" not in response.text
    assert "chk_secret_fake_id" not in caplog.text
    assert "secret fabricated quote" not in caplog.text
    assert (
        "chat_answer_citation_validation_failed reason_code=unknown_chunk_id "
        "stage=repair repair_attempted=true"
    ) in caplog.text
    assert len(provider.calls) == 2
