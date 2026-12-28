from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.config import Settings
from app.schemas.retrieval_schema import RetrievalConfigUsed, RetrievalResponse, RetrievalResult
from app.services.answer_generation_service import AnswerGenerationService, AnswerProviderUnavailableError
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


class FakeRetrievalService:
    def __init__(self, response: RetrievalResponse):
        self._response = response

    def search(self, *, question: str, top_k=None, **kwargs):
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
