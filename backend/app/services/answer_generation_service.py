"""Phase 6 grounded answer generation over retrieved FinBase evidence.

The LLM is constrained to supplied retrieval evidence. The service abstains when
evidence is missing, conflicting, or too uncertain for a safe answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from app.config import Settings, get_settings
from app.schemas.answer_schema import AnswerResponse, AnswerStatus, Citation
from app.schemas.retrieval_schema import RetrievalResponse, RetrievalResult
from app.services.llm.base import (
    LLMConfigurationError,
    LLMProvider,
    LLMProviderUnavailableError,
    LLMResponseFormatError,
    LLMTimeoutError,
    get_llm_provider,
)
from app.services.retrieval_service import (
    RetrievalError,
    RetrievalIndexUnavailableError,
    RetrievalInputError,
    RetrievalService,
)

UNSUPPORTED_ANSWER = (
    "I can’t confirm this from the available FinBase policy documents. "
    "Please refer to the relevant FinBase policy document or support channel for a verified answer."
)
INSUFFICIENT_ANSWER = (
    "I couldn’t find enough verified evidence in the available FinBase documents to answer this safely."
)
CONFLICT_ANSWER = (
    "I found conflicting information in the available FinBase documents, so I can’t provide a single definitive answer."
)
UNCERTAIN_AMOUNT_ANSWER = (
    "The available evidence contains quality warnings (such as truncated/ambiguous amounts or extraction issues), so I can’t confirm the exact figure from these documents."
)
PROVIDER_UNAVAILABLE_ANSWER = (
    "The answer service is currently unavailable because no valid LLM provider is configured or the provider could not be reached."
)
DISCLAIMER = (
    "Answer is based only on retrieved FinBase policy evidence. Verify with official policy/support for account-specific decisions."
)


class AnswerGenerationError(RuntimeError):
    pass


class AnswerProviderUnavailableError(AnswerGenerationError):
    pass


class AnswerCitationValidationError(AnswerGenerationError):
    pass


@dataclass(frozen=True)
class EvidenceAssessment:
    status: AnswerStatus
    abstain: bool
    reason: str
    conflicts: list[str]
    has_quality_warnings: bool
    uncertain_amount: bool


_AMOUNT_RE = re.compile(r"(?:₹|rs\.?|inr|i)\s*[0-9][0-9,]*(?:\.[0-9]+)?|[0-9][0-9,]*(?:\.[0-9]+)?\s*%", re.IGNORECASE)
_DAYS_RE = re.compile(r"\b(t\+\d+)\s*(?:business\s*)?days?\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"\b(\d+)\s*(?:business\s*)?hours?\b", re.IGNORECASE)


def _extract_claim_tokens(text: str) -> dict[str, set[str]]:
    lowered = text.lower()
    return {
        "days": {m.group(1).lower() for m in _DAYS_RE.finditer(lowered)},
        "hours": {m.group(1).lower() for m in _HOURS_RE.finditer(lowered)},
        "amounts": {re.sub(r"\s+", "", m.group(0).lower()) for m in _AMOUNT_RE.finditer(text)},
    }


def _detect_conflicts(results: list[RetrievalResult], question: str) -> list[str]:
    # Conservative heuristic: conflicting timelines/amounts across relevant chunks.
    day_values: set[str] = set()
    hour_values: set[str] = set()
    amount_values: set[str] = set()
    sources_by_day: dict[str, set[str]] = {}
    for r in results[:5]:
        tokens = _extract_claim_tokens(r.text)
        for v in tokens["days"]:
            day_values.add(v)
            sources_by_day.setdefault(v, set()).add(r.citation)
        hour_values.update(tokens["hours"])
        amount_values.update(tokens["amounts"])
    conflicts: list[str] = []
    if len(day_values) > 1:
        conflicts.append("Conflicting timeline values detected: " + ", ".join(sorted(day_values)))
    # Amount conflicts are noisy; only flag when question asks for a specific figure/charge/limit/rate/timeline.
    asks_specific = bool(re.search(r"\b(how much|what is|amount|fee|charge|limit|rate|markup|penalty|interest|when|timeline|refund)\b", question.lower()))
    if asks_specific and len(amount_values) > 2:
        # too noisy as a blanket rule; don't flag generic multi-number chunks
        pass
    return conflicts


def assess_evidence(retrieval: RetrievalResponse, question: str) -> EvidenceAssessment:
    results = retrieval.results
    has_quality_warnings = retrieval.has_quality_warnings or any(r.needs_manual_review for r in results)
    uncertain_amount = any((not r.is_reliable_for_exact_amount) for r in results)
    conflicts = _detect_conflicts(results, question)

    if not retrieval.relevant_evidence_found or not results:
        return EvidenceAssessment("unsupported_question", True, "No relevant evidence found.", conflicts, has_quality_warnings, uncertain_amount)

    # If top result is weakly relevant, abstain.
    top = results[0].relevance_score
    if top < 0.45:
        return EvidenceAssessment("insufficient_evidence", True, "Retrieved evidence is not strong enough.", conflicts, has_quality_warnings, uncertain_amount)

    if conflicts:
        return EvidenceAssessment("conflicting_evidence", True, "Conflicting evidence detected.", conflicts, has_quality_warnings, uncertain_amount)

    # If the user asks for exact amount and all evidence is unreliable for exact amount.
    asks_exact_amount = bool(re.search(r"\b(how much|exact|amount|fee|charge|limit|rate|markup|penalty|interest|balance)\b", question.lower()))
    if asks_exact_amount and results and all((not r.is_reliable_for_exact_amount) for r in results[:3]):
        return EvidenceAssessment("insufficient_evidence", True, "Only uncertain amount evidence found.", conflicts, True, True)

    if retrieval.only_uncertain_evidence:
        # can still answer cautiously for non-exact procedural questions; mark partial.
        if asks_exact_amount:
            return EvidenceAssessment("insufficient_evidence", True, "Only uncertain evidence for amount question.", conflicts, True, True)
        return EvidenceAssessment("partially_answered", False, "Only uncertain evidence available.", conflicts, True, uncertain_amount)

    if has_quality_warnings:
        return EvidenceAssessment("partially_answered", False, "Evidence has quality warnings.", conflicts, True, uncertain_amount)

    return EvidenceAssessment("answered", False, "Sufficient clean evidence.", conflicts, False, uncertain_amount)


def _build_prompt(question: str, retrieval: RetrievalResponse, assessment: EvidenceAssessment) -> tuple[str, str]:
    system = (
        "You are FinBase's internal customer support assistant. "
        "Answer ONLY using the supplied evidence chunks. "
        "Do not use outside knowledge. Do not invent policy details, numbers, dates, rates, fees, limits, or citations. "
        "If evidence is insufficient, conflicting, or uncertain for an exact figure, say so clearly. "
        "Never fabricate citations. Every citation must reference a supplied chunk_id. "
        "Return STRICT JSON only with keys: answer (string), citations (array of objects with chunk_id and quote), status (one of answered,partially_answered,conflicting_evidence,insufficient_evidence,unsupported_question). "
        "Use only chunk_ids from evidence. Quote must be a short exact excerpt from that chunk."
    )
    evidence_lines = []
    for r in retrieval.results[:5]:
        evidence_lines.append(
            json.dumps({
                "chunk_id": r.chunk_id,
                "source": r.source,
                "page_number": r.page_number,
                "section": r.section,
                "policy_reference": r.policy_reference,
                "citation": r.citation,
                "data_quality_flags": r.data_quality_flags,
                "is_reliable_for_exact_amount": r.is_reliable_for_exact_amount,
                "text": r.text,
            }, ensure_ascii=False)
        )
    user = (
        f"Question:\n{question}\n\n"
        f"Evidence assessment:\n{json.dumps({'status': assessment.status, 'reason': assessment.reason, 'conflicts': assessment.conflicts, 'has_quality_warnings': assessment.has_quality_warnings}, ensure_ascii=False)}\n\n"
        f"Evidence chunks (JSON lines):\n" + "\n".join(evidence_lines) +
        "\n\nRules: if status is conflicting_evidence or insufficient_evidence or unsupported_question, abstain and explain. "
        "If evidence has quality warnings or truncated/ambiguous amounts, do not state exact figures confidently."
    )
    return system, user


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise LLMResponseFormatError("LLM response was not valid JSON.")
    try:
        obj = json.loads(match.group(0))
    except Exception as exc:
        raise LLMResponseFormatError("LLM response was not valid JSON.") from exc
    if not isinstance(obj, dict):
        raise LLMResponseFormatError("LLM response JSON must be an object.")
    return obj


def _validate_citations(raw_citations: Any, retrieval: RetrievalResponse) -> list[Citation]:
    if not isinstance(raw_citations, list):
        raise AnswerCitationValidationError("Citations must be a list.")
    by_id = {r.chunk_id: r for r in retrieval.results}
    validated: list[Citation] = []
    seen: set[str] = set()
    for item in raw_citations:
        if not isinstance(item, dict):
            raise AnswerCitationValidationError("Each citation must be an object.")
        chunk_id = item.get("chunk_id")
        quote = item.get("quote")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise AnswerCitationValidationError("Citation chunk_id is missing.")
        if chunk_id not in by_id:
            raise AnswerCitationValidationError(f"Citation references unknown chunk_id: {chunk_id}")
        if not isinstance(quote, str) or not quote.strip():
            raise AnswerCitationValidationError("Citation quote is missing.")
        source = by_id[chunk_id]
        if quote.strip() not in source.text:
            raise AnswerCitationValidationError("Citation quote is not present in the cited evidence chunk.")
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        validated.append(Citation(
            chunk_id=source.chunk_id,
            source=source.source,
            page_number=source.page_number,
            section=source.section,
            policy_reference=source.policy_reference,
            citation=source.citation,
            quote=quote.strip()[:500],
        ))
    if not validated:
        raise AnswerCitationValidationError("At least one valid citation is required for a grounded answer.")
    return validated


class AnswerGenerationService:
    def __init__(self, *, settings: Settings | None = None, retrieval_service: RetrievalService | None = None, llm_provider: LLMProvider | None = None):
        self.settings = settings or get_settings()
        self.retrieval_service = retrieval_service or RetrievalService.from_settings(self.settings)
        self.llm_provider = llm_provider or get_llm_provider(self.settings)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "AnswerGenerationService":
        return cls(settings=settings or get_settings())

    def answer_question(self, *, question: str, top_k: int | None = None) -> AnswerResponse:
        if not isinstance(question, str) or not question.strip():
            raise RetrievalInputError("question must not be empty.")

        try:
            retrieval = self.retrieval_service.search(question=question, top_k=top_k)
        except (RetrievalInputError, RetrievalIndexUnavailableError, RetrievalError):
            raise

        assessment = assess_evidence(retrieval, question)

        if assessment.abstain:
            answer = CONFLICT_ANSWER if assessment.status == "conflicting_evidence" else (UNSUPPORTED_ANSWER if assessment.status == "unsupported_question" else INSUFFICIENT_ANSWER)
            if assessment.uncertain_amount and assessment.status == "insufficient_evidence":
                answer = UNCERTAIN_AMOUNT_ANSWER
            citations = [Citation(chunk_id=r.chunk_id, source=r.source, page_number=r.page_number, section=r.section, policy_reference=r.policy_reference, citation=r.citation, quote=r.text[:240]) for r in retrieval.results[:3]]
            return AnswerResponse(
                question=question,
                answer=answer,
                answer_status=assessment.status,
                evidence_status=retrieval.evidence_status,
                citations=citations,
                has_conflicting_evidence=bool(assessment.conflicts),
                has_quality_warnings=assessment.has_quality_warnings,
                abstained=True,
                disclaimer=DISCLAIMER,
                provider=getattr(self.llm_provider, "name", None),
                model=getattr(self.settings, "llm_model", None),
                retrieval=retrieval,
            )

        system, user = _build_prompt(question, retrieval, assessment)
        try:
            llm_response = self.llm_provider.generate(system_prompt=system, user_prompt=user)
        except LLMConfigurationError as exc:
            return AnswerResponse(
                question=question,
                answer=PROVIDER_UNAVAILABLE_ANSWER,
                answer_status="provider_unavailable",
                evidence_status=retrieval.evidence_status,
                citations=[Citation(chunk_id=r.chunk_id, source=r.source, page_number=r.page_number, section=r.section, policy_reference=r.policy_reference, citation=r.citation, quote=r.text[:240]) for r in retrieval.results[:3]],
                has_conflicting_evidence=bool(assessment.conflicts),
                has_quality_warnings=assessment.has_quality_warnings,
                abstained=True,
                disclaimer=DISCLAIMER,
                provider=getattr(self.llm_provider, "name", None),
                model=None,
                retrieval=retrieval,
            )
        except (LLMTimeoutError, LLMProviderUnavailableError, LLMResponseFormatError) as exc:
            raise AnswerProviderUnavailableError(str(exc)) from exc

        obj = _extract_json_object(llm_response.text)
        answer_text = obj.get("answer")
        if not isinstance(answer_text, str) or not answer_text.strip():
            raise LLMResponseFormatError("LLM response missing answer text.")
        citations = _validate_citations(obj.get("citations"), retrieval)
        status = obj.get("status", assessment.status)
        if status not in {"answered", "partially_answered", "conflicting_evidence", "insufficient_evidence", "unsupported_question"}:
            status = assessment.status
        # Do not allow model to upgrade to answered when we detected conflicts/uncertain amounts.
        if assessment.status in {"conflicting_evidence", "insufficient_evidence", "unsupported_question"}:
            status = assessment.status
        if assessment.status == "partially_answered" and status == "answered":
            status = "partially_answered"
        abstained = status in {"conflicting_evidence", "insufficient_evidence", "unsupported_question", "provider_unavailable"}

        return AnswerResponse(
            question=question,
            answer=answer_text.strip(),
            answer_status=status,  # type: ignore[arg-type]
            evidence_status=retrieval.evidence_status,
            citations=citations,
            has_conflicting_evidence=bool(assessment.conflicts),
            has_quality_warnings=assessment.has_quality_warnings,
            abstained=abstained,
            disclaimer=DISCLAIMER,
            provider=llm_response.provider,
            model=llm_response.model,
            retrieval=retrieval,
        )
