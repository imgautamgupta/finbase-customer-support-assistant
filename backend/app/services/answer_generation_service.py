"""Phase 6 grounded answer generation over retrieved FinBase evidence.

The LLM is constrained to supplied retrieval evidence. The service abstains when
evidence is missing, conflicting, or too uncertain for a safe answer.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from app.config import Settings, get_settings
from app.schemas.answer_schema import AnswerResponse, AnswerStatus, Citation
from app.schemas.retrieval_schema import RetrievalResponse, RetrievalResult
from app.services.evidence_classification import (
    classify_non_supporting,
    is_heading_only_text,
    is_orphan_lead_in_text,
    is_question_only_faq_text,
)
from app.services.llm.base import (
    LLMConfigurationError,
    LLMProvider,
    LLMProviderUnavailableError,
    LLMResponse,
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

logger = logging.getLogger(__name__)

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

ANSWER_STATUSES = {
    "answered",
    "partially_answered",
    "conflicting_evidence",
    "insufficient_evidence",
    "unsupported_question",
}
ABSTAIN_STATUSES = {
    "conflicting_evidence",
    "insufficient_evidence",
    "unsupported_question",
    "provider_unavailable",
}
EXACT_AMOUNT_QUESTION_RE = re.compile(
    r"\b(how much|exact|amount|fee|charge|limit|rate|markup|penalty|interest|balance)\b"
)

_QUOTE_LIKE_CHARS = frozenset("\"'`‘’‚‛“”„‟«»″‴")
_SKIPPED_FORMATTING_CHARS = frozenset("*`")
_DASH_TRANSLATION = {
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2026": "...",
}


class AnswerGenerationError(RuntimeError):
    pass


class AnswerProviderUnavailableError(AnswerGenerationError):
    pass


class AnswerCitationValidationError(AnswerGenerationError):
    """Structured, sanitized citation validation failure.

    The route and logs only expose controlled reason/stage codes; raw model
    output, quotes and prompts are never included in diagnostics.
    """

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "citation_validation_failed",
        stage: str = "initial",
        repair_attempted: bool = False,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.stage = stage
        self.repair_attempted = repair_attempted

    def diagnostic(self) -> dict[str, Any]:
        return {
            "reason_code": self.reason_code,
            "stage": self.stage,
            "repair_attempted": self.repair_attempted,
        }


@dataclass(frozen=True)
class EvidenceAssessment:
    status: AnswerStatus
    abstain: bool
    reason: str
    conflicts: list[str]
    has_quality_warnings: bool
    uncertain_amount: bool


_AMOUNT_RE = re.compile(
    r"(?:₹|rs\.?|inr|i)\s*[0-9][0-9,]*(?:\.[0-9]+)?|[0-9][0-9,]*(?:\.[0-9]+)?\s*%",
    re.IGNORECASE,
)
_DAYS_RE = re.compile(r"\b(t\+\d+)\s*(?:business\s*)?days?\b", re.IGNORECASE)
_HOURS_RE = re.compile(r"\b(\d+)\s*(?:business\s*)?hours?\b", re.IGNORECASE)


def _extract_claim_tokens(text: str) -> dict[str, set[str]]:
    lowered = text.lower()
    return {
        "days": {m.group(1).lower() for m in _DAYS_RE.finditer(lowered)},
        "hours": {m.group(1).lower() for m in _HOURS_RE.finditer(lowered)},
        "amounts": {
            re.sub(r"\s+", "", m.group(0).lower()) for m in _AMOUNT_RE.finditer(text)
        },
    }


def _detect_conflicts(results: list[RetrievalResult], question: str) -> list[str]:
    # Conservative heuristic: conflicting timelines/amounts across relevant chunks.
    day_values: set[str] = set()
    hour_values: set[str] = set()
    amount_values: set[str] = set()
    for r in results[:5]:
        tokens = _extract_claim_tokens(r.text)
        day_values.update(tokens["days"])
        hour_values.update(tokens["hours"])
        amount_values.update(tokens["amounts"])
    conflicts: list[str] = []
    if len(day_values) > 1:
        conflicts.append(
            "Conflicting timeline values detected: " + ", ".join(sorted(day_values))
        )
    # Amount conflicts are noisy; only flag when question asks for a specific
    # figure/charge/limit/rate/timeline. Kept intentionally conservative.
    asks_specific = bool(
        re.search(
            r"\b(how much|what is|amount|fee|charge|limit|rate|markup|penalty|interest|when|timeline|refund)\b",
            question.lower(),
        )
    )
    if asks_specific and len(amount_values) > 2:
        # Too noisy as a blanket rule; do not flag generic multi-number chunks.
        pass
    return conflicts


def _asks_exact_amount(question: str) -> bool:
    return bool(EXACT_AMOUNT_QUESTION_RE.search(question.lower()))


def _is_supporting_result(result: RetrievalResult) -> bool:
    return classify_non_supporting(result.text, result.content_type) is None


def _supporting_results(results: list[RetrievalResult]) -> list[RetrievalResult]:
    return [result for result in results if _is_supporting_result(result)]


def assess_evidence(
    retrieval: RetrievalResponse,
    question: str,
    *,
    min_relevance: float | None = None,
) -> EvidenceAssessment:
    results = retrieval.results
    threshold = (
        get_settings().answer_min_relevance if min_relevance is None else min_relevance
    )

    if not retrieval.relevant_evidence_found or not results:
        return EvidenceAssessment(
            "unsupported_question",
            True,
            "No relevant evidence found.",
            [],
            bool(retrieval.has_quality_warnings),
            False,
        )

    supporting = _supporting_results(results)
    candidates = [
        result for result in supporting if result.relevance_score >= threshold
    ]
    if not candidates:
        return EvidenceAssessment(
            "insufficient_evidence",
            True,
            "No supporting evidence met the answer relevance threshold.",
            [],
            bool(retrieval.has_quality_warnings),
            False,
        )

    candidate_has_warnings = any(r.needs_manual_review for r in candidates)
    uncertain_amount = any(not r.is_reliable_for_exact_amount for r in candidates)
    conflicts = _detect_conflicts(candidates, question)

    if conflicts:
        return EvidenceAssessment(
            "conflicting_evidence",
            True,
            "Conflicting evidence detected.",
            conflicts,
            candidate_has_warnings,
            uncertain_amount,
        )

    asks_exact_amount = _asks_exact_amount(question)
    clean_candidates = [r for r in candidates if not r.needs_manual_review]

    if clean_candidates:
        # Clean supporting evidence exists at or above the answer threshold.
        # Lower-ranked flagged chunks (or unrelated non-supporting chunks) must
        # not blanket-downgrade an answer; post-citation validation evaluates
        # the evidence actually cited.
        return EvidenceAssessment(
            "answered",
            False,
            "Sufficient clean supporting evidence.",
            [],
            False,
            False,
        )

    # Only flagged supporting evidence is available.
    if asks_exact_amount and all(
        not r.is_reliable_for_exact_amount for r in candidates
    ):
        return EvidenceAssessment(
            "insufficient_evidence",
            True,
            "Only uncertain amount evidence found.",
            [],
            True,
            True,
        )

    return EvidenceAssessment(
        "partially_answered",
        False,
        "Only evidence with quality warnings is available.",
        [],
        True,
        uncertain_amount,
    )


def _select_prompt_results(
    retrieval: RetrievalResponse, *, min_relevance: float | None = None
) -> list[RetrievalResult]:
    threshold = (
        get_settings().answer_min_relevance if min_relevance is None else min_relevance
    )
    supporting = _supporting_results(retrieval.results)
    eligible = [r for r in supporting if r.relevance_score >= threshold]
    pool = eligible or supporting
    # Keep retrieval/ranking order and provide both clean and warning-bearing
    # supporting chunks: warning-bearing chunks may carry the only complete
    # answer, and the post-citation step judges quality from what was actually
    # cited rather than downgrading merely because a flagged chunk was visible.
    return pool[:5]


def _evidence_prompt_lines(results: list[RetrievalResult]) -> list[str]:
    lines = []
    for r in results:
        lines.append(
            json.dumps(
                {
                    "chunk_id": r.chunk_id,
                    "source": r.source,
                    "page_number": r.page_number,
                    "section": r.section,
                    "policy_reference": r.policy_reference,
                    "citation": r.citation,
                    "data_quality_flags": r.data_quality_flags,
                    "is_reliable_for_exact_amount": r.is_reliable_for_exact_amount,
                    "text": r.text,
                },
                ensure_ascii=False,
            )
        )
    return lines


def _build_prompt(
    question: str,
    retrieval: RetrievalResponse,
    assessment: EvidenceAssessment,
    *,
    min_relevance: float | None = None,
) -> tuple[str, str]:
    system = (
        "You are FinBase's internal customer support assistant. "
        "Answer ONLY using the supplied evidence chunks. "
        "Do not use outside knowledge. Do not invent policy details, numbers, dates, rates, fees, limits, or citations. "
        "Policy chunks can begin mid-sentence because of chunk boundaries; interpret each chunk as written and apply explicit policy conditions (including 'or' clauses) when they match the user's scenario. "
        "Match policy conditions by meaning rather than exact wording: wording such as a payment appearing successful or pending does not rule out a policy that applies when money is debited and the beneficiary does not receive credit. "
        "If evidence is insufficient, conflicting, or uncertain for an exact figure, say so clearly. "
        "Never fabricate citations. Every citation must reference a supplied chunk_id. "
        "Cite only chunks that directly support the answer; never cite a heading, front matter, an FAQ question alone, or an incomplete lead-in. "
        "Prefer clean evidence chunks when they answer the question, and do not present exact figures from chunks with quality warnings as verified. "
        "Return STRICT JSON only with keys: answer (string), citations (array of objects with chunk_id and quote), status (one of answered,partially_answered,conflicting_evidence,insufficient_evidence,unsupported_question). "
        "Use only chunk_ids from evidence. Quote must be a short excerpt copied from that chunk; preserve figures exactly as shown in the source."
    )
    prompt_results = _select_prompt_results(retrieval, min_relevance=min_relevance)
    evidence_lines = _evidence_prompt_lines(prompt_results)
    user = (
        f"Question:\n{question}\n\n"
        f"Evidence assessment:\n{json.dumps({'status': assessment.status, 'reason': assessment.reason, 'conflicts': assessment.conflicts, 'has_quality_warnings': assessment.has_quality_warnings}, ensure_ascii=False)}\n\n"
        f"Evidence chunks (JSON lines):\n" + "\n".join(evidence_lines) +
        "\n\nRules: if status is conflicting_evidence or insufficient_evidence or unsupported_question, abstain and explain. "
        "If evidence has quality warnings or truncated/ambiguous amounts, do not state exact figures confidently."
    )
    return system, user


def _build_repair_prompt(
    question: str,
    retrieval: RetrievalResponse,
    assessment: EvidenceAssessment,
    *,
    reason_code: str,
    min_relevance: float | None = None,
) -> tuple[str, str]:
    system = (
        "You are FinBase's internal customer support assistant. "
        "Your previous response failed citation validation. "
        "Return STRICT JSON only with keys: answer (string), citations (array of objects with chunk_id and quote), status (one of answered,partially_answered,conflicting_evidence,insufficient_evidence,unsupported_question). "
        "Use ONLY chunk_ids from the supplied evidence below, copied exactly. "
        "Each quote must be a short excerpt copied from that chunk's text; do not cite headings or FAQ questions alone. "
        "Do not use outside knowledge or invent details or citations."
    )
    prompt_results = _select_prompt_results(retrieval, min_relevance=min_relevance)
    evidence_lines = _evidence_prompt_lines(prompt_results)
    user = (
        f"Question:\n{question}\n\n"
        f"Previous response validation failure code: {reason_code}\n"
        f"Evidence assessment status: {assessment.status}\n\n"
        f"Allowed evidence chunks (JSON lines; these are the only permitted chunk_ids):\n"
        + "\n".join(evidence_lines)
        + "\n\nRewrite the answer as strict JSON and cite only the allowed evidence chunks above."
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


def _normalize_for_quote_match(text: str) -> tuple[str, list[int]]:
    """Return a comparison-normalized string plus original index per char.

    Tolerates whitespace/newline changes, quotation-mark differences, markdown
    emphasis/backticks, dash variants and ``I``/``₹`` glyph differences. Original
    source text is never rewritten; the returned positions are used to extract
    the canonical original excerpt for display.
    """

    normalized: list[str] = []
    positions: list[int] = []
    last_was_space = True
    for index, original_char in enumerate(text):
        raw_char = _DASH_TRANSLATION.get(original_char, original_char)
        if raw_char.isspace():
            if not last_was_space and normalized:
                normalized.append(" ")
                positions.append(index)
                last_was_space = True
            continue
        if raw_char in _SKIPPED_FORMATTING_CHARS or raw_char in _QUOTE_LIKE_CHARS:
            continue
        category = unicodedata.category(raw_char)
        if category.startswith("C"):
            continue
        if raw_char == "₹":
            lowered_chars = "i"
        else:
            lowered_chars = raw_char.lower()
        for lowered in lowered_chars:
            if lowered.isspace():
                if not last_was_space and normalized:
                    normalized.append(" ")
                    positions.append(index)
                    last_was_space = True
                continue
            normalized.append(lowered)
            positions.append(index)
            last_was_space = False
    return "".join(normalized), positions


def _map_normalized_span(query: str, source_text: str) -> str | None:
    normalized_query, _ = _normalize_for_quote_match(query)
    normalized_query = normalized_query.strip()
    normalized_query = re.sub(r"^(?:\.\.\.\s*)+", "", normalized_query)
    normalized_query = re.sub(r"(?:\s*\.\.\.)+$", "", normalized_query).strip()
    if not normalized_query:
        return None
    normalized_source, positions = _normalize_for_quote_match(source_text)
    start_index = normalized_source.find(normalized_query)
    if start_index < 0:
        return None
    end_normalized_index = start_index + len(normalized_query) - 1
    original_start = positions[start_index]
    original_end = positions[end_normalized_index] + 1
    return source_text[original_start:original_end]


def _quote_support_reason(quote_text: str, source: RetrievalResult) -> str | None:
    stripped = quote_text.strip()
    if not any(char.isalnum() for char in stripped):
        return "quote_not_meaningful"
    if is_question_only_faq_text(stripped):
        return "non_supporting_question_only_faq"
    if is_heading_only_text(stripped):
        return "non_supporting_heading_only"
    if is_orphan_lead_in_text(stripped):
        return "non_supporting_orphan_lead_in"
    if source.content_type == "faq":
        # Reject quotes that are only the FAQ question stem, even if the
        # trailing question mark was omitted. A supporting quote from an FAQ
        # chunk must include some of the answer text.
        first_question_mark = source.text.find("?")
        if first_question_mark >= 0:
            question_prefix = source.text[: first_question_mark + 1]
            canonical_question = (
                _normalize_for_quote_match(question_prefix)[0].strip().rstrip("?").strip()
            )
            canonical_stripped = (
                _normalize_for_quote_match(stripped)[0].strip().rstrip("?").strip()
            )
            if canonical_stripped and canonical_question.endswith(canonical_stripped):
                return "non_supporting_question_only_faq"
    return None


_LLM_ABSTAIN_STATUSES = {
    "conflicting_evidence",
    "insufficient_evidence",
    "unsupported_question",
}


def _is_abstaining_empty_citation_response(status: Any, raw_citations: Any) -> bool:
    """An explicit safe abstention may legitimately carry no citations."""

    return (
        isinstance(status, str)
        and status in _LLM_ABSTAIN_STATUSES
        and (raw_citations is None or raw_citations == [])
    )


def _validate_citations(
    raw_citations: Any,
    retrieval: RetrievalResponse,
    *,
    min_relevance: float | None = None,
) -> list[Citation]:
    threshold = (
        get_settings().answer_min_relevance if min_relevance is None else min_relevance
    )
    if not isinstance(raw_citations, list):
        raise AnswerCitationValidationError(
            "Citations must be a list.",
            reason_code="invalid_citations_type",
        )
    by_id = {r.chunk_id: r for r in retrieval.results}
    validated: list[Citation] = []
    seen: set[str] = set()
    for item in raw_citations:
        if not isinstance(item, dict):
            raise AnswerCitationValidationError(
                "Each citation must be an object.",
                reason_code="invalid_citation_item",
            )
        chunk_id = item.get("chunk_id")
        quote = item.get("quote")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise AnswerCitationValidationError(
                "Citation chunk_id is missing.",
                reason_code="missing_chunk_id",
            )
        normalized_chunk_id = chunk_id.strip()
        source = by_id.get(normalized_chunk_id)
        if source is None:
            raise AnswerCitationValidationError(
                "Citation references a chunk_id that is not in the retrieved evidence.",
                reason_code="unknown_chunk_id",
            )
        if not isinstance(quote, str) or not quote.strip():
            raise AnswerCitationValidationError(
                "Citation quote is missing.",
                reason_code="missing_quote",
            )
        classification = classify_non_supporting(source.text, source.content_type)
        if classification is not None:
            raise AnswerCitationValidationError(
                "Citation references non-supporting evidence (heading, front matter, question-only FAQ, or orphan lead-in).",
                reason_code=f"non_supporting_{classification}",
            )
        if source.relevance_score < threshold:
            raise AnswerCitationValidationError(
                "Citation references evidence below the answer relevance threshold.",
                reason_code="citation_below_answer_threshold",
            )
        canonical_quote = _map_normalized_span(quote, source.text)
        if canonical_quote is None:
            raise AnswerCitationValidationError(
                "Citation quote is not present in the cited evidence chunk.",
                reason_code="quote_not_found",
            )
        quote_reason = _quote_support_reason(canonical_quote, source)
        if quote_reason is not None:
            raise AnswerCitationValidationError(
                "Citation quote consists only of non-supporting question/heading text.",
                reason_code=quote_reason,
            )
        if normalized_chunk_id in seen:
            continue
        seen.add(normalized_chunk_id)
        validated.append(
            Citation(
                chunk_id=source.chunk_id,
                source=source.source,
                page_number=source.page_number,
                section=source.section,
                policy_reference=source.policy_reference,
                citation=source.citation,
                quote=canonical_quote[:500],
            )
        )
    if not validated:
        raise AnswerCitationValidationError(
            "At least one valid citation is required for a grounded answer.",
            reason_code="no_valid_citations",
        )
    return validated


def _cited_evidence_status(cited_results: list[RetrievalResult]) -> str:
    if not cited_results:
        return "no_relevant_evidence"
    flagged = [r.needs_manual_review for r in cited_results]
    if all(flagged):
        return "uncertain_evidence_only"
    if any(flagged):
        return "mixed_quality_evidence"
    return "clean_evidence"


def _resolve_answer_status(
    *,
    assessment: EvidenceAssessment,
    llm_status: Any,
    cited_results: list[RetrievalResult],
    question: str,
    min_relevance: float,
) -> tuple[AnswerStatus, bool, bool]:
    """Return (status, abstained, overridden_uncertain_amount)."""

    status = (
        llm_status
        if isinstance(llm_status, str) and llm_status in ANSWER_STATUSES
        else assessment.status
    )
    cited_warnings = any(r.needs_manual_review for r in cited_results)
    asks_exact = _asks_exact_amount(question)
    all_cited_unreliable = all(
        not r.is_reliable_for_exact_amount for r in cited_results
    )

    if status in ABSTAIN_STATUSES:
        if cited_warnings and asks_exact and all_cited_unreliable:
            return "insufficient_evidence", True, True
        return status, True, False  # type: ignore[return-value]

    if cited_warnings:
        if asks_exact and all_cited_unreliable:
            return "insufficient_evidence", True, True
        return "partially_answered", False, False

    if assessment.status == "answered":
        # Block unexplained LLM downgrade answered -> partially_answered when the
        # cited evidence is clean. Explicit insufficiencies/conflicts above are
        # preserved.
        if status == "partially_answered":
            return "answered", False, False
        return "answered", False, False

    # Assessment had only flagged supporting candidates above the threshold; if
    # the model cites clean evidence that still meets the answer threshold we can
    # accept answered, otherwise keep the conservative partial status.
    if status == "answered":
        if all(r.relevance_score >= min_relevance for r in cited_results):
            return "answered", False, False
        return "partially_answered", False, False
    return "partially_answered", False, False


def _abstain_citations(retrieval: RetrievalResponse) -> list[Citation]:
    supporting = _supporting_results(retrieval.results)[:3]
    return [
        Citation(
            chunk_id=r.chunk_id,
            source=r.source,
            page_number=r.page_number,
            section=r.section,
            policy_reference=r.policy_reference,
            citation=r.citation,
            quote=r.text[:240],
        )
        for r in supporting
    ]


class AnswerGenerationService:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        retrieval_service: RetrievalService | None = None,
        llm_provider: LLMProvider | None = None,
    ):
        self.settings = settings or get_settings()
        self.retrieval_service = retrieval_service or RetrievalService.from_settings(
            self.settings
        )
        self.llm_provider = llm_provider or get_llm_provider(self.settings)

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "AnswerGenerationService":
        return cls(settings=settings or get_settings())

    def _provider_generate(
        self, *, system_prompt: str, user_prompt: str
    ) -> LLMResponse:
        try:
            return self.llm_provider.generate(
                system_prompt=system_prompt, user_prompt=user_prompt
            )
        except LLMConfigurationError as exc:
            raise AnswerProviderUnavailableError(str(exc)) from exc
        except (LLMTimeoutError, LLMProviderUnavailableError, LLMResponseFormatError) as exc:
            raise AnswerProviderUnavailableError(str(exc)) from exc

    @staticmethod
    def _parse_answer_payload(text: str) -> tuple[str, Any, Any]:
        obj = _extract_json_object(text)
        answer_text = obj.get("answer")
        if not isinstance(answer_text, str) or not answer_text.strip():
            raise LLMResponseFormatError("LLM response missing answer text.")
        return answer_text.strip(), obj.get("citations"), obj.get("status")
    def answer_question(self, *, question: str, top_k: int | None = None) -> AnswerResponse:
        if not isinstance(question, str) or not question.strip():
            raise RetrievalInputError("question must not be empty.")

        try:
            retrieval = self.retrieval_service.search(question=question, top_k=top_k)
        except (RetrievalInputError, RetrievalIndexUnavailableError, RetrievalError):
            raise

        min_relevance = self.settings.answer_min_relevance
        assessment = assess_evidence(
            retrieval, question, min_relevance=min_relevance
        )

        if assessment.abstain:
            answer = (
                CONFLICT_ANSWER
                if assessment.status == "conflicting_evidence"
                else (
                    UNSUPPORTED_ANSWER
                    if assessment.status == "unsupported_question"
                    else INSUFFICIENT_ANSWER
                )
            )
            if (
                assessment.uncertain_amount
                and assessment.status == "insufficient_evidence"
            ):
                answer = UNCERTAIN_AMOUNT_ANSWER
            return AnswerResponse(
                question=question,
                answer=answer,
                answer_status=assessment.status,
                evidence_status=retrieval.evidence_status,
                citations=_abstain_citations(retrieval),
                has_conflicting_evidence=bool(assessment.conflicts),
                has_quality_warnings=assessment.has_quality_warnings,
                abstained=True,
                disclaimer=DISCLAIMER,
                provider=getattr(self.llm_provider, "name", None),
                model=getattr(self.settings, "llm_model", None),
                retrieval=retrieval,
            )

        system, user = _build_prompt(
            question, retrieval, assessment, min_relevance=min_relevance
        )
        try:
            llm_response = self.llm_provider.generate(
                system_prompt=system, user_prompt=user
            )
        except LLMConfigurationError:
            return AnswerResponse(
                question=question,
                answer=PROVIDER_UNAVAILABLE_ANSWER,
                answer_status="provider_unavailable",
                evidence_status=retrieval.evidence_status,
                citations=_abstain_citations(retrieval),
                has_conflicting_evidence=bool(assessment.conflicts),
                has_quality_warnings=assessment.has_quality_warnings,
                abstained=True,
                disclaimer=DISCLAIMER,
                provider=getattr(self.llm_provider, "name", None),
                model=None,
                retrieval=retrieval,
            )
        except (
            LLMTimeoutError,
            LLMProviderUnavailableError,
            LLMResponseFormatError,
        ) as exc:
            raise AnswerProviderUnavailableError(str(exc)) from exc

        repair_attempted = False
        parse_error: LLMResponseFormatError | None = None
        citation_error: AnswerCitationValidationError | None = None
        answer_text: str | None = None
        raw_citations: Any = None
        raw_status: Any = assessment.status

        try:
            answer_text, raw_citations, raw_status = self._parse_answer_payload(
                llm_response.text
            )
            citations = (
                []
                if _is_abstaining_empty_citation_response(raw_status, raw_citations)
                else _validate_citations(
                    raw_citations, retrieval, min_relevance=min_relevance
                )
            )
        except LLMResponseFormatError as exc:
            parse_error = exc
            citation_error = None
        except AnswerCitationValidationError as exc:
            citation_error = exc
            parse_error = None

        if parse_error is not None or citation_error is not None:
            initial_reason = (
                "malformed_response"
                if parse_error is not None
                else citation_error.reason_code  # type: ignore[union-attr]
            )
            logger.warning(
                "answer_response_repair_attempted reason_code=%s stage=initial",
                initial_reason,
            )
            repair_attempted = True
            repair_system, repair_user = _build_repair_prompt(
                question,
                retrieval,
                assessment,
                reason_code=initial_reason,
                min_relevance=min_relevance,
            )
            llm_response = self._provider_generate(
                system_prompt=repair_system, user_prompt=repair_user
            )
            if parse_error is not None:
                # Preserve the existing malformed-provider-output contract unless
                # the repaired response fails citation validation below.
                answer_text, raw_citations, raw_status = self._parse_answer_payload(
                    llm_response.text
                )
                try:
                    citations = (
                        []
                        if _is_abstaining_empty_citation_response(
                            raw_status, raw_citations
                        )
                        else _validate_citations(
                            raw_citations, retrieval, min_relevance=min_relevance
                        )
                    )
                except AnswerCitationValidationError as exc:
                    failure = AnswerCitationValidationError(
                        "The generated answer failed citation validation after one repair attempt.",
                        reason_code=exc.reason_code,
                        stage="repair",
                        repair_attempted=True,
                    )
                    logger.warning(
                        "answer_citation_validation_failed reason_code=%s stage=repair repair_attempted=true",
                        failure.reason_code,
                    )
                    raise failure from exc
            else:
                try:
                    answer_text, raw_citations, raw_status = self._parse_answer_payload(
                        llm_response.text
                    )
                except LLMResponseFormatError as exc:
                    failure = AnswerCitationValidationError(
                        "The repaired answer response was malformed.",
                        reason_code="repair_malformed_response",
                        stage="repair",
                        repair_attempted=True,
                    )
                    logger.warning(
                        "answer_citation_validation_failed reason_code=%s stage=repair repair_attempted=true",
                        failure.reason_code,
                    )
                    raise failure from exc
                try:
                    citations = (
                        []
                        if _is_abstaining_empty_citation_response(
                            raw_status, raw_citations
                        )
                        else _validate_citations(
                            raw_citations, retrieval, min_relevance=min_relevance
                        )
                    )
                except AnswerCitationValidationError as exc:
                    failure = AnswerCitationValidationError(
                        "The generated answer failed citation validation after one repair attempt.",
                        reason_code=exc.reason_code,
                        stage="repair",
                        repair_attempted=True,
                    )
                    logger.warning(
                        "answer_citation_validation_failed reason_code=%s stage=repair repair_attempted=true",
                        failure.reason_code,
                    )
                    raise failure from exc

        assert answer_text is not None
        by_id = {r.chunk_id: r for r in retrieval.results}
        cited_results = [by_id[c.chunk_id] for c in citations]
        final_status, abstained, overridden_uncertain = _resolve_answer_status(
            assessment=assessment,
            llm_status=raw_status,
            cited_results=cited_results,
            question=question,
            min_relevance=min_relevance,
        )
        has_quality_warnings = any(r.needs_manual_review for r in cited_results)
        if overridden_uncertain:
            answer_text = UNCERTAIN_AMOUNT_ANSWER
        evidence_status = (
            _cited_evidence_status(cited_results)
            if cited_results
            else retrieval.evidence_status
        )

        return AnswerResponse(
            question=question,
            answer=answer_text,
            answer_status=final_status,
            evidence_status=evidence_status,  # type: ignore[arg-type]
            citations=citations,
            has_conflicting_evidence=bool(assessment.conflicts),
            has_quality_warnings=has_quality_warnings,
            abstained=abstained,
            disclaimer=DISCLAIMER,
            provider=llm_response.provider,
            model=llm_response.model,
            retrieval=retrieval,
        )
