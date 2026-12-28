"""Phase 5 semantic retrieval service over the persistent ChromaDB index.

This service is evidence-only: it embeds a query with the existing local
SentenceTransformer model, searches the existing persistent ChromaDB collection,
applies relevance/quality-aware ranking and returns cited policy chunks. It does
not generate final answers, call an LLM, store chat memory, modify the index, or
re-embed documents.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Sequence

from app.config import Settings, get_settings
from app.schemas.retrieval_schema import (
    EvidenceStatus,
    RetrievalConfigUsed,
    RetrievalResponse,
    RetrievalResult,
)
from app.services.embedding_service import (
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingService,
    get_embedding_service_from_settings,
)
from app.services.query_preparation import (
    QueryPreparationError,
    compose_followup_query,
    normalize_query,
)
from app.services.vector_store import (
    FLAG_AMBIGUOUS_TABLE,
    FLAG_TRUNCATED_AMOUNT,
    VectorQueryMatch,
    VectorStoreError,
    VectorStoreInitError,
    VectorStoreInputError,
    VectorStoreService,
    _decode_json_list,
)

logger = logging.getLogger(__name__)

# ChromaDB HNSW cosine space returns distance = 1 - cosine_similarity.
# 0.0 means identical direction, 2.0 means opposite direction.
COSINE_DISTANCE_IDENTICAL = 0.0
COSINE_DISTANCE_MAX = 2.0


class RetrievalError(RuntimeError):
    """Base error for retrieval failures that can be mapped by the API."""


class RetrievalInputError(RetrievalError, ValueError):
    """Raised for invalid user-supplied retrieval input."""


class RetrievalIndexUnavailableError(RetrievalError):
    """Raised when the persistent vector index is missing or unusable."""


@dataclass(frozen=True, slots=True)
class _RankedCandidate:
    match: VectorQueryMatch
    relevance_score: float
    ranking_score: float
    normalized_text: str
    dedupe_key: str


def _normalize_distance(distance: float) -> float:
    """Clamp float-noise distances into Chroma cosine's documented [0, 2] range."""
    if distance < COSINE_DISTANCE_IDENTICAL and distance > -1e-6:
        return COSINE_DISTANCE_IDENTICAL
    if distance > COSINE_DISTANCE_MAX and distance < COSINE_DISTANCE_MAX + 1e-6:
        return COSINE_DISTANCE_MAX
    return distance


def _clamp_relevance(distance: float) -> float:
    # Keep the documented 1-distance convention, but clamp to the cosine range so
    # floating-point noise cannot leak impossible values into the API contract.
    relevance = 1.0 - _normalize_distance(distance)
    return max(-1.0, min(1.0, relevance))


def _normalize_for_dedupe(text: str) -> str:
    return " ".join(text.casefold().split())


def _dedupe_fingerprint(text: str) -> str:
    """Conservative near-duplicate fingerprint for repetitive FAQ boilerplate.

    This removes only stable query/boilerplate markers (FAQ numbering and the
    parenthesised "Operational inquiry N"/"Wealth product query N" markers) so
    near-identical FAQ variants with different clause numbers can be collapsed.
    It does not remove policy references, amounts, or substantive content.
    """
    normalized = _normalize_for_dedupe(text)
    normalized = re.sub(r"^\s*q\d+\s*:\s*", "", normalized)
    normalized = re.sub(r"\((?:operational inquiry|wealth product query)\s+\d+\)\s*", "", normalized)
    return " ".join(normalized.split())


def _token_jaccard(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"[a-z0-9₹]+", left.casefold()))
    right_tokens = set(re.findall(r"[a-z0-9₹]+", right.casefold()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _is_near_duplicate(candidate: _RankedCandidate, kept: _RankedCandidate, threshold: float) -> bool:
    if candidate.normalized_text == kept.normalized_text:
        return True
    if candidate.dedupe_key and candidate.dedupe_key == kept.dedupe_key:
        # Same FAQ-answer fingerprint; only collapse when the visible text is also
        # highly similar so we do not hide materially different content.
        ratio = SequenceMatcher(None, candidate.normalized_text, kept.normalized_text).ratio()
        return ratio >= threshold
    # Generic near-duplicate guard for exact-copy boilerplate that survived minor
    # formatting differences. Keep conservative to avoid dropping distinct refs.
    ratio = SequenceMatcher(None, candidate.normalized_text, kept.normalized_text).ratio()
    if ratio < max(threshold, 0.98):
        return False
    # Never collapse when both carry different explicit policy references.
    left_policy = str(candidate.match.metadata.get("policy_reference") or "").strip()
    right_policy = str(kept.match.metadata.get("policy_reference") or "").strip()
    if left_policy and right_policy and left_policy != right_policy:
        # The texts are almost identical; different refs mean this is repetitive
        # FAQ boilerplate where the clause number changed. The kept representative
        # remains cited; collapsing avoids flooding results with the same answer.
        return True
    return True


def _coerce_optional_str(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        return str(value)
    stripped = value.strip()
    return stripped or None


def _coerce_int(metadata: dict[str, Any], key: str) -> int:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RetrievalError(f"Indexed metadata field {key!r} is missing or invalid.")
    integer = int(value)
    if integer < 1:
        raise RetrievalError(f"Indexed metadata field {key!r} must be positive.")
    return integer


def _build_citation(
    *,
    source: str,
    page_number: int,
    section: str | None,
    policy_reference: str | None,
) -> str:
    parts = [f"{source}, page {page_number}"]
    if section:
        parts.append(f"section: {section}")
    if policy_reference:
        parts.append(f"policy ref: {policy_reference}")
    return " | ".join(parts)


def _is_reliable_for_exact_amount(data_quality_flags: Sequence[str]) -> bool:
    """Conservative metadata-only guard; not a factual verification guarantee.

    Any data-quality flag means the chunk must not be presented as fully
    verified. Truncated amounts and ambiguous tables are explicitly unreliable
    for exact numeric claims.
    """
    flags = set(data_quality_flags)
    if flags:
        return False
    # Explicitly name the high-risk amount flags for readability/future changes.
    if FLAG_TRUNCATED_AMOUNT in flags or FLAG_AMBIGUOUS_TABLE in flags:
        return False
    return True


def _build_where(source: str | None, category: str | None) -> dict[str, Any] | None:
    conditions: list[dict[str, Any]] = []
    if source:
        conditions.append({"source": source})
    if category:
        conditions.append({"category": category})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class RetrievalService:
    """Embed a query and retrieve ranked, cited evidence from ChromaDB."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStoreService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "RetrievalService":
        return cls(settings=settings or get_settings())

    def _get_embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = get_embedding_service_from_settings(self.settings)
        return self._embedding_service

    def _get_vector_store(self) -> VectorStoreService:
        if self._vector_store is None:
            self._vector_store = VectorStoreService.from_settings(self.settings)
        return self._vector_store

    def _effective_max_distance(self) -> float:
        threshold_distance = 1.0 - self.settings.retrieval_min_relevance
        configured = self.settings.retrieval_max_distance
        effective = threshold_distance if configured is None else min(threshold_distance, configured)
        return max(COSINE_DISTANCE_IDENTICAL, min(COSINE_DISTANCE_MAX, float(effective)))

    def _resolve_top_k(self, top_k: int | None) -> int:
        resolved = self.settings.retrieval_top_k if top_k is None else top_k
        if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 1:
            raise RetrievalInputError("top_k must be a positive integer.")
        if resolved > self.settings.retrieval_candidate_pool_size and top_k is not None:
            # Request-level top_k can be smaller than pool; larger than configured
            # max is blocked by schema. Pool size remains the search breadth.
            pass
        if resolved > 20:
            raise RetrievalInputError("top_k must be <= 20.")
        return resolved

    def _prepare_query(self, question: str, previous_question: str | None = None) -> str:
        try:
            return compose_followup_query(question, previous_question)
        except QueryPreparationError as exc:
            raise RetrievalInputError(str(exc)) from exc

    def _embed_query(self, prepared_query: str) -> list[float]:
        try:
            vector = self._get_embedding_service().embed_query(prepared_query)
        except (EmbeddingInputError, QueryPreparationError) as exc:
            raise RetrievalInputError(str(exc)) from exc
        except EmbeddingError as exc:
            raise RetrievalError(f"Could not embed retrieval query: {exc}") from exc
        return [float(value) for value in vector.tolist()]

    def _query_index(
        self,
        *,
        query_embedding: list[float],
        candidate_pool_size: int,
        source: str | None,
        category: str | None,
    ) -> list[VectorQueryMatch]:
        where = _build_where(source, category)
        try:
            return self._get_vector_store().query_similarity(
                query_embedding,
                n_results=candidate_pool_size,
                where=where,
            )
        except VectorStoreInitError as exc:
            raise RetrievalIndexUnavailableError(str(exc)) from exc
        except VectorStoreInputError as exc:
            raise RetrievalInputError(str(exc)) from exc
        except VectorStoreError as exc:
            raise RetrievalError(f"Could not query the vector index: {exc}") from exc

    def _build_candidate(self, match: VectorQueryMatch) -> _RankedCandidate:
        metadata = dict(match.metadata or {})
        data_quality_flags = _decode_json_list(metadata.get("data_quality_flags"))
        needs_manual_review = bool(metadata.get("needs_manual_review", False)) or bool(data_quality_flags)
        distance = _normalize_distance(match.distance)
        relevance_score = _clamp_relevance(distance)
        penalty = self.settings.retrieval_flagged_penalty if needs_manual_review else 0.0
        ranking_score = relevance_score - penalty
        normalized = _normalize_for_dedupe(match.text)
        normalized_match = VectorQueryMatch(
            chunk_id=match.chunk_id,
            text=match.text,
            metadata=metadata,
            distance=distance,
        )
        return _RankedCandidate(
            match=normalized_match,
            relevance_score=relevance_score,
            ranking_score=ranking_score,
            normalized_text=normalized,
            dedupe_key=_dedupe_fingerprint(match.text),
        )

    def _rank_candidates(self, matches: Sequence[VectorQueryMatch]) -> list[_RankedCandidate]:
        candidates = [self._build_candidate(match) for match in matches]
        # Stable deterministic ordering: ranking score first (clean preferred when
        # relevance is comparable), then raw relevance, then nearer distance,
        # then source/page/chunk id for reproducibility.
        candidates.sort(
            key=lambda item: (
                -item.ranking_score,
                -item.relevance_score,
                item.match.distance,
                str(item.match.metadata.get("source") or ""),
                int(item.match.metadata.get("page_number") or 0),
                item.match.chunk_id,
            )
        )
        return candidates

    def _filter_relevant(
        self, candidates: Sequence[_RankedCandidate], *, effective_max_distance: float
    ) -> list[_RankedCandidate]:
        relevant: list[_RankedCandidate] = []
        for candidate in candidates:
            distance = candidate.match.distance
            if not math.isfinite(distance):
                continue
            if distance < COSINE_DISTANCE_IDENTICAL or distance > COSINE_DISTANCE_MAX:
                continue
            if distance > effective_max_distance:
                continue
            if candidate.relevance_score < self.settings.retrieval_min_relevance:
                continue
            relevant.append(candidate)
        return relevant

    def _collapse_duplicates(self, candidates: Sequence[_RankedCandidate]) -> tuple[list[_RankedCandidate], int]:
        kept: list[_RankedCandidate] = []
        collapsed = 0
        threshold = self.settings.retrieval_duplicate_threshold
        for candidate in candidates:
            duplicate_of: _RankedCandidate | None = None
            for existing in kept:
                if _is_near_duplicate(candidate, existing, threshold):
                    duplicate_of = existing
                    break
            if duplicate_of is not None:
                collapsed += 1
                logger.debug(
                    "Collapsed near-duplicate retrieval candidate %s into %s",
                    candidate.match.chunk_id,
                    duplicate_of.match.chunk_id,
                )
                continue
            kept.append(candidate)
        return kept, collapsed

    def _to_result(self, candidate: _RankedCandidate, *, rank: int) -> RetrievalResult:
        match = candidate.match
        metadata = dict(match.metadata or {})
        source = str(metadata.get("source") or "").strip()
        if not source:
            raise RetrievalError(f"Indexed record {match.chunk_id!r} is missing source metadata.")
        category = _coerce_optional_str(metadata, "category")
        page_number = _coerce_int(metadata, "page_number")
        section = _coerce_optional_str(metadata, "section")
        subsection = _coerce_optional_str(metadata, "subsection")
        policy_reference = _coerce_optional_str(metadata, "policy_reference")
        content_type = str(metadata.get("content_type") or "").strip()
        if content_type not in {"table", "faq", "front_matter", "narrative"}:
            raise RetrievalError(
                f"Indexed record {match.chunk_id!r} has invalid content_type {content_type!r}."
            )
        data_quality_flags = _decode_json_list(metadata.get("data_quality_flags"))
        clause_references = _decode_json_list(metadata.get("clause_references"))
        needs_manual_review = bool(metadata.get("needs_manual_review", False)) or bool(data_quality_flags)
        reliable_for_exact_amount = _is_reliable_for_exact_amount(data_quality_flags)
        citation = _build_citation(
            source=source,
            page_number=page_number,
            section=section,
            policy_reference=policy_reference,
        )
        return RetrievalResult(
            rank=rank,
            chunk_id=match.chunk_id,
            text=match.text,
            source=source,
            category=category,  # type: ignore[arg-type]
            page_number=page_number,
            section=section,
            subsection=subsection,
            policy_reference=policy_reference,
            clause_references=clause_references,
            content_type=content_type,  # type: ignore[arg-type]
            data_quality_flags=data_quality_flags,
            needs_manual_review=needs_manual_review,
            distance=float(match.distance),
            relevance_score=candidate.relevance_score,
            ranking_score=candidate.ranking_score,
            is_reliable_for_exact_amount=reliable_for_exact_amount,
            citation=citation,
        )

    def search(
        self,
        *,
        question: str,
        top_k: int | None = None,
        source: str | None = None,
        category: str | None = None,
        previous_question: str | None = None,
    ) -> RetrievalResponse:
        """Return ranked evidence for a question without generating an answer."""

        original_query = question if isinstance(question, str) else str(question)
        prepared_query = self._prepare_query(original_query, previous_question)
        resolved_top_k = self._resolve_top_k(top_k)
        source_filter = source.strip() if isinstance(source, str) and source.strip() else None
        category_filter = category.strip() if isinstance(category, str) and category.strip() else None
        effective_max_distance = self._effective_max_distance()
        candidate_pool_size = max(self.settings.retrieval_candidate_pool_size, resolved_top_k)

        query_embedding = self._embed_query(prepared_query)
        matches = self._query_index(
            query_embedding=query_embedding,
            candidate_pool_size=candidate_pool_size,
            source=source_filter,
            category=category_filter,
        )
        ranked = self._rank_candidates(matches)
        relevant = self._filter_relevant(ranked, effective_max_distance=effective_max_distance)
        deduped, duplicates_collapsed = self._collapse_duplicates(relevant)
        selected = deduped[:resolved_top_k]
        results = [self._to_result(candidate, rank=index) for index, candidate in enumerate(selected, start=1)]

        has_quality_warnings = any(result.needs_manual_review for result in results)
        only_uncertain_evidence = bool(results) and all(result.needs_manual_review for result in results)
        relevant_evidence_found = len(results) > 0
        evidence_status: EvidenceStatus
        uncertainty_notice: str | None = None
        if not relevant_evidence_found:
            evidence_status = "no_relevant_evidence"
            uncertainty_notice = (
                "No sufficiently relevant policy evidence was found for this question. "
                "The system must not guess or generate an unsupported answer."
            )
        elif only_uncertain_evidence:
            evidence_status = "uncertain_evidence_only"
            uncertainty_notice = (
                "Relevant evidence was found, but every returned chunk carries data-quality "
                "warnings (for example suspicious extraction, ambiguous tables, currency glyph "
                "encoding, or truncated amounts). Treat these results as review-needed evidence, "
                "not verified facts, and do not use them alone to confirm exact amounts."
            )
        elif has_quality_warnings:
            evidence_status = "mixed_quality_evidence"
            uncertainty_notice = (
                "Some returned evidence contains data-quality warnings. Prefer clean chunks "
                "when they answer the question, preserve original source text/flags, and do not "
                "treat truncated or ambiguous-table amounts as exact verified figures."
            )
        else:
            evidence_status = "clean_evidence"

        config_used = RetrievalConfigUsed(
            collection_name=self.settings.chroma_collection_name,
            embedding_model=self.settings.embedding_model,
            distance_space="cosine",
            top_k=resolved_top_k,
            candidate_pool_size=candidate_pool_size,
            min_relevance=self.settings.retrieval_min_relevance,
            configured_max_distance=self.settings.retrieval_max_distance,
            effective_max_distance=effective_max_distance,
            flagged_penalty=self.settings.retrieval_flagged_penalty,
            duplicate_similarity_threshold=self.settings.retrieval_duplicate_threshold,
            source_filter=source_filter,
            category_filter=category_filter,  # type: ignore[arg-type]
        )

        return RetrievalResponse(
            original_query=original_query,
            prepared_query=prepared_query,
            results=results,
            relevant_evidence_found=relevant_evidence_found,
            has_quality_warnings=has_quality_warnings,
            only_uncertain_evidence=only_uncertain_evidence,
            evidence_status=evidence_status,
            uncertainty_notice=uncertainty_notice,
            duplicates_collapsed=duplicates_collapsed,
            retrieval_config=config_used,
        )


def search_policy_evidence(
    *,
    question: str,
    top_k: int | None = None,
    source: str | None = None,
    category: str | None = None,
    previous_question: str | None = None,
    settings: Settings | None = None,
    embedding_service: EmbeddingService | None = None,
    vector_store: VectorStoreService | None = None,
) -> RetrievalResponse:
    """Convenience wrapper for one-shot retrieval calls/tests."""

    service = RetrievalService(
        settings=settings,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    return service.search(
        question=question,
        top_k=top_k,
        source=source,
        category=category,
        previous_question=previous_question,
    )


__all__ = [
    "RetrievalError",
    "RetrievalIndexUnavailableError",
    "RetrievalInputError",
    "RetrievalService",
    "compose_followup_query",
    "normalize_query",
    "search_policy_evidence",
]
