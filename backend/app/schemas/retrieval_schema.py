"""Pydantic contracts for Phase 5 semantic retrieval.

The retrieval endpoint returns policy evidence with citations and quality
metadata only. It never generates a final answer, calls an LLM or stores chat
memory. ``distance`` is ChromaDB cosine distance (0 identical, 2 opposite);
``relevance_score`` is ``1 - distance``. Neither is a confidence score or a
guarantee of factual correctness.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import (
    MAX_RETRIEVAL_QUERY_CHARS,
    MAX_RETRIEVAL_TOP_K,
    MAX_RETRIEVAL_CANDIDATE_POOL_SIZE,
)
from app.schemas.document_schema import DocumentCategory

ContentType = Literal["table", "faq", "front_matter", "narrative"]
EvidenceStatus = Literal[
    "no_relevant_evidence",
    "clean_evidence",
    "mixed_quality_evidence",
    "uncertain_evidence_only",
]


class RetrievalRequest(BaseModel):
    """Request body for ``POST /api/retrieval/search``."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=1,
        max_length=MAX_RETRIEVAL_QUERY_CHARS,
        description="Natural-language question to embed and search with.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=MAX_RETRIEVAL_TOP_K,
        description=(
            "Optional result limit for this request; defaults to the configured "
            "RETRIEVAL_TOP_K."
        ),
    )
    source: str | None = Field(
        default=None,
        max_length=512,
        description="Optional exact source PDF filename filter (for example sample_1.pdf).",
    )
    category: DocumentCategory | None = Field(
        default=None,
        description="Optional exact policy category filter.",
    )

    @field_validator("question")
    @classmethod
    def _question_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be empty or whitespace-only.")
        return value

    @field_validator("source")
    @classmethod
    def _source_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("source must not be blank when provided.")
        return stripped


class RetrievalResult(BaseModel):
    """One retrieved policy chunk with provenance, citation and quality flags."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=1, description="One-based position in the returned ranking.")
    chunk_id: str = Field(min_length=1, description="Deterministic Phase 3 chunk identifier.")
    text: str = Field(min_length=1, description="Original chunk text, preserved verbatim.")
    source: str = Field(min_length=1, description="Source PDF filename.")
    category: DocumentCategory | None = None
    page_number: int = Field(ge=1, description="One-based original PDF page number.")
    section: str | None = None
    subsection: str | None = None
    policy_reference: str | None = None
    clause_references: list[str] = Field(default_factory=list)
    content_type: ContentType
    data_quality_flags: list[str] = Field(
        default_factory=list,
        description="Quality flags stored for this chunk from Phase 4 metadata.",
    )
    needs_manual_review: bool = Field(
        description="True when the chunk carries at least one data-quality flag.",
    )
    distance: float = Field(
        ge=0.0,
        le=2.0,
        description=(
            "ChromaDB cosine distance (0.0 identical direction, 2.0 opposite); "
            "a distance, not a relevance or confidence score."
        ),
    )
    relevance_score: float = Field(
        ge=-1.0,
        le=1.0,
        description=(
            "Cosine similarity defined as 1 - distance. Ranking input only; not "
            "a confidence score or evidence of factual correctness."
        ),
    )
    ranking_score: float = Field(
        description=(
            "Deterministic ordering key: relevance_score minus the configured "
            "flagged penalty when needs_manual_review is true. Not a confidence "
            "score."
        ),
    )
    is_reliable_for_exact_amount: bool = Field(
        description=(
            "Conservative quality-metadata guard: true only when the chunk has "
            "no data-quality flags. False for truncated amounts, ambiguous tables "
            "and any other flagged evidence; not a factual verification guarantee."
        ),
    )
    citation: str = Field(
        min_length=1,
        description=(
            "Compact citation built only from available metadata: source, page, "
            "optional section and policy reference."
        ),
    )


class RetrievalConfigUsed(BaseModel):
    """Resolved configuration and filters used for one retrieval request."""

    model_config = ConfigDict(extra="forbid")

    collection_name: str
    embedding_model: str
    distance_space: Literal["cosine"] = "cosine"
    top_k: int = Field(ge=1)
    candidate_pool_size: int = Field(ge=1)
    min_relevance: float = Field(ge=0.0, le=1.0)
    configured_max_distance: float | None = Field(default=None, ge=0.0, le=2.0)
    effective_max_distance: float = Field(ge=0.0, le=2.0)
    flagged_penalty: float = Field(ge=0.0, le=1.0)
    duplicate_similarity_threshold: float = Field(ge=0.5, le=1.0)
    source_filter: str | None = None
    category_filter: DocumentCategory | None = None


class RetrievalResponse(BaseModel):
    """Structured evidence-only response returned by the retrieval service/API."""

    model_config = ConfigDict(extra="forbid")

    original_query: str = Field(description="Query exactly as supplied by the caller.")
    prepared_query: str = Field(
        description="Normalized query actually embedded for the similarity search."
    )
    expanded_queries: list[str] = Field(
        default_factory=list,
        description=(
            "Additional deterministic query-expansion variants embedded for "
            "multi-query retrieval; the original question remains prepared_query."
        ),
    )
    results: list[RetrievalResult] = Field(default_factory=list)
    relevant_evidence_found: bool
    has_quality_warnings: bool
    only_uncertain_evidence: bool
    evidence_status: EvidenceStatus
    uncertainty_notice: str | None = None
    duplicates_collapsed: int = Field(default=0, ge=0)
    retrieval_config: RetrievalConfigUsed


__all__ = [
    "ContentType",
    "EvidenceStatus",
    "RetrievalConfigUsed",
    "RetrievalRequest",
    "RetrievalResponse",
    "RetrievalResult",
]
