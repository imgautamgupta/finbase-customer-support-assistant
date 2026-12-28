"""Schemas for Phase 6 grounded answer generation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.retrieval_schema import EvidenceStatus, RetrievalResponse, RetrievalResult

AnswerStatus = Literal[
    "answered",
    "partially_answered",
    "conflicting_evidence",
    "insufficient_evidence",
    "unsupported_question",
    "provider_unavailable",
]


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source: str
    page_number: int = Field(ge=1)
    section: str | None = None
    policy_reference: str | None = None
    citation: str
    quote: str | None = None


class AnswerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    answer_status: AnswerStatus
    evidence_status: EvidenceStatus | Literal["unknown"] = "unknown"
    citations: list[Citation] = Field(default_factory=list)
    has_conflicting_evidence: bool = False
    has_quality_warnings: bool = False
    abstained: bool = False
    disclaimer: str | None = None
    provider: str | None = None
    model: str | None = None
    retrieval: RetrievalResponse | None = None


class ChatAskResponse(AnswerResponse):
    """Alias-style response for /api/chat/ask."""
    pass
