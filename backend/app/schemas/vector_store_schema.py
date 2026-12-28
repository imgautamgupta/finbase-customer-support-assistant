"""Pydantic contracts for Phase 4 persistent ChromaDB indexing.

Indexing is the only responsibility of Phase 4: persisted Phase 3 chunks and
their existing local embeddings are stored in a persistent ChromaDB collection.
No retrieval, LLM or chat payloads exist yet.

The stored metadata schema is flat (ChromaDB metadata values must be ``str``,
``int``, ``float`` or ``bool``). Nullable chunk fields are omitted instead of
being filled with invented placeholders; presence is recorded through
``has_<field>`` booleans and ``null_metadata_fields`` (JSON array string).
List-valued fields (``clause_references``, ``data_quality_flags``) are stored
as canonical JSON array strings.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IndexResult(BaseModel):
    """Outcome of one idempotent indexing/synchronisation run."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["created", "updated", "unchanged", "rebuilt"]
    collection_name: str
    db_dir: str
    source_chunk_count: int = Field(ge=0)
    total_collection_count: int = Field(ge=0)
    upserted_count: int = Field(ge=0)
    deleted_stale_count: int = Field(ge=0)
    batch_count: int = Field(ge=0)
    embedding_model: str
    embedding_dimension: int = Field(gt=0)
    source_fingerprint: str
    validation_status: str
    needs_manual_review_count: int = Field(ge=0)
    rebuilt: bool = False


class IndexConsistency(BaseModel):
    """Read-only comparison of the existing collection with the source chunk set."""

    model_config = ConfigDict(extra="forbid")

    consistent: bool
    collection_name: str
    db_dir: str
    exists: bool
    source_chunk_count: int = Field(ge=0)
    indexed_count: int = Field(ge=0)
    source_fingerprint: str
    indexed_fingerprint: str | None = None
    stored_embedding_model: str | None = None
    stored_embedding_dimension: int | None = None
    reasons: list[str] = Field(default_factory=list)


class CollectionStats(BaseModel):
    """Collection statistics derived from persisted ChromaDB records."""

    model_config = ConfigDict(extra="forbid")

    exists: bool
    collection_name: str
    db_dir: str
    count: int = Field(default=0, ge=0)
    unique_chunk_ids: int = Field(default=0, ge=0)
    embedding_dimension: int | None = None
    embedding_model: str | None = None
    source_fingerprint: str | None = None
    validation_status: str | None = None
    source_distribution: dict[str, int] = Field(default_factory=dict)
    content_type_distribution: dict[str, int] = Field(default_factory=dict)
    needs_manual_review_count: int = Field(default=0, ge=0)
    data_quality_flag_counts: dict[str, int] = Field(default_factory=dict)
    nullable_metadata_counts: dict[str, int] = Field(default_factory=dict)
    source_validation_status_distribution: dict[str, int] = Field(default_factory=dict)
    total_document_chars: int = Field(default=0, ge=0)


class VerificationCheck(BaseModel):
    """One named pass/fail check from vector database verification."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    detail: str


class VerificationReport(BaseModel):
    """Full verification result for the persistent Phase 4 index."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    collection_name: str
    db_dir: str
    indexed_records: int = Field(ge=0)
    embedding_dimension: int | None = None
    source_distribution: dict[str, int] = Field(default_factory=dict)
    checks: list[VerificationCheck] = Field(default_factory=list)


__all__ = [
    "CollectionStats",
    "IndexConsistency",
    "IndexResult",
    "VerificationCheck",
    "VerificationReport",
]
