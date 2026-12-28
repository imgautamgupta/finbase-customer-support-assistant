"""Pydantic contracts for Phase 3 chunking and local embeddings.

``ChunkRecord`` is the persisted unit of retrieval context. It keeps the source
PDF filename, original one-based page number, category, section, subsection,
policy reference and deterministic identifier so reprocessing the same PDFs
replaces records instead of creating duplicates. Financial values are carried
verbatim in ``text`` and are never rewritten by these models.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.document_schema import DocumentCategory


class ChunkConfig(BaseModel):
    """Section-aware chunk size settings (characters)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_size: int = Field(default=700, ge=100, le=8000)
    chunk_overlap: int = Field(default=100, ge=0)

    @model_validator(mode="after")
    def _validate_overlap(self) -> "ChunkConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class ChunkRecord(BaseModel):
    """One persisted chunk with provenance metadata.

    ``section`` is the active top-level ``Section ...`` heading (or the
    document's own explicit section label) and ``subsection`` is an active
    numbered heading such as ``2.2 ...`` when present. Both stay ``None`` when
    not confidently identified rather than being guessed.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1, description="Deterministic content/location hash.")
    text: str = Field(min_length=1, description="Extracted chunk text; values preserved verbatim.")
    source: str = Field(min_length=1, description="Source PDF filename.")
    category: DocumentCategory | None = None
    page_number: int = Field(ge=1, description="One-based original PDF page number.")
    section: str | None = None
    subsection: str | None = None
    policy_reference: str | None = None
    clause_references: list[str] = Field(default_factory=list)
    chunk_index: int = Field(ge=0, description="Zero-based chunk order within the document.")
    char_count: int = Field(ge=1)


class ChunkCorpusStats(BaseModel):
    """Counts written to the chunk manifest."""

    model_config = ConfigDict(extra="forbid")

    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    total_chars: int = Field(ge=0)
    max_chunk_chars: int = Field(ge=0)
    min_chunk_chars: int = Field(ge=0)
    chunks_truncated: int = Field(
        default=0,
        ge=0,
        description="Chunks longer than configured chunk_size (must remain zero).",
    )


class EmbeddingManifest(BaseModel):
    """Manifest tying persisted vectors to their chunks and local model."""

    model_config = ConfigDict(extra="forbid")

    embedding_model: str
    dimension: int = Field(gt=0)
    chunk_count: int = Field(ge=0)
    normalized: bool = True
    dtype: Literal["float32"] = "float32"
    chunks_file: str = "chunks.jsonl"
    embeddings_file: str = "embeddings.npz"
    chunk_ids: list[str] = Field(default_factory=list)


__all__ = [
    "ChunkConfig",
    "ChunkCorpusStats",
    "ChunkRecord",
    "EmbeddingManifest",
]
