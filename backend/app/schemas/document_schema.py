"""Pydantic models for Phase 2 PDF ingestion and preprocessing.

These models are the contract between the PDF loader, the preprocessing
pipeline and the inspection report. Financial values are always stored as
extracted text - nothing in this module (or its consumers) invents, rounds or
"corrects" an amount, rate or policy code.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentCategory = Literal[
    "fixed_deposits_wealth",
    "payments_upi",
    "credit_cards",
    "savings_banking",
    "personal_loans",
    "kyc_security",
]

ExtractionType = Literal[
    "text",
    "text_and_tables",
    "tables_only",
    "scanned",
    "empty",
    "error",
]

TableHeaderMode = Literal["detected", "key_value", "none"]

LoadStatus = Literal[
    "processed",
    "not_found",
    "invalid_pdf",
    "encrypted",
    "unreadable",
    "error",
]

HeadingMethod = Literal["section_pattern", "numbered_pattern", "formatting"]
HeadingLevel = Literal[1, 2]

DuplicateKind = Literal[
    "exact_page_duplicate",
    "near_page_duplicate",
    "repeated_long_line",
]


class ExtractedTable(BaseModel):
    """A table detected on a single PDF page.

    ``headers`` is populated only when column headings could be identified
    confidently (``header_mode == "detected"``). For two-column key/value
    layouts (``header_mode == "key_value"``) the rows keep their label/value
    pairs and are rendered as ``Label: Value`` lines. Anything else uses
    positional ``Column N: value`` labels and is marked for manual review.
    """

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0, description="Zero-based table index within the page.")
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(
        default_factory=list,
        description="Data rows (header row excluded when headers were detected).",
    )
    header_mode: TableHeaderMode = "none"
    column_count: int = Field(default=0, ge=0)
    bbox: tuple[float, float, float, float] | None = None
    extraction_failed: bool = False
    needs_manual_review: bool = False
    warnings: list[str] = Field(default_factory=list)


class DetectedHeading(BaseModel):
    """A heading that was confidently identified from numbering or formatting."""

    model_config = ConfigDict(extra="forbid")

    text: str
    line_number: int = Field(ge=1, description="One-based line number within the page text.")
    level: HeadingLevel
    method: HeadingMethod


class BrokenWordCandidate(BaseModel):
    """A line break that may have split a single word across two lines."""

    model_config = ConfigDict(extra="forbid")

    line_number: int = Field(ge=1)
    line_ending: str
    next_line_start: str
    note: str = (
        "Possible word split across a PDF line wrap; left unchanged and "
        "flagged for manual verification against the source PDF."
    )


class DuplicateFinding(BaseModel):
    """Possible duplicate content. Nothing is ever deleted automatically."""

    model_config = ConfigDict(extra="forbid")

    kind: DuplicateKind
    source: str
    page: int = Field(ge=1)
    similar_to_source: str | None = None
    similar_to_page: int | None = Field(default=None, ge=1)
    similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    detail: str
    policy_reference: str | None = None


class DocumentRecord(BaseModel):
    """One extracted PDF page.

    ``section`` and ``policy_reference`` stay ``None`` when they cannot be
    reliably identified - they are never fabricated. Extra extraction details
    (tables, flags, heading candidates, character counts, duplicate findings,
    ...) live in ``metadata``.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    source: str = Field(description="Source filename exactly as provided.")
    page: int = Field(ge=1, description="Original one-based page number.")
    category: DocumentCategory | None = None
    section: str | None = None
    policy_reference: str | None = None
    extraction_type: ExtractionType = "text"
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentLoadResult(BaseModel):
    """Outcome of loading one PDF file, including failures (never raised)."""

    model_config = ConfigDict(extra="forbid")

    source: str
    status: LoadStatus = "processed"
    category: DocumentCategory | None = None
    page_count: int = Field(default=0, ge=0)
    pages_with_text: int = Field(default=0, ge=0)
    pages_with_tables: int = Field(default=0, ge=0)
    empty_pages: list[int] = Field(default_factory=list)
    near_empty_pages: list[int] = Field(default_factory=list)
    scanned_page_candidates: list[int] = Field(default_factory=list)
    suspicious_pages: list[int] = Field(default_factory=list)
    records: list[DocumentRecord] = Field(default_factory=list)
    tables_found: int = Field(default=0, ge=0)
    tables_extracted: int = Field(default=0, ge=0)
    extraction_errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def processed_ok(self) -> bool:
        """True when the PDF opened and every page extracted without error."""

        return self.status == "processed" and not self.extraction_errors
