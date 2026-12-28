"""FinBase knowledge-base metadata: expected documents, categories, policy codes.

Only metadata explicitly stated in the assignment is recorded here. Section
names and policy references for arbitrary PDFs are never invented: policy
codes are returned only when a document contains an explicit labelled value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.schemas.document_schema import DocumentCategory


@dataclass(frozen=True, slots=True)
class ExpectedDocument:
    """A PDF that must exist in ``backend/data`` for complete ingestion."""

    filename: str
    title: str
    category: DocumentCategory


EXPECTED_DOCUMENTS: tuple[ExpectedDocument, ...] = (
    ExpectedDocument("sample_1.pdf", "Fixed Deposits & Wealth", "fixed_deposits_wealth"),
    ExpectedDocument("sample_2.pdf", "Payments, UPI & Refunds", "payments_upi"),
    ExpectedDocument("sample_3.pdf", "Credit Cards", "credit_cards"),
    ExpectedDocument("sample_4.pdf", "Savings & Banking", "savings_banking"),
    ExpectedDocument("sample_5.pdf", "Personal Loans", "personal_loans"),
    ExpectedDocument("sample_6.pdf", "KYC, Compliance & Security", "kyc_security"),
)

EXPECTED_DOCUMENT_COUNT = len(EXPECTED_DOCUMENTS)

_CATEGORY_BY_LOWER_FILENAME: dict[str, DocumentCategory] = {
    document.filename.lower(): document.category for document in EXPECTED_DOCUMENTS
}
_EXPECTED_BY_LOWER_FILENAME: dict[str, ExpectedDocument] = {
    document.filename.lower(): document for document in EXPECTED_DOCUMENTS
}

# Explicitly labelled policy identifiers only. The captured code must contain
# at least one digit so ordinary prose ("Policy Code: as applicable") is not
# mistaken for an identifier. Nothing is invented or normalised.
_POLICY_REFERENCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bPolicy\s+(?:Reference|Ref\.?|Code|No\.?|Number)\s*[:\-–—]\s*"
        r"([A-Za-z0-9][A-Za-z0-9\-\/]{1,30})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:Document|Doc\.?)\s+(?:Reference|Ref\.?|Code|No\.?|Number)\s*[:\-–—]\s*"
        r"([A-Za-z0-9][A-Za-z0-9\-\/]{1,30})",
        re.IGNORECASE,
    ),
)


def source_filename(path: str | Path) -> str:
    """Return the filename exactly as provided, without any directory part."""

    return Path(path).name


def get_expected_document(source: str | Path) -> ExpectedDocument | None:
    """Look up an expected document by filename (case-insensitive fallback)."""

    name = Path(source).name.lower()
    return _EXPECTED_BY_LOWER_FILENAME.get(name)


def get_category_for_source(source: str | Path) -> DocumentCategory | None:
    """Return the assigned category for a known filename, else ``None``."""

    name = Path(source).name.lower()
    return _CATEGORY_BY_LOWER_FILENAME.get(name)


def expected_filenames() -> tuple[str, ...]:
    return tuple(document.filename for document in EXPECTED_DOCUMENTS)


def extract_policy_reference(text: str) -> str | None:
    """Extract an explicitly labelled policy/document code, or ``None``.

    The code must contain at least one digit. Trailing sentence punctuation is
    stripped; letter case and separators are preserved exactly as extracted.
    """

    if not text:
        return None

    for pattern in _POLICY_REFERENCE_PATTERNS:
        for match in pattern.finditer(text):
            code = match.group(1).rstrip(".,;:")
            if any(character.isdigit() for character in code):
                return code
    return None
