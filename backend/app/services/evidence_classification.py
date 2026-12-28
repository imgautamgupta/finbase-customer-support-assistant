"""Read-only classification of non-supporting evidence fragments.

The persisted ChromaDB index contains a few chunk shapes that are useful for
retrieval context but cannot, by themselves, support a grounded answer:

* headings and front matter (table of contents / document metadata),
* FAQ entries whose answer was split onto the next PDF page, leaving only the
  question in this chunk,
* orphan lead-in sentences that end with a colon and were separated from the
  list/table they introduce because of chunk packing boundaries.

These helpers never modify chunks or the index. Retrieval may still return such
chunks, but answer generation and citation validation must not treat them as
sufficient answer evidence.
"""

from __future__ import annotations

import re

_HEADING_LINE_RE = re.compile(
    r"^(?:Section\s+[A-Za-z0-9][A-Za-z0-9.\-]*(?::|\s+[-\u2013\u2014])|\d+\.\d+\s+\S)"
)
_FAQ_QUESTION_ONLY_RE = re.compile(
    r"^\s*Q\d+\s*:.*?\?(?:\s*\([^()]*\))?\s*$",
    re.DOTALL,
)
# Sentence-ending punctuation followed by whitespace/end. A decimal point or a
# dot inside an email/domain is followed by a non-space character and does not
# count as a completed sentence.
_SENTENCE_END_RE = re.compile(r"[.!?](?:\s|$)")

NON_SUPPORTING_REASONS = (
    "front_matter",
    "heading_only",
    "question_only_faq",
    "orphan_lead_in",
)


def _nonempty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def is_heading_only_text(text: str) -> bool:
    """True for a single standalone section/numbered heading with no body."""

    lines = _nonempty_lines(text)
    if not lines:
        return False
    if not _HEADING_LINE_RE.match(lines[0]):
        return False
    return len(lines) == 1


def is_question_only_faq_text(text: str) -> bool:
    """True for an FAQ chunk that contains only the question (plus case marker)."""

    stripped = text.strip()
    if not stripped.startswith("Q"):
        return False
    return bool(_FAQ_QUESTION_ONLY_RE.match(stripped))


_NONTRIVIAL_FACT_RE = re.compile(r"\d")


def is_orphan_lead_in_text(text: str) -> bool:
    """True for an incomplete lead-in ending in ':' with no complete policy fact.

    Such chunks introduce a list or table that was emitted as a separate chunk;
    on their own they state no complete policy answer. A lead-in that contains
    concrete numeric/date facts (for example a deposit range or effective dates)
    is treated as substantive supporting evidence rather than an orphan.
    """

    stripped = text.strip()
    if not stripped.endswith(":"):
        return False
    lines = _nonempty_lines(stripped[:-1])
    if not lines:
        return False
    if _HEADING_LINE_RE.match(lines[0]):
        # A section heading plus an introductory sentence is retained as
        # context/supporting text; only heading-less orphan lead-ins count.
        return False
    body = "\n".join(lines)
    if _SENTENCE_END_RE.search(body):
        return False
    if _NONTRIVIAL_FACT_RE.search(body):
        return False
    return True


def classify_non_supporting(
    text: str,
    content_type: str | None = None,
) -> str | None:
    """Return a reason code when a chunk cannot serve as answer evidence."""

    if content_type == "front_matter":
        return "front_matter"
    if is_heading_only_text(text):
        return "heading_only"
    if is_question_only_faq_text(text):
        return "question_only_faq"
    if is_orphan_lead_in_text(text):
        return "orphan_lead_in"
    return None


def is_supporting_evidence_text(
    text: str,
    content_type: str | None = None,
) -> bool:
    """Inverse of :func:`classify_non_supporting` for convenient filtering."""

    return classify_non_supporting(text, content_type) is None


__all__ = [
    "NON_SUPPORTING_REASONS",
    "classify_non_supporting",
    "is_heading_only_text",
    "is_orphan_lead_in_text",
    "is_question_only_faq_text",
    "is_supporting_evidence_text",
]
