"""Deterministic preprocessing for extracted FinBase PDF page records.

Design rules (Phase 2 data-integrity requirements):

* Never invent, "correct", round or drop financial values, symbols or codes.
* Only whitespace is normalised. Currency symbols, percentages, dates, amounts,
  durations, identifiers and policy codes are preserved exactly as extracted.
* Line breaks are removed only for clear mid-sentence wraps. Paragraphs, list
  items, numbered clauses and headings stay separated.
* Possible broken words are flagged, never automatically joined.
* Tables are rendered as readable ``Heading: value`` blocks; ambiguous tables
  are flagged for manual review instead of being guessed at or discarded.
* Possible duplicate content is reported, never deleted.
"""

from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
from typing import Any, Iterable, Sequence

from app.schemas.document_schema import (
    BrokenWordCandidate,
    DetectedHeading,
    DocumentRecord,
    DuplicateFinding,
    ExtractedTable,
)
from app.services.metadata import extract_policy_reference

try:  # Fast C++ normalised LCS similarity for duplicate detection.
    from rapidfuzz import fuzz as _rapidfuzz_fuzz
except ImportError:  # pragma: no cover - exercised only without RapidFuzz
    _rapidfuzz_fuzz = None

# ---------------------------------------------------------------------------
# Character / whitespace normalisation
# ---------------------------------------------------------------------------

_SPECIAL_SPACES = "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
_TRANSLATION = {
    **{ord(char): " " for char in _SPECIAL_SPACES},
    ord("\u2028"): "\n",
    ord("\u2029"): "\n",
    ord("\u200b"): None,
    ord("\u2060"): None,
    ord("\ufeff"): None,
}
_INLINE_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")

# ---------------------------------------------------------------------------
# Line classification and heading detection
# ---------------------------------------------------------------------------

_BULLET_CHARS = "•●○◦▪▫■□‣⁃∙·➢➤➔→✓✔❖♦◆◇\uf0b7\uf0a7\uf0d8"
_BULLET_RE = re.compile(rf"^(?:[{re.escape(_BULLET_CHARS)}]|[-–—*])\s+\S")
_NUMBERED_CLAUSE_RE = re.compile(
    r"^(?:\(?\d{1,3}\)|\d{1,3}[.)]|\(?[A-Za-z]\)|[ivxlcdmIVXLCDM]{1,5}[.)])\s+\S"
)
_SECTION_HEADING_RE = re.compile(
    r"^Section\s+\d+(?:\.\d+)*\s*[:\-–—]\s+(?P<title>\S.*)$", re.IGNORECASE
)
_NUMBERED_SUBHEADING_RE = re.compile(r"^\d+(?:\.\d+){1,3}\.?\s+(?P<title>\S.*)$")
_NUMBERED_TOP_HEADING_RE = re.compile(r"^\d{1,2}\.\s+(?P<title>\S.*)$")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-&]*")
_FINANCIAL_VALUE_RE = re.compile(
    r"[₹$€£¥]|\b(?:Rs\.?|INR|USD|EUR|GBP)\b|\d+(?:,\d+)*(?:\.\d+)?\s*%"
)
_SMALL_TITLE_WORDS = frozenset(
    {
        "a", "an", "and", "as", "at", "but", "by", "for", "from", "in",
        "into", "of", "on", "or", "over", "per", "the", "to", "up", "via",
        "vs", "with", "within", "without",
    }
)
_NON_SECTION_LABELS = frozenset(
    {"note", "notes", "important", "warning", "disclaimer", "example", "tip", "remember"}
)


def _normalize_source_text(text: str) -> str:
    """Normalise newlines/special spaces without touching visible characters."""

    if not text:
        return ""
    return (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .translate(_TRANSLATION)
    )


def normalize_inline_whitespace(text: str) -> str:
    """Collapse horizontal whitespace to single spaces and strip the ends."""

    normalized = _normalize_source_text(text).replace("\n", " ")
    return _INLINE_WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_cell(value: str | None) -> str:
    """Normalise a single table cell to one line without altering characters."""

    if value is None:
        return ""
    return normalize_inline_whitespace(str(value))


def _word_count(text: str) -> int:
    return len(text.split())


def _ends_with_non_heading_punctuation(line: str) -> bool:
    return line.rstrip().endswith((".", "?", "!", ";", ":", ","))


def _contains_financial_value(line: str) -> bool:
    return bool(_FINANCIAL_VALUE_RE.search(line))


def is_title_like(text: str) -> bool:
    """Heuristic Title Case check used to confirm unformatted headings."""

    tokens = _WORD_RE.findall(text.strip().strip(":-\u2013\u2014 "))
    if not tokens:
        return False
    significant = [token for token in tokens if token.lower() not in _SMALL_TITLE_WORDS]
    if not significant:
        return False
    capitalised = sum(
        1 for token in significant if token[0].isupper() or token.isupper()
    )
    return capitalised / len(significant) >= 0.6


def _section_heading_matches(line: str, *, formatted: bool) -> bool:
    match = _SECTION_HEADING_RE.match(line)
    if not match:
        return False
    if len(line) > 120 or _word_count(line) > 14:
        return False
    if _ends_with_non_heading_punctuation(line) or _contains_financial_value(line):
        return False
    title = match.group("title")
    return formatted or is_title_like(title)


def _numbered_subheading_matches(line: str, *, formatted: bool) -> bool:
    match = _NUMBERED_SUBHEADING_RE.match(line)
    if not match:
        return False
    if len(line) > 100 or _word_count(line) > 12:
        return False
    if _ends_with_non_heading_punctuation(line) or _contains_financial_value(line):
        return False
    title = match.group("title")
    return formatted or is_title_like(title)


def _numbered_top_heading_matches(line: str, *, formatted: bool) -> bool:
    if not formatted:
        return False
    match = _NUMBERED_TOP_HEADING_RE.match(line)
    if not match:
        return False
    if len(line) > 90 or _word_count(line) > 10:
        return False
    if _ends_with_non_heading_punctuation(line) or _contains_financial_value(line):
        return False
    return is_title_like(match.group("title"))


def _formatting_heading_matches(line: str, *, formatted: bool) -> bool:
    if not formatted:
        return False
    if len(line) < 3 or len(line) > 80 or _word_count(line) > 10:
        return False
    if line[-1] in ".?!;:," or _contains_financial_value(line):
        return False
    if _BULLET_RE.match(line) or _NUMBERED_CLAUSE_RE.match(line):
        return False
    if line.rstrip(":").strip().lower() in _NON_SECTION_LABELS:
        return False
    return is_title_like(line)


def looks_like_heading_line(line: str) -> bool:
    """Text-pattern-only heading check (used when no font data is supplied)."""

    line = normalize_inline_whitespace(line)
    if len(line) < 3 or len(line) > 120:
        return False
    if _NUMBERED_SUBHEADING_RE.match(line) and _numbered_subheading_matches(line, formatted=False):
        return True
    return _section_heading_matches(line, formatted=False)


def _formatted_lookup(formatted_lines: Sequence[dict[str, Any]] | None) -> dict[str, dict[str, bool]]:
    lookup: dict[str, dict[str, bool]] = {}
    for item in formatted_lines or ():
        if not isinstance(item, dict):
            continue
        text = normalize_inline_whitespace(str(item.get("text", "")))
        if not text:
            continue
        entry = lookup.setdefault(text, {"is_bold": False, "is_large": False})
        entry["is_bold"] = entry["is_bold"] or bool(item.get("is_bold"))
        entry["is_large"] = entry["is_large"] or bool(item.get("is_large"))
    return lookup


def detect_headings(
    text: str,
    formatted_lines: Sequence[dict[str, Any]] | None = None,
) -> list[DetectedHeading]:
    """Conservatively detect headings from numbering patterns and formatting.

    Formatting metadata comes from the PDF loader (bold / larger-than-body
    font sizes outside tables). Unnumbered headings are accepted only when the
    line is formatted *and* title-like, so ordinary bold sentences do not turn
    into sections. Line numbers are one-based within ``text``.
    """

    if not text:
        return []

    formatted = _formatted_lookup(formatted_lines)
    headings: list[DetectedHeading] = []

    for line_number, raw_line in enumerate(_normalize_source_text(text).split("\n"), start=1):
        line = normalize_inline_whitespace(raw_line)
        if not line or len(line) < 3 or len(line) > 120:
            continue
        fmt = formatted.get(line, {"is_bold": False, "is_large": False})
        is_formatted = fmt["is_bold"] or fmt["is_large"]

        if _section_heading_matches(line, formatted=is_formatted):
            headings.append(
                DetectedHeading(text=line, line_number=line_number, level=1, method="section_pattern")
            )
            continue
        if _numbered_subheading_matches(line, formatted=is_formatted):
            headings.append(
                DetectedHeading(text=line, line_number=line_number, level=2, method="numbered_pattern")
            )
            continue
        if _numbered_top_heading_matches(line, formatted=is_formatted):
            headings.append(
                DetectedHeading(text=line, line_number=line_number, level=1, method="numbered_pattern")
            )
            continue
        if _formatting_heading_matches(line, formatted=is_formatted):
            headings.append(
                DetectedHeading(text=line, line_number=line_number, level=1, method="formatting")
            )

    return headings


# ---------------------------------------------------------------------------
# Conservative text cleaning
# ---------------------------------------------------------------------------

def _classify_line(line: str, line_number: int, heading_lines: set[int]) -> str:
    if line_number in heading_lines or looks_like_heading_line(line):
        return "heading"
    if _BULLET_RE.match(line):
        return "bullet_item"
    if _NUMBERED_CLAUSE_RE.match(line):
        return "numbered_item"
    return "flow"


def _is_hyphen_wrap(previous: str, current: str) -> bool:
    return bool(re.search(r"[A-Za-z][-\u00ad]$", previous)) and bool(
        re.match(r"^[a-z]", current)
    )


def _ends_paragraph(previous: str) -> bool:
    return bool(re.search(r"[.?!:;][\"'”’)\]]?$", previous))


def clean_page_text(text: str, heading_line_numbers: Iterable[int] = ()) -> str:
    """Clean page text while preserving structure and every non-space character.

    * Wrapped lines are joined with a single space only when the previous line
      clearly continues (no terminal punctuation, no pending blank line, not a
      heading/list item boundary, and not a hyphenated possible broken word).
    * Explicit blank lines, sentence endings, headings, bullets and numbered
      clauses start new blocks. Consecutive bullets / numbered clauses stay in
      one list block separated by single newlines.
    * Possible broken words after a hyphen keep their original line break and
      are never joined automatically.
    """

    if not text:
        return ""

    heading_lines = set(heading_line_numbers or ())
    blocks: list[dict[str, str]] = []
    previous_line: str | None = None
    pending_blank = False

    for line_number, raw_line in enumerate(_normalize_source_text(text).split("\n"), start=1):
        line = normalize_inline_whitespace(raw_line)
        if not line:
            pending_blank = True
            continue

        kind = _classify_line(line, line_number, heading_lines)

        if blocks and not pending_blank and previous_line is not None:
            last_block = blocks[-1]
            last_kind = last_block["kind"]

            if (
                kind == "flow"
                and last_kind in {"flow", "bullet_item", "numbered_item"}
                and _is_hyphen_wrap(previous_line, line)
            ):
                # Ambiguous possible broken word: keep the original line break.
                last_block["text"] += "\n" + line
                previous_line = line
                continue

            if (
                kind == "flow"
                and last_kind in {"flow", "bullet_item", "numbered_item"}
                and not _ends_paragraph(previous_line)
            ):
                last_block["text"] += " " + line
                previous_line = line
                continue

        blocks.append({"kind": kind, "text": line})
        previous_line = line
        pending_blank = False

    if not blocks:
        return ""

    parts: list[str] = []
    previous_kind: str | None = None
    for block in blocks:
        kind, block_text = block["kind"], block["text"]
        if not parts:
            parts.append(block_text)
        elif kind == previous_kind and kind in {"bullet_item", "numbered_item"}:
            parts.append("\n")
            parts.append(block_text)
        else:
            parts.append("\n\n")
            parts.append(block_text)
        previous_kind = kind
    return "".join(parts).strip()


def detect_broken_words(text: str) -> list[BrokenWordCandidate]:
    """Flag line-end hyphens followed by a lowercase continuation.

    The text is not modified. Each candidate records the original line ending
    and the start of the following line for manual verification.
    """

    if not text:
        return []

    raw_lines = _normalize_source_text(text).split("\n")
    candidates: list[BrokenWordCandidate] = []
    for index in range(len(raw_lines) - 1):
        current = normalize_inline_whitespace(raw_lines[index])
        if not current or not re.search(r"[A-Za-z][-\u00ad]$", current):
            continue
        next_line = normalize_inline_whitespace(raw_lines[index + 1])
        if not next_line or not re.match(r"^[a-z]", next_line):
            continue
        candidates.append(
            BrokenWordCandidate(
                line_number=index + 1,
                line_ending=current[-60:],
                next_line_start=next_line[:60],
            )
        )
    return candidates


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------

def _render_cell(cell: str) -> str:
    cell = normalize_cell(cell)
    return cell if cell else "[blank cell]"


def render_table_text(table: ExtractedTable, table_number: int = 1) -> str:
    """Convert an extracted table to structured ``Heading: value`` text.

    Values come exclusively from the table cells. Empty cells are shown as
    ``[blank cell]`` rather than guessed. Failed or empty tables produce an
    explicit manual-review marker so they are never silently discarded.
    """

    label = f"[Table {table_number}]"
    if table.extraction_failed:
        detail = f" {'; '.join(table.warnings)}" if table.warnings else ""
        return f"{label} Extraction failed - flagged for manual review.{detail}"

    rows = [[normalize_cell(cell) for cell in row] for row in table.rows]
    headers = [normalize_cell(header) for header in table.headers]

    if not rows and not headers:
        return f"{label} No extractable cells - flagged for manual review."

    if table.header_mode == "detected" and any(headers):
        if not rows:
            return f"{label} Header row only, no data rows extracted - flagged for manual review."
        column_count = max(len(headers), max((len(row) for row in rows), default=0))
        headers = headers + [""] * (column_count - len(headers))
        row_blocks: list[str] = []
        for row_index, row in enumerate(rows, start=1):
            padded = row + [""] * (column_count - len(row))
            lines: list[str] = []
            if len(rows) > 1:
                lines.append(f"Row {row_index}:")
            for column_index in range(column_count):
                heading = headers[column_index] or f"Column {column_index + 1}"
                lines.append(f"{heading}: {_render_cell(padded[column_index])}")
            row_blocks.append("\n".join(lines))
        return label + "\n" + "\n\n".join(row_blocks)

    if table.header_mode == "key_value" and rows and all(len(row) == 2 for row in rows):
        pairs = [f"{_render_cell(row[0])}: {_render_cell(row[1])}" for row in rows]
        return label + "\n" + "\n".join(pairs)

    column_count = table.column_count or max((len(row) for row in rows), default=0)
    if column_count <= 0:
        return f"{label} No extractable cells - flagged for manual review."
    fallback_rows: list[str] = []
    for row_index, row in enumerate(rows, start=1):
        padded = row + [""] * (column_count - len(row))
        cells = " | ".join(
            f"Column {column_index + 1}: {_render_cell(padded[column_index])}"
            for column_index in range(column_count)
        )
        fallback_rows.append(f"Row {row_index}: {cells}")
    if not fallback_rows:
        return f"{label} Header row only, no data rows extracted - flagged for manual review."
    return label + "\n" + "\n".join(fallback_rows)


# ---------------------------------------------------------------------------
# Duplicate detection (report only - never deletes or edits text)
# ---------------------------------------------------------------------------

def _normalized_duplicate_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _near_duplicate_ratio(text_a: str, text_b: str) -> float:
    """Return a normalised similarity score in ``[0, 1]`` for two texts.

    RapidFuzz's ``fuzz.ratio`` computes ``2 * LCS / (len(a) + len(b))`` in C++,
    which is the same quantity as ``difflib.SequenceMatcher`` without junk
    heuristics, but fast enough for the boilerplate-heavy FAQ pages in the real
    FinBase PDFs (plain difflib took minutes over the full corpus). A difflib
    fallback keeps the module working if RapidFuzz is unavailable.
    """

    if _rapidfuzz_fuzz is not None:
        return float(_rapidfuzz_fuzz.ratio(text_a, text_b)) / 100.0
    return SequenceMatcher(None, text_a, text_b, autojunk=False).ratio()


def detect_duplicate_content(
    records: Sequence[DocumentRecord],
    *,
    similarity_threshold: float = 0.9,
    min_chars: int = 80,
    min_repeated_line_chars: int = 80,
) -> list[DuplicateFinding]:
    """Return possible duplicates across ``records`` without changing them.

    Three checks are performed:

    1. Exact page duplicates (same SHA-256 of whitespace-normalised text).
    2. Near-duplicate pages (SequenceMatcher ratio >= ``similarity_threshold``).
    3. Long lines repeated on more than one page/record.

    Policy references are carried on findings so a human can verify whether
    similar-looking sections actually apply to different policies.
    """

    findings: list[DuplicateFinding] = []
    normalized = [_normalized_duplicate_text(record.text) for record in records]

    # 1) Exact page duplicates.
    hashes: dict[str, list[int]] = defaultdict(list)
    for index, text in enumerate(normalized):
        if len(text) >= min_chars:
            hashes[sha256(text.encode("utf-8")).hexdigest()].append(index)

    exact_pairs: set[tuple[int, int]] = set()
    exact_duplicate_indexes: set[int] = set()
    for indexes in hashes.values():
        if len(indexes) < 2:
            continue
        first_index = indexes[0]
        first_record = records[first_index]
        for other_index in indexes[1:]:
            exact_pairs.add((first_index, other_index))
            exact_duplicate_indexes.add(other_index)
            other_record = records[other_index]
            findings.append(
                DuplicateFinding(
                    kind="exact_page_duplicate",
                    source=other_record.source,
                    page=other_record.page,
                    similar_to_source=first_record.source,
                    similar_to_page=first_record.page,
                    similarity=1.0,
                    detail=(
                        f"Identical normalised text to {first_record.source} page "
                        f"{first_record.page} ({len(normalized[other_index])} characters); "
                        "kept unchanged - verify policy code and applicability."
                    ),
                    policy_reference=other_record.policy_reference,
                )
            )

    # 2) Near-duplicate pages (only for records not already flagged as exact duplicates).
    near_pairs: set[tuple[int, int]] = set()
    for later_index in range(1, len(records)):
        if later_index in exact_duplicate_indexes:
            continue
        later_text = normalized[later_index]
        if len(later_text) < min_chars:
            continue
        best: tuple[float, int] | None = None
        for earlier_index in range(later_index):
            earlier_text = normalized[earlier_index]
            if len(earlier_text) < min_chars or earlier_text == later_text:
                continue
            length_ratio = min(len(earlier_text), len(later_text)) / max(
                len(earlier_text), len(later_text)
            )
            if length_ratio < similarity_threshold:
                continue
            ratio = _near_duplicate_ratio(earlier_text, later_text)
            if ratio >= similarity_threshold and (best is None or ratio > best[0]):
                best = (ratio, earlier_index)
        if best is None:
            continue
        ratio, earlier_index = best
        near_pairs.add((earlier_index, later_index))
        later_record, earlier_record = records[later_index], records[earlier_index]
        findings.append(
            DuplicateFinding(
                kind="near_page_duplicate",
                source=later_record.source,
                page=later_record.page,
                similar_to_source=earlier_record.source,
                similar_to_page=earlier_record.page,
                similarity=round(ratio, 3),
                detail=(
                    f"Page text is {ratio:.0%} similar to {earlier_record.source} page "
                    f"{earlier_record.page}; kept unchanged - verify policy code and "
                    "applicability before treating as duplicate."
                ),
                policy_reference=later_record.policy_reference,
            )
        )

    # 3) Long lines repeated across pages/records.
    line_occurrences: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        if record.extraction_type == "error":
            continue
        seen_on_page: set[str] = set()
        for raw_line in (record.text or "").split("\n"):
            line = _normalized_duplicate_text(raw_line)
            if len(line) >= min_repeated_line_chars and line not in seen_on_page:
                seen_on_page.add(line)
                line_occurrences[line].append(index)

    for line, indexes in line_occurrences.items():
        if len(indexes) < 2:
            continue
        first_index = indexes[0]
        first_record = records[first_index]
        for other_index in indexes[1:]:
            pair = (first_index, other_index)
            if pair in exact_pairs or pair in near_pairs:
                continue
            other_record = records[other_index]
            preview = line[:140] + ("..." if len(line) > 140 else "")
            findings.append(
                DuplicateFinding(
                    kind="repeated_long_line",
                    source=other_record.source,
                    page=other_record.page,
                    similar_to_source=first_record.source,
                    similar_to_page=first_record.page,
                    similarity=None,
                    detail=(
                        f"Line of {len(line)} characters repeated from "
                        f"{first_record.source} page {first_record.page}: \"{preview}\". "
                        "Kept unchanged - verify policy code and applicability."
                    ),
                    policy_reference=other_record.policy_reference,
                )
            )

    return findings


# ---------------------------------------------------------------------------
# Record preprocessing pipeline
# ---------------------------------------------------------------------------

def _as_flag_list(metadata: dict[str, Any]) -> list[str]:
    flags = metadata.get("flags")
    if isinstance(flags, list):
        return flags
    metadata["flags"] = []
    return metadata["flags"]


def _add_flag(metadata: dict[str, Any], flag: str) -> None:
    flags = _as_flag_list(metadata)
    if flag not in flags:
        flags.append(flag)


def _preprocess_single(record: DocumentRecord) -> DocumentRecord:
    processed = record.model_copy(deep=True)
    metadata = processed.metadata
    _as_flag_list(metadata)

    if processed.extraction_type == "error" or "extraction_error" in metadata["flags"]:
        processed.extraction_type = "error"
        _add_flag(metadata, "extraction_error")
        metadata.setdefault("char_count", len(processed.text or ""))
        return processed

    raw_text = processed.text or ""
    formatted_lines = metadata.get("formatted_lines") or []
    headings = detect_headings(raw_text, formatted_lines)
    broken_words = detect_broken_words(raw_text)
    cleaned_body = clean_page_text(
        raw_text, heading_line_numbers={heading.line_number for heading in headings}
    )

    tables: list[ExtractedTable] = []
    for item in metadata.get("tables") or []:
        try:
            tables.append(item if isinstance(item, ExtractedTable) else ExtractedTable.model_validate(item))
        except Exception:
            tables.append(
                ExtractedTable(
                    index=len(tables),
                    extraction_failed=True,
                    needs_manual_review=True,
                    warnings=["Stored table metadata could not be parsed for rendering."],
                )
            )
    metadata["tables"] = [table.model_dump(mode="json") for table in tables]

    table_texts = [
        render_table_text(table, table_number)
        for table_number, table in enumerate(tables, start=1)
    ]
    joined_tables = "\n\n".join(table_texts)
    final_parts = [part for part in (cleaned_body, joined_tables) if part]
    final_text = "\n\n".join(final_parts).strip()
    processed.text = final_text

    if processed.policy_reference is None:
        processed.policy_reference = extract_policy_reference(final_text)

    if not final_text:
        if metadata.get("is_scanned_candidate") or "scanned_page_candidate" in metadata["flags"]:
            processed.extraction_type = "scanned"
        else:
            processed.extraction_type = "empty"
    elif table_texts and cleaned_body:
        processed.extraction_type = "text_and_tables"
    elif table_texts and not cleaned_body:
        processed.extraction_type = "tables_only"
    else:
        processed.extraction_type = "text"

    tables_needing_review = sum(
        1 for table in tables if table.needs_manual_review or table.extraction_failed
    )
    metadata["headings"] = [heading.model_dump(mode="json") for heading in headings]
    metadata["headings_detected"] = len(headings)
    metadata["broken_word_candidates"] = [
        candidate.model_dump(mode="json") for candidate in broken_words
    ]
    metadata["table_count"] = len(tables)
    metadata["tables_needing_manual_review"] = tables_needing_review
    metadata["raw_char_count"] = len("".join(raw_text.split()))
    metadata["char_count"] = len(final_text)
    metadata["word_count"] = len(re.findall(r"\S+", final_text))

    if headings:
        _add_flag(metadata, "headings_detected")
    if broken_words:
        _add_flag(metadata, "broken_word_candidates")
    if tables_needing_review:
        _add_flag(metadata, "table_needs_manual_review")
    if any(table.extraction_failed for table in tables):
        _add_flag(metadata, "table_extraction_failed")
    if processed.extraction_type == "empty":
        _add_flag(metadata, "empty_page")
    if metadata.get("table_detection_error"):
        _add_flag(metadata, "table_detection_failed")
    return processed


def assign_sections(records: Sequence[DocumentRecord]) -> None:
    """Carry the most recent confidently identified heading into later pages.

    ``section`` is the most recent heading (section or subsection) up to and
    including the page. For subsection headings, ``metadata["parent_section"]``
    records the enclosing top-level section. Before any heading is found the
    section stays ``None`` - nothing is fabricated.
    """

    current_section: str | None = None
    current_level: int | None = None
    top_level_section: str | None = None

    for record in records:
        for item in record.metadata.get("headings") or []:
            try:
                heading = item if isinstance(item, DetectedHeading) else DetectedHeading.model_validate(item)
            except Exception:
                continue
            current_section = heading.text
            current_level = int(heading.level)
            if heading.level == 1:
                top_level_section = heading.text
        record.section = current_section
        record.metadata["section_level"] = current_level
        record.metadata["parent_section"] = (
            top_level_section if current_level == 2 else None
        )


def preprocess_records(
    records: Sequence[DocumentRecord],
    *,
    similarity_threshold: float = 0.9,
) -> list[DocumentRecord]:
    """Run the full preprocessing pipeline on page records.

    Input records are not mutated. Returns new records with cleaned text,
    rendered tables, detected sections, policy references (when explicit) and
    duplicate findings recorded in metadata.
    """

    processed = [_preprocess_single(record) for record in records]
    assign_sections(processed)

    findings = detect_duplicate_content(processed, similarity_threshold=similarity_threshold)
    findings_by_location: dict[tuple[str, int], list[DuplicateFinding]] = defaultdict(list)
    for finding in findings:
        findings_by_location[(finding.source, finding.page)].append(finding)

    for record in processed:
        record_findings = findings_by_location.get((record.source, record.page), [])
        record.metadata["duplicate_findings"] = [
            finding.model_dump(mode="json") for finding in record_findings
        ]
        if record_findings:
            _add_flag(record.metadata, "possible_duplicate_content")

    return processed
