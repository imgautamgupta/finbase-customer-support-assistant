"""Safe PDF extraction with PyMuPDF for the FinBase knowledge base.

The loader is deliberately read-only: PDFs are never modified, and no text is
invented, corrected or dropped silently. Each page becomes one
``DocumentRecord`` whose ``text`` is the raw narrative text extracted from the
page. Detected tables are stored alongside it in ``metadata["tables"]`` and
rendered into readable ``Heading: value`` blocks later by
``app.services.preprocessing``.

Page text that lies inside a detected table is removed from the narrative only
when every alphanumeric token from that region is present in the extracted
table cells (so nothing is lost). Otherwise the raw lines are retained and the
table is flagged for manual review.

Failures never raise from ``load``: missing, corrupt, encrypted or unreadable
files return a ``DocumentLoadResult`` with an explicit status and error, and a
page that fails to extract produces an ``extraction_type == "error"`` record
plus an entry in ``extraction_errors``.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence

import pymupdf

from app.schemas.document_schema import (
    DocumentCategory,
    DocumentLoadResult,
    DocumentRecord,
    ExtractedTable,
    LoadStatus,
    TableHeaderMode,
)
from app.services.metadata import (
    extract_policy_reference,
    get_category_for_source,
    source_filename,
)
from app.services.preprocessing import normalize_cell, normalize_inline_whitespace

# PyMuPDF 1.28 prints a one-time recommendation to install its optional layout
# package the first time tables are searched. Ingestion does not use it.
if hasattr(pymupdf, "no_recommend_layout"):
    pymupdf.no_recommend_layout()

DEFAULT_NEAR_EMPTY_CHAR_THRESHOLD = 20
DEFAULT_SCANNED_IMAGE_COVERAGE = 0.5

_TOKEN_RE = re.compile(r"[0-9A-Za-z]+")
_NUMERIC_VALUE_RE = re.compile(r"[0-9₹$€£¥%]")
_BOLD_FONT_HINTS = ("bold", "black", "heavy", "semibold", "demi", "extrabold", "ultrabold")
_TABLE_LINE_OVERLAP = 0.5


# ---------------------------------------------------------------------------
# Small geometry / text helpers
# ---------------------------------------------------------------------------


def _count_non_whitespace(text: str) -> int:
    return len("".join(text.split()))


def _area(bbox: Sequence[float]) -> float:
    x0, y0, x1, y1 = bbox
    return max(0.0, float(x1) - float(x0)) * max(0.0, float(y1) - float(y0))


def _intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _line_is_inside_table(line_bbox: Sequence[float] | None, table_bbox: Sequence[float] | None) -> bool:
    if not line_bbox or not table_bbox:
        return False
    area = _area(line_bbox)
    if area <= 0:
        cx = (float(line_bbox[0]) + float(line_bbox[2])) / 2
        cy = (float(line_bbox[1]) + float(line_bbox[3])) / 2
        return float(table_bbox[0]) <= cx <= float(table_bbox[2]) and float(table_bbox[1]) <= cy <= float(table_bbox[3])
    return _intersection_area(line_bbox, table_bbox) / area >= _TABLE_LINE_OVERLAP


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _TOKEN_RE.findall(text or "")}


def _row_tokens(rows: Iterable[Sequence[str]]) -> set[str]:
    tokens: set[str] = set()
    for row in rows:
        for cell in row:
            tokens |= _tokens(str(cell or ""))
    return tokens


# ---------------------------------------------------------------------------
# Text layer extraction (lines with formatting hints)
# ---------------------------------------------------------------------------


def _span_is_bold(span: dict[str, Any]) -> bool:
    flags = int(span.get("flags", 0) or 0)
    if flags & 16:  # PyMuPDF bold flag
        return True
    font = str(span.get("font", "")).lower()
    return any(hint in font for hint in _BOLD_FONT_HINTS)


def _extract_lines(page: pymupdf.Page) -> tuple[list[dict[str, Any]], float]:
    """Return text lines (with bbox / size / bold ratio) and the body font size."""

    data = page.get_text("dict", sort=True)
    lines: list[dict[str, Any]] = []
    size_weights: Counter[float] = Counter()

    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for raw_line in block.get("lines", []):
            spans = raw_line.get("spans", [])
            text = normalize_inline_whitespace(
                "".join(str(span.get("text", "")) for span in spans)
            )
            if not text:
                continue
            total_chars = 0
            bold_chars = 0
            weighted_size = 0.0
            for span in spans:
                span_text = str(span.get("text", ""))
                chars = len(span_text.strip())
                if chars == 0:
                    continue
                size = float(span.get("size", 0.0) or 0.0)
                total_chars += chars
                weighted_size += size * chars
                if _span_is_bold(span):
                    bold_chars += chars
                size_weights[round(size * 2) / 2] += chars
            if total_chars == 0:
                continue
            raw_bbox = raw_line.get("bbox", (0.0, 0.0, 0.0, 0.0))
            bbox = tuple(float(value) for value in raw_bbox) if raw_bbox else None
            lines.append(
                {
                    "text": text,
                    "bbox": bbox,
                    "size": weighted_size / total_chars,
                    "bold_ratio": bold_chars / total_chars,
                }
            )

    body_size = 0.0
    if size_weights:
        body_size = float(size_weights.most_common(1)[0][0])
    return lines, body_size


def _body_size_for_lines(lines: Sequence[dict[str, Any]], fallback: float) -> float:
    """Recompute the dominant font size from narrative lines only."""

    weights: Counter[float] = Counter()
    for line in lines:
        size = float(line.get("size") or 0.0)
        if size > 0:
            weights[round(size * 2) / 2] += len(line["text"].replace(" ", ""))
    if not weights:
        return fallback
    return float(weights.most_common(1)[0][0])


def _formatted_lines_for(lines: Sequence[dict[str, Any]], body_size: float) -> list[dict[str, Any]]:
    """Return bold / larger-than-body lines to help heading detection."""

    if body_size <= 0:
        return []
    formatted: list[dict[str, Any]] = []
    for line in lines:
        size = float(line.get("size") or 0.0)
        is_bold = float(line.get("bold_ratio") or 0.0) >= 0.6
        is_large = size - body_size >= 0.75 and size >= body_size * 1.08
        if is_bold or is_large:
            formatted.append({"text": line["text"], "is_bold": is_bold, "is_large": is_large})
    return formatted


def _plain_text_lines(page: pymupdf.Page) -> list[dict[str, Any]]:
    raw_text = page.get_text("text", sort=True) or ""
    lines: list[dict[str, Any]] = []
    for raw_line in raw_text.split("\n"):
        text = normalize_inline_whitespace(raw_line)
        if text:
            lines.append({"text": text, "bbox": None, "size": 0.0, "bold_ratio": 0.0})
    return lines


# ---------------------------------------------------------------------------
# Table extraction and conservative header / key-value classification
# ---------------------------------------------------------------------------


def _cell_is_numeric_like(cell: str) -> bool:
    return bool(_NUMERIC_VALUE_RE.search(cell or ""))


def _looks_like_header_row(first_row: Sequence[str], data_rows: Sequence[Sequence[str]]) -> bool:
    """Recognise a header row only when the evidence is clear.

    Every non-empty header cell must be text-only (no digits, currency symbols
    or percent signs), short and not sentence punctuation. At least one of the
    following rows must contain a numeric / financial value, which is the
    typical shape of a fee or rate schedule. Anything weaker stays ambiguous
    and is flagged for manual review instead of being guessed.
    """

    non_empty = [cell for cell in (normalize_cell(cell) for cell in first_row) if cell]
    if len(non_empty) < 2:
        return False
    for cell in non_empty:
        if _cell_is_numeric_like(cell):
            return False
        if len(cell.split()) > 6 or cell.endswith((".", ";", "!")):
            return False
    for row in data_rows[:3]:
        for cell in row:
            value = normalize_cell(cell)
            if value and _cell_is_numeric_like(value):
                return True
    return False


def _extract_tables(page: pymupdf.Page) -> tuple[list[ExtractedTable], list[str], str | None]:
    """Detect and classify tables on a page without ever raising."""

    try:
        # PyMuPDF 1.28's default table finder is a fast, deterministic vector-line
        # detector. The 2.x line switched the default to a slow ML layout pass
        # that produced phantom empty columns on test grids; ``use_layout=False``
        # is accepted by 1.28 as well (it is simply ignored there), so the call
        # works on both lines. Tables without vector borders may need manual
        # review when real PDFs are inspected.
        try:
            finder = page.find_tables(use_layout=False)
        except TypeError:  # older PyMuPDF without the use_layout switch
            finder = page.find_tables()
        raw_tables = list(finder.tables)
    except Exception as exc:  # noqa: BLE001 - report any PyMuPDF failure
        return [], [], f"{type(exc).__name__}: {exc}"

    tables: list[ExtractedTable] = []
    table_errors: list[str] = []

    for index, raw_table in enumerate(raw_tables):
        warnings: list[str] = []
        try:
            raw_rows = raw_table.extract()
            column_count = int(getattr(raw_table, "col_count", 0) or 0)
            row_count = int(getattr(raw_table, "row_count", 0) or 0)
            raw_bbox = getattr(raw_table, "bbox", None)
            bbox = tuple(float(value) for value in raw_bbox) if raw_bbox is not None else None
        except Exception as exc:  # noqa: BLE001
            message = f"{type(exc).__name__}: {exc}"
            tables.append(
                ExtractedTable(
                    index=index,
                    extraction_failed=True,
                    needs_manual_review=True,
                    warnings=[f"Table extraction failed ({message}). Flagged for manual review."],
                )
            )
            table_errors.append(f"table {index + 1}: extraction failed ({message})")
            continue

        if raw_rows is None:
            tables.append(
                ExtractedTable(
                    index=index,
                    extraction_failed=True,
                    needs_manual_review=True,
                    column_count=max(column_count, 0),
                    bbox=bbox,
                    warnings=["Table extraction returned no rows. Flagged for manual review."],
                )
            )
            table_errors.append(f"table {index + 1}: extraction returned no rows")
            continue

        rows = [[normalize_cell(cell) for cell in row] for row in raw_rows]
        widths = {len(row) for row in rows}
        needs_review = False

        if column_count <= 0:
            column_count = max(widths, default=0)
        if row_count and row_count != len(rows):
            needs_review = True
            warnings.append(f"Detected {row_count} rows but extracted {len(rows)} rows.")
        if len(widths) > 1:
            needs_review = True
            warnings.append("Rows have inconsistent column counts after extraction.")
        if column_count > 0:
            rows = [(row + [""] * (column_count - len(row)))[:column_count] for row in rows]

        non_empty_rows = [row for row in rows if any(cell for cell in row)]
        dropped_empty = len(rows) - len(non_empty_rows)
        if dropped_empty:
            warnings.append(
                f"{dropped_empty} fully empty row(s) contained no cells and are not shown in the structured rendering."
            )
        rows = non_empty_rows

        header_mode: TableHeaderMode = "none"
        headers: list[str] = []
        data_rows: list[list[str]] = rows

        if not rows:
            needs_review = True
            warnings.append("No non-empty cells could be extracted; flagged for manual review.")
        elif column_count <= 1:
            needs_review = True
            warnings.append("Table has a single column; structure could not be interpreted reliably.")
        elif column_count == 2 and all(row[0] for row in rows):
            first_cells = [row[0] for row in rows]
            duplicates = sorted({cell for cell in first_cells if first_cells.count(cell) > 1})
            numeric_labels = [cell for cell in first_cells if _cell_is_numeric_like(cell)]
            if duplicates or numeric_labels:
                needs_review = True
                if duplicates:
                    warnings.append("Two-column table has repeated first-column labels; not treated as a simple label/value table.")
                if numeric_labels:
                    warnings.append("Two-column table has numeric first-column values; not treated as a simple label/value table.")
                header_mode = "none"
            else:
                header_mode = "key_value"
                first_value = rows[0][1] if len(rows[0]) > 1 else ""
                later_numeric = any(
                    len(row) > 1 and row[1] and _cell_is_numeric_like(row[1])
                    for row in rows[1:]
                )
                if len(rows) > 1 and first_value and not _cell_is_numeric_like(first_value) and later_numeric:
                    needs_review = True
                    warnings.append(
                        "Two-column table could be either a header row with data or label/value "
                        "pairs; rendered as label/value pairs - verify against the source PDF."
                    )
        elif _looks_like_header_row(rows[0], rows[1:]):
            header_mode = "detected"
            headers = rows[0]
            data_rows = rows[1:]
            if not data_rows:
                needs_review = True
                warnings.append("Only a header row was extracted (no data rows); flagged for manual review.")
            if any(not header for header in headers):
                needs_review = True
                warnings.append("Header row contains empty cells; flagged for manual review.")
        else:
            needs_review = True
            warnings.append(
                "Column headings could not be identified reliably; rendered with positional 'Column N' labels for manual review."
            )

        tables.append(
            ExtractedTable(
                index=index,
                headers=headers if header_mode == "detected" else [],
                rows=data_rows,
                header_mode=header_mode,
                column_count=column_count,
                bbox=bbox,
                needs_manual_review=needs_review,
                warnings=warnings,
            )
        )

    return tables, table_errors, None


def _table_region_coverage(
    table: ExtractedTable, lines: Sequence[dict[str, Any]]
) -> tuple[list[int], list[str]]:
    """Return line indexes inside the table region and any tokens missing from cells."""

    if table.extraction_failed or table.bbox is None:
        return [], []
    matched = [
        index
        for index, line in enumerate(lines)
        if _line_is_inside_table(line.get("bbox"), table.bbox)
    ]
    if not matched:
        return [], []
    line_tokens: set[str] = set()
    for index in matched:
        line_tokens |= _tokens(lines[index]["text"])
    cell_rows = list(table.rows)
    if table.header_mode == "detected" and table.headers:
        cell_rows = [table.headers, *cell_rows]
    missing = sorted(line_tokens - _row_tokens(cell_rows))
    return matched, missing


# ---------------------------------------------------------------------------
# Page extraction
# ---------------------------------------------------------------------------


def _image_coverage(page: pymupdf.Page) -> tuple[int, float]:
    try:
        image_count = len(page.get_images(full=True))
    except Exception:  # noqa: BLE001 - image probing is best effort
        image_count = 0
    page_rect = page.rect
    page_area = max(float(page_rect.width) * float(page_rect.height), 1.0)
    covered = 0.0
    try:
        for info in page.get_image_info():
            bbox = info.get("bbox")
            if bbox:
                covered += _intersection_area(
                    bbox,
                    (page_rect.x0, page_rect.y0, page_rect.x1, page_rect.y1),
                )
    except Exception:  # noqa: BLE001
        pass
    return image_count, min(covered / page_area, 1.0)


def _error_record(
    source: str,
    page_number: int,
    category: DocumentCategory | None,
    message: str,
) -> DocumentRecord:
    return DocumentRecord(
        text="",
        source=source,
        page=page_number,
        category=category,
        section=None,
        policy_reference=None,
        extraction_type="error",
        metadata={
            "flags": ["extraction_error"],
            "extraction_error": message,
            "tables": [],
            "table_count": 0,
            "table_warnings": [],
            "raw_char_count": 0,
            "char_count": 0,
            "word_count": 0,
            "headings": [],
            "formatted_lines": [],
            "is_scanned_candidate": False,
        },
    )


def _extract_page(
    page: pymupdf.Page,
    *,
    source: str,
    page_number: int,
    category: DocumentCategory | None,
    near_empty_chars: int,
    scanned_image_coverage: float,
) -> tuple[DocumentRecord, list[str]]:
    """Extract one page. Returns the record and page-level extraction errors."""

    page_errors: list[str] = []
    try:
        page_width, page_height = float(page.rect.width), float(page.rect.height)
        image_count, image_coverage = _image_coverage(page)

        warnings: list[str] = []
        flags: list[str] = []
        try:
            lines, body_size = _extract_lines(page)
        except Exception as exc:  # noqa: BLE001
            lines = _plain_text_lines(page)
            body_size = 0.0
            warnings.append(
                f"Structured text extraction failed ({type(exc).__name__}: {exc}); fell back to plain text extraction."
            )
            flags.append("plain_text_fallback")

        tables, table_errors, table_detection_error = _extract_tables(page)
        if table_detection_error:
            flags.append("table_detection_failed")
            page_errors.append(f"table detection failed ({table_detection_error})")
        for table_error in table_errors:
            page_errors.append(table_error)

        excluded_line_indexes: set[int] = set()
        for table in tables:
            matched, missing = _table_region_coverage(table, lines)
            if matched and not missing:
                excluded_line_indexes.update(matched)
            elif matched and missing:
                table.needs_manual_review = True
                preview = ", ".join(missing[:5])
                suffix = "..." if len(missing) > 5 else ""
                table.warnings.append(
                    "Text inside the table region was not fully captured in the extracted "
                    f"cells (missing token(s): {preview}{suffix}); raw page lines were retained "
                    "and the table is flagged for manual review."
                )

        narrative_lines = [
            line for index, line in enumerate(lines) if index not in excluded_line_indexes
        ]
        narrative_text = "\n".join(line["text"] for line in narrative_lines)
        narrative_body_size = _body_size_for_lines(narrative_lines, body_size)
        formatted_lines = _formatted_lines_for(narrative_lines, narrative_body_size)

        tables_with_content = any(
            not table.extraction_failed and (table.rows or table.headers) for table in tables
        )
        table_issue = any(table.extraction_failed or table.needs_manual_review for table in tables)
        raw_non_ws = _count_non_whitespace(narrative_text)

        is_empty = raw_non_ws == 0 and not tables and image_count == 0
        is_scanned = (
            not tables
            and image_count > 0
            and (
                raw_non_ws == 0
                or (raw_non_ws < near_empty_chars and image_coverage >= scanned_image_coverage)
            )
        )
        is_near_empty = (
            not is_empty
            and not is_scanned
            and not tables
            and not tables_with_content
            and raw_non_ws < near_empty_chars
        )

        if not narrative_text.strip() and not tables:
            extraction_type = "scanned" if is_scanned else "empty"
        elif narrative_text.strip() and tables:
            extraction_type = "text_and_tables"
        elif tables:
            extraction_type = "tables_only"
        else:
            extraction_type = "text"

        scan_reason: str | None = None
        if is_scanned:
            flags.append("scanned_page_candidate")
            scan_reason = (
                f"no extractable text and {image_count} embedded image(s) covering "
                f"{image_coverage:.0%} of the page; OCR was not performed"
            )
        if is_empty:
            flags.append("empty_page")
        if is_near_empty:
            flags.append("near_empty_page")
        if tables:
            flags.append("tables_detected")
        if table_issue:
            flags.append("table_needs_manual_review")
        if any(table.extraction_failed for table in tables):
            flags.append("table_extraction_failed")

        table_warnings = [
            f"table {table.index + 1}: {warning}"
            for table in tables
            for warning in table.warnings
        ]

        metadata: dict[str, Any] = {
            "extraction_method": "pymupdf",
            "raw_char_count": raw_non_ws,
            "char_count": raw_non_ws,
            "word_count": len(re.findall(r"\S+", narrative_text)),
            "line_count": len(narrative_lines),
            "page_width": round(page_width, 2),
            "page_height": round(page_height, 2),
            "image_count": image_count,
            "image_coverage": round(image_coverage, 3),
            "tables": [table.model_dump(mode="json") for table in tables],
            "table_count": len(tables),
            "table_warnings": table_warnings,
            "table_detection_error": table_detection_error,
            "is_scanned_candidate": is_scanned,
            "scan_reason": scan_reason,
            "formatted_lines": formatted_lines,
            "flags": flags,
        }
        if warnings:
            metadata["extraction_warnings"] = warnings
        if table_detection_error:
            metadata["table_detection_error"] = table_detection_error

        record = DocumentRecord(
            text=narrative_text,
            source=source,
            page=page_number,
            category=category,
            section=None,
            policy_reference=extract_policy_reference(narrative_text),
            extraction_type=extraction_type,
            metadata=metadata,
        )
        return record, page_errors
    except Exception as exc:  # noqa: BLE001 - one page must never abort the document
        message = f"page {page_number}: {type(exc).__name__}: {exc}"
        return _error_record(source, page_number, category, message), [message]


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class PdfDocumentLoader:
    """Load FinBase PDFs page by page into structured records."""

    def __init__(
        self,
        *,
        near_empty_char_threshold: int = DEFAULT_NEAR_EMPTY_CHAR_THRESHOLD,
        scanned_image_coverage: float = DEFAULT_SCANNED_IMAGE_COVERAGE,
    ) -> None:
        if near_empty_char_threshold < 1:
            raise ValueError("near_empty_char_threshold must be at least 1")
        if not 0.0 < scanned_image_coverage <= 1.0:
            raise ValueError("scanned_image_coverage must be within (0, 1]")
        self.near_empty_char_threshold = near_empty_char_threshold
        self.scanned_image_coverage = scanned_image_coverage

    def load(self, pdf_path: str | Path) -> DocumentLoadResult:
        path = Path(pdf_path)
        source = source_filename(path)
        category = get_category_for_source(source)
        base: dict[str, Any] = {"source": source, "category": category}

        if not path.exists():
            return DocumentLoadResult(
                **base,
                status="not_found",
                error=f"PDF file not found: {source}",
            )
        if not path.is_file():
            return DocumentLoadResult(
                **base,
                status="unreadable",
                error=f"Path is not a regular file: {source}",
            )

        try:
            document = pymupdf.open(str(path))
        except FileNotFoundError:
            return DocumentLoadResult(**base, status="not_found", error=f"PDF file not found: {source}")
        except pymupdf.EmptyFileError:
            return DocumentLoadResult(**base, status="invalid_pdf", error="PDF file is empty (0 bytes).")
        except pymupdf.FileDataError as exc:
            return DocumentLoadResult(
                **base, status="invalid_pdf", error=f"Invalid or corrupt PDF: {exc}"
            )
        except PermissionError as exc:
            return DocumentLoadResult(
                **base, status="unreadable", error=f"PDF file is not accessible: {exc}"
            )
        except OSError as exc:
            return DocumentLoadResult(
                **base, status="unreadable", error=f"PDF file could not be read: {exc}"
            )
        except Exception as exc:  # noqa: BLE001
            return DocumentLoadResult(
                **base, status="error", error=f"Unexpected error opening PDF: {type(exc).__name__}: {exc}"
            )

        try:
            if not getattr(document, "is_pdf", False):
                return DocumentLoadResult(**base, status="invalid_pdf", error="File is not a PDF document.")
            if document.needs_pass:
                return DocumentLoadResult(
                    **base,
                    status="encrypted",
                    error="PDF is encrypted and requires a password; it was not decrypted.",
                )

            result_warnings: list[str] = []
            if getattr(document, "is_repaired", False):
                result_warnings.append(
                    "PDF structure was repaired by PyMuPDF while opening; verify the source file."
                )

            try:
                page_count = len(document)
            except Exception as exc:  # noqa: BLE001
                return DocumentLoadResult(
                    **base,
                    status="error",
                    error=f"Could not determine page count: {type(exc).__name__}: {exc}",
                    warnings=result_warnings,
                )

            records: list[DocumentRecord] = []
            extraction_errors: list[str] = []

            for index in range(page_count):
                page_number = index + 1
                try:
                    page = document.load_page(index)
                    record, page_errors = _extract_page(
                        page,
                        source=source,
                        page_number=page_number,
                        category=category,
                        near_empty_chars=self.near_empty_char_threshold,
                        scanned_image_coverage=self.scanned_image_coverage,
                    )
                except Exception as exc:  # noqa: BLE001 - one page must never abort the document
                    message = f"page {page_number}: {type(exc).__name__}: {exc}"
                    record = _error_record(source, page_number, category, message)
                    page_errors = [message]
                records.append(record)
                for page_error in page_errors:
                    extraction_errors.append(f"page {page_number}: {page_error}")

            return self._build_result(
                base=base,
                page_count=page_count,
                records=records,
                extraction_errors=extraction_errors,
                result_warnings=result_warnings,
            )
        finally:
            try:
                document.close()
            except Exception:  # noqa: BLE001
                pass

    def load_many(self, paths: Iterable[str | Path]) -> list[DocumentLoadResult]:
        return [self.load(path) for path in paths]

    @staticmethod
    def _build_result(
        *,
        base: dict[str, Any],
        page_count: int,
        records: Sequence[DocumentRecord],
        extraction_errors: list[str],
        result_warnings: list[str],
    ) -> DocumentLoadResult:
        empty_pages: list[int] = []
        near_empty_pages: list[int] = []
        scanned_pages: list[int] = []
        suspicious_pages: set[int] = set()
        pages_with_text = 0
        pages_with_tables = 0
        tables_found = 0
        tables_extracted = 0
        warnings = list(result_warnings)

        for record in records:
            metadata = record.metadata
            flags = set(metadata.get("flags") or [])
            tables = metadata.get("tables") or []
            if record.extraction_type == "error":
                suspicious_pages.add(record.page)
                warnings.append(
                    f"page {record.page}: extraction failed: {metadata.get('extraction_error', 'unknown error')}"
                )
                continue
            if "empty_page" in flags:
                empty_pages.append(record.page)
                suspicious_pages.add(record.page)
            if "near_empty_page" in flags:
                near_empty_pages.append(record.page)
                suspicious_pages.add(record.page)
            if "scanned_page_candidate" in flags:
                scanned_pages.append(record.page)
                suspicious_pages.add(record.page)
                warnings.append(
                    f"page {record.page}: no extractable text with embedded image(s) - "
                    "possible scanned page; OCR was not performed."
                )
            if tables:
                pages_with_tables += 1
                tables_found += len(tables)
                tables_extracted += sum(
                    1 for table in tables if not table.get("extraction_failed") and (table.get("rows") or table.get("headers"))
                )
                if any(table.get("extraction_failed") or table.get("needs_manual_review") for table in tables):
                    suspicious_pages.add(record.page)
                for warning in metadata.get("table_warnings") or []:
                    warnings.append(f"page {record.page} {warning}")
                if metadata.get("table_detection_error"):
                    suspicious_pages.add(record.page)
            if metadata.get("table_detection_error"):
                suspicious_pages.add(record.page)
            has_text_content = bool((record.text or "").strip()) or any(
                not table.get("extraction_failed") and (table.get("rows") or table.get("headers"))
                for table in tables
            )
            if record.source and has_text_content:
                pages_with_text += 1

        return DocumentLoadResult(
            **base,
            status="processed",
            page_count=page_count,
            pages_with_text=pages_with_text,
            pages_with_tables=pages_with_tables,
            empty_pages=empty_pages,
            near_empty_pages=near_empty_pages,
            scanned_page_candidates=scanned_pages,
            suspicious_pages=sorted(suspicious_pages),
            records=list(records),
            tables_found=tables_found,
            tables_extracted=tables_extracted,
            extraction_errors=list(extraction_errors),
            warnings=warnings,
        )


def load_pdf_document(pdf_path: str | Path) -> DocumentLoadResult:
    """Convenience wrapper around ``PdfDocumentLoader().load``."""

    return PdfDocumentLoader().load(pdf_path)
