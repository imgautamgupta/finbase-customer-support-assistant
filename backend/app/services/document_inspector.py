"""Phase 2 document inspection pipeline and report generation.

Runs the loader over every PDF in the data directory, preprocesses the page
records, writes human-readable per-PDF text previews and produces JSON and
Markdown ingestion reports. Nothing is fabricated: missing documents are
reported as missing and suspicious pages/tables are flagged for manual review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from app.schemas.document_schema import DocumentLoadResult, DocumentRecord
from app.services.document_loader import PdfDocumentLoader
from app.services.metadata import EXPECTED_DOCUMENTS, EXPECTED_DOCUMENT_COUNT
from app.services.preprocessing import detect_duplicate_content, preprocess_records

REPORT_JSON_NAME = "ingestion_report.json"
REPORT_MARKDOWN_NAME = "ingestion_report.md"
PREVIEW_DIR_NAME = "previews"
PREVIEW_SUFFIX = ".preview.txt"


@dataclass
class DocumentInspection:
    """Everything known about one PDF after loading and preprocessing."""

    source: str
    title: str | None
    category: str | None
    expected: bool
    found: bool
    result: DocumentLoadResult
    records: list[DocumentRecord] = field(default_factory=list)
    preview_path: str | None = None

    @property
    def processed(self) -> bool:
        return self.found and self.result.status == "processed"

    @property
    def processed_ok(self) -> bool:
        return self.processed and self.result.processed_ok


# ---------------------------------------------------------------------------
# Inspection pipeline
# ---------------------------------------------------------------------------


def _finding_key(finding: dict[str, Any]) -> tuple[Any, ...]:
    return (
        finding.get("kind"),
        finding.get("source"),
        finding.get("page"),
        finding.get("similar_to_source"),
        finding.get("similar_to_page"),
    )


def _merge_duplicate_findings(records: Sequence[DocumentRecord]) -> None:
    """Add cross-document duplicate findings on top of per-document ones."""

    if not records:
        return
    findings = detect_duplicate_content(records)
    by_location: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for finding in findings:
        by_location.setdefault((finding.source, finding.page), []).append(
            finding.model_dump(mode="json")
        )
    for record in records:
        existing = record.metadata.setdefault("duplicate_findings", [])
        seen = {_finding_key(item) for item in existing if isinstance(item, dict)}
        for item in by_location.get((record.source, record.page), []):
            key = _finding_key(item)
            if key not in seen:
                existing.append(item)
                seen.add(key)
        flags = record.metadata.setdefault("flags", [])
        if existing and "possible_duplicate_content" not in flags:
            flags.append("possible_duplicate_content")


def _missing_result(source: str, category: str | None, data_dir: Path) -> DocumentLoadResult:
    return DocumentLoadResult(
        source=source,
        category=category,  # type: ignore[arg-type]
        status="not_found",
        error=f"Expected PDF not found in data directory {data_dir.name}/: {source}",
    )


def inspect_documents(
    data_dir: str | Path,
    *,
    loader: PdfDocumentLoader | None = None,
) -> list[DocumentInspection]:
    """Inspect all expected PDFs (and any other PDFs) in ``data_dir``.

    Missing expected files are included with ``found=False`` and status
    ``not_found``. Additional PDFs that are not part of the six expected
    documents are processed too and flagged ``expected=False``.
    """

    data_dir = Path(data_dir)
    loader = loader or PdfDocumentLoader()
    expected_names = {document.filename for document in EXPECTED_DOCUMENTS}
    inspections: list[DocumentInspection] = []

    for expected in EXPECTED_DOCUMENTS:
        path = data_dir / expected.filename
        if path.is_file():
            result = loader.load(path)
            records = preprocess_records(result.records) if result.records else []
            inspections.append(
                DocumentInspection(
                    source=expected.filename,
                    title=expected.title,
                    category=expected.category,
                    expected=True,
                    found=True,
                    result=result,
                    records=records,
                )
            )
        else:
            inspections.append(
                DocumentInspection(
                    source=expected.filename,
                    title=expected.title,
                    category=expected.category,
                    expected=True,
                    found=False,
                    result=_missing_result(expected.filename, expected.category, data_dir),
                    records=[],
                )
            )

    if data_dir.is_dir():
        extra_paths = sorted(
            path
            for path in data_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".pdf"
            and path.name not in expected_names
        )
        for path in extra_paths:
            result = loader.load(path)
            records = preprocess_records(result.records) if result.records else []
            inspections.append(
                DocumentInspection(
                    source=path.name,
                    title=None,
                    category=result.category,
                    expected=False,
                    found=True,
                    result=result,
                    records=records,
                )
            )

    _merge_duplicate_findings([record for inspection in inspections for record in inspection.records])
    return inspections


# ---------------------------------------------------------------------------
# Previews
# ---------------------------------------------------------------------------


def write_previews(inspections: Sequence[DocumentInspection], reports_dir: str | Path) -> None:
    """Write one readable text preview per found PDF under ``reports/previews``."""

    previews_dir = Path(reports_dir) / PREVIEW_DIR_NAME
    previews_dir.mkdir(parents=True, exist_ok=True)
    for old_preview in previews_dir.glob(f"*{PREVIEW_SUFFIX}"):
        old_preview.unlink()

    for inspection in inspections:
        inspection.preview_path = None
        if not inspection.found:
            continue
        lines: list[str] = [
            f"Source: {inspection.source}",
            f"Category: {inspection.category or '[unclassified]'}",
            f"Status: {inspection.result.status}",
            f"Pages: {inspection.result.page_count}",
        ]
        if inspection.result.error:
            lines.append(f"Error: {inspection.result.error}")
        lines.append("")
        for record in inspection.records:
            metadata = record.metadata
            lines.append("=" * 72)
            lines.append(f"Page {record.page}")
            lines.append(f"Section: {record.section if record.section else '[not identified]'}")
            parent = metadata.get("parent_section")
            if parent:
                lines.append(f"Parent section: {parent}")
            lines.append(f"Policy reference: {record.policy_reference or '[not identified]'}")
            lines.append(f"Extraction type: {record.extraction_type}")
            flags = metadata.get("flags") or []
            if flags:
                lines.append(f"Flags: {', '.join(flags)}")
            for warning in metadata.get("table_warnings") or []:
                lines.append(f"Table warning: {warning}")
            for candidate in metadata.get("broken_word_candidates") or []:
                lines.append(
                    "Broken-word candidate (line "
                    f"{candidate.get('line_number')}): ...{candidate.get('line_ending')} | "
                    f"{candidate.get('next_line_start')}..."
                )
            for finding in metadata.get("duplicate_findings") or []:
                lines.append(f"Duplicate finding [{finding.get('kind')}]: {finding.get('detail')}")
            lines.append("-" * 72)
            lines.append(record.text if record.text else "[no extractable text]")
            lines.append("")
        preview_file = previews_dir / f"{Path(inspection.source).stem}{PREVIEW_SUFFIX}"
        preview_file.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8", newline="\n")
        inspection.preview_path = f"{PREVIEW_DIR_NAME}/{preview_file.name}"


# ---------------------------------------------------------------------------
# Report data
# ---------------------------------------------------------------------------


def _record_summary(record: DocumentRecord) -> dict[str, Any]:
    metadata = record.metadata
    tables = [table for table in (metadata.get("tables") or []) if isinstance(table, dict)]
    return {
        "page": record.page,
        "extraction_type": record.extraction_type,
        "section": record.section,
        "parent_section": metadata.get("parent_section"),
        "policy_reference": record.policy_reference,
        "char_count": metadata.get("char_count", len(record.text or "")),
        "raw_char_count": metadata.get("raw_char_count", 0),
        "word_count": metadata.get("word_count", 0),
        "headings": [
            heading.get("text")
            for heading in (metadata.get("headings") or [])
            if isinstance(heading, dict) and heading.get("text")
        ],
        "table_count": len(tables),
        "tables_needing_manual_review": sum(
            1
            for table in tables
            if table.get("needs_manual_review") or table.get("extraction_failed")
        ),
        "broken_word_candidates": len(metadata.get("broken_word_candidates") or []),
        "duplicate_findings": len(metadata.get("duplicate_findings") or []),
        "scanned_page_candidate": bool(metadata.get("is_scanned_candidate")),
        "flags": list(metadata.get("flags") or []),
    }


def _document_summary(inspection: DocumentInspection) -> dict[str, Any]:
    result = inspection.result
    processed = inspection.processed
    records = inspection.records

    text_records = [record for record in records if (record.text or "").strip()]
    page_tables: list[dict[str, Any]] = []
    table_warnings: list[dict[str, Any]] = []
    tables_needing_review: list[dict[str, Any]] = []
    scanned_warnings: list[dict[str, Any]] = []
    broken_words: list[dict[str, Any]] = []
    duplicate_findings: list[dict[str, Any]] = []
    policy_references: list[dict[str, Any]] = []
    headings_found: list[str] = []

    for record in records:
        metadata = record.metadata
        for table in metadata.get("tables") or []:
            if not isinstance(table, dict):
                continue
            entry = {
                "page": record.page,
                "table_index": int(table.get("index", 0)) + 1,
                "header_mode": table.get("header_mode"),
                "column_count": table.get("column_count"),
                "row_count": len(table.get("rows") or []),
                "extraction_failed": bool(table.get("extraction_failed")),
                "needs_manual_review": bool(table.get("needs_manual_review")),
                "warnings": list(table.get("warnings") or []),
            }
            page_tables.append(entry)
            if entry["needs_manual_review"] or entry["extraction_failed"]:
                tables_needing_review.append(entry)
            for warning in entry["warnings"]:
                table_warnings.append(
                    {
                        "source": inspection.source,
                        "page": record.page,
                        "table_index": entry["table_index"],
                        "warning": warning,
                    }
                )
        if "scanned_page_candidate" in (metadata.get("flags") or []):
            scanned_warnings.append(
                {
                    "source": inspection.source,
                    "page": record.page,
                    "reason": metadata.get("scan_reason")
                    or "no extractable text with embedded images; OCR was not performed",
                }
            )
        for candidate in metadata.get("broken_word_candidates") or []:
            broken_words.append({"source": inspection.source, "page": record.page, **candidate})
        for finding in metadata.get("duplicate_findings") or []:
            duplicate_findings.append(dict(finding))
        if record.policy_reference:
            policy_references.append(
                {
                    "source": inspection.source,
                    "page": record.page,
                    "policy_reference": record.policy_reference,
                }
            )
        for heading in metadata.get("headings") or []:
            if isinstance(heading, dict) and heading.get("text"):
                headings_found.append(heading["text"])

    total_extracted_chars = sum(len(record.text or "") for record in records)
    total_non_whitespace_chars = sum(
        sum(1 for character in (record.text or "") if not character.isspace())
        for record in records
    )
    tables_found = len(page_tables)

    return {
        "source": inspection.source,
        "title": inspection.title,
        "category": inspection.category,
        "expected": inspection.expected,
        "found": inspection.found,
        "status": result.status,
        "processed": processed,
        "processed_ok": inspection.processed_ok,
        "error": result.error,
        "page_count": result.page_count if processed else 0,
        "pages_with_extracted_text": len(text_records),
        "pages_with_tables": sum(1 for record in records if (record.metadata.get("tables") or [])),
        "empty_pages": list(result.empty_pages) if processed else [],
        "near_empty_pages": list(result.near_empty_pages) if processed else [],
        "scanned_page_candidates": list(result.scanned_page_candidates) if processed else [],
        "suspicious_pages": list(result.suspicious_pages) if processed else [],
        "total_extracted_chars": total_extracted_chars,
        "total_non_whitespace_chars": total_non_whitespace_chars,
        "total_raw_narrative_chars": sum(
            int(record.metadata.get("raw_char_count", 0) or 0) for record in records
        ),
        "total_document_records": len(records),
        "tables_found": tables_found,
        "tables_extracted": sum(
            1 for table in page_tables if not table["extraction_failed"]
        ),
        "tables_needing_manual_review": len(tables_needing_review),
        "table_extraction_warnings": table_warnings,
        "scanned_page_warnings": scanned_warnings,
        "extraction_errors": list(result.extraction_errors)
        if processed
        else ([] if not inspection.found else ([result.error] if result.error else [])),
        "duplicate_findings": duplicate_findings,
        "broken_word_candidates": broken_words,
        "headings_found": headings_found,
        "policy_references_found": policy_references,
        "pages_without_confident_section": [
            record.page
            for record in records
            if (record.text or "").strip() and record.section is None
        ],
        "records": [_record_summary(record) for record in records],
        "preview_file": inspection.preview_path,
        "tables": page_tables,
    }


def _page_groups(items: Sequence[dict[str, Any]], key: str = "pages") -> list[dict[str, Any]]:
    return [{"source": item["source"], key: item[key]} for item in items if item.get(key)]


def _manual_review_recommendations(
    documents: Sequence[dict[str, Any]],
) -> list[str]:
    recommendations: list[str] = []
    missing = [document for document in documents if document["expected"] and not document["found"]]
    if missing:
        names = ", ".join(document["source"] for document in missing)
        recommendations.append(
            "Place the missing original PDF(s) in the data directory before ingesting: "
            f"{names}. No substitute or synthetic content was created."
        )

    processed_documents = [document for document in documents if document["processed"]]
    if not processed_documents:
        recommendations.append(
            "No PDF could be processed yet; this report contains file-presence metadata only "
            "and no extracted policy content."
        )

    for document in documents:
        source = document["source"]
        if not document["found"]:
            continue
        if not document["processed"]:
            detail = f" ({document['error']})" if document.get("error") else ""
            recommendations.append(
                f"{source}: could not be processed (status: {document['status']}){detail}. "
                "Verify the file is a valid, unencrypted PDF before retrying."
            )
            continue
        if document["scanned_page_candidates"]:
            pages = ", ".join(str(page) for page in document["scanned_page_candidates"])
            recommendations.append(
                f"{source}: page(s) {pages} have no extractable text and embedded image(s); likely "
                "scanned. OCR was not performed - review them visually or add OCR before relying on them."
            )
        if document["empty_pages"]:
            pages = ", ".join(str(page) for page in document["empty_pages"])
            recommendations.append(
                f"{source}: page(s) {pages} are empty; confirm they are intentionally blank in the source PDF."
            )
        if document["near_empty_pages"]:
            pages = ", ".join(str(page) for page in document["near_empty_pages"])
            recommendations.append(
                f"{source}: page(s) {pages} contain almost no extractable text; check for failed text extraction."
            )
        if document["tables_needing_manual_review"]:
            pages = sorted(
                {
                    table["page"]
                    for table in document["tables"]
                    if table["needs_manual_review"] or table["extraction_failed"]
                }
            )
            page_list = ", ".join(str(page) for page in pages)
            recommendations.append(
                f"{source}: {document['tables_needing_manual_review']} table(s) on page(s) {page_list} "
                "need manual review; verify every value against the source PDF (see table warnings)."
            )
        if document["extraction_errors"]:
            recommendations.append(
                f"{source}: {len(document['extraction_errors'])} extraction error(s) recorded; "
                "inspect the affected pages and re-extract before use."
            )
        if document["broken_word_candidates"]:
            pages = sorted({item["page"] for item in document["broken_word_candidates"]})
            page_list = ", ".join(str(page) for page in pages)
            recommendations.append(
                f"{source}: possible broken words across line wraps on page(s) {page_list}; "
                "compare against the source PDF (text was left unchanged)."
            )
        if document["duplicate_findings"]:
            pages = sorted({item["page"] for item in document["duplicate_findings"]})
            page_list = ", ".join(str(page) for page in pages)
            recommendations.append(
                f"{source}: possible duplicate content flagged on page(s) {page_list}; compare "
                "policy references and applicability manually before any deduplication (nothing was removed)."
            )
        if document["pages_without_confident_section"]:
            pages = ", ".join(str(page) for page in document["pages_without_confident_section"])
            recommendations.append(
                f"{source}: no section heading was confidently identified on page(s) {pages}; "
                "the section was left null rather than guessed."
            )

    if processed_documents:
        recommendations.append(
            "Financial values, rates, fees, dates and policy codes are reported exactly as extracted; "
            "compare them with the original PDFs before treating them as verified facts."
        )
    if not recommendations:
        recommendations.append("No manual review items were raised.")
    return recommendations


def build_report(
    inspections: Sequence[DocumentInspection],
    *,
    data_dir: str | Path,
    reports_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble the JSON report dict from an inspection run."""

    documents = [_document_summary(inspection) for inspection in inspections]
    expected_docs = [document for document in documents if document["expected"]]
    other_docs = [document for document in documents if not document["expected"]]

    missing = [
        {
            "source": document["source"],
            "title": document["title"],
            "category": document["category"],
            "reason": document["error"],
        }
        for document in expected_docs
        if not document["found"]
    ]

    table_warnings = [
        warning
        for document in documents
        for warning in document["table_extraction_warnings"]
    ]
    scanned_warnings = [
        warning for document in documents for warning in document["scanned_page_warnings"]
    ]
    extraction_errors = [
        {"source": document["source"], "error": error}
        for document in documents
        for error in document["extraction_errors"]
    ]
    duplicate_findings = [
        finding for document in documents for finding in document["duplicate_findings"]
    ]
    broken_word_candidates = [
        candidate for document in documents for candidate in document["broken_word_candidates"]
    ]
    tables_needing_review = [
        {"source": document["source"], **table}
        for document in documents
        for table in document["tables"]
        if table["needs_manual_review"] or table["extraction_failed"]
    ]
    previews = [
        {"source": document["source"], "preview": document["preview_file"]}
        for document in documents
        if document["preview_file"]
    ]

    processed = [document for document in documents if document["processed"]]
    totals = {
        "expected_documents": EXPECTED_DOCUMENT_COUNT,
        "found_documents": sum(1 for document in expected_docs if document["found"]),
        "successfully_processed_documents": len(processed),
        "cleanly_processed_documents": sum(1 for document in processed if document["processed_ok"]),
        "missing_documents_count": len(missing),
        "unexpected_pdfs_count": len(other_docs),
        "total_pages": sum(document["page_count"] for document in processed),
        "pages_with_extracted_text": sum(
            document["pages_with_extracted_text"] for document in processed
        ),
        "empty_pages_count": sum(len(document["empty_pages"]) for document in processed),
        "near_empty_pages_count": sum(
            len(document["near_empty_pages"]) for document in processed
        ),
        "scanned_page_candidates_count": sum(
            len(document["scanned_page_candidates"]) for document in processed
        ),
        "suspicious_pages_count": sum(len(document["suspicious_pages"]) for document in processed),
        "total_extracted_chars": sum(document["total_extracted_chars"] for document in processed),
        "total_non_whitespace_chars": sum(
            document["total_non_whitespace_chars"] for document in processed
        ),
        "total_document_records": sum(document["total_document_records"] for document in processed),
        "tables_found": sum(document["tables_found"] for document in processed),
        "tables_extracted": sum(document["tables_extracted"] for document in processed),
        "tables_needing_manual_review": len(tables_needing_review),
        "table_extraction_warnings_count": len(table_warnings),
        "scanned_page_warnings_count": len(scanned_warnings),
        "extraction_errors_count": len(extraction_errors),
        "duplicate_findings_count": len(duplicate_findings),
        "broken_word_candidates_count": len(broken_word_candidates),
    }

    report: dict[str, Any] = {
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_directory": str(Path(data_dir)),
        "reports_directory": str(Path(reports_dir)),
        "artifacts": {
            "json_report": REPORT_JSON_NAME,
            "markdown_report": REPORT_MARKDOWN_NAME,
            "previews_directory": PREVIEW_DIR_NAME,
            "previews": previews,
        },
        "summary": {
            **totals,
            "missing_documents": missing,
            "unexpected_pdfs": [document["source"] for document in other_docs],
        },
        "documents": documents,
        "missing_documents": missing,
        "unexpected_pdfs": [document["source"] for document in other_docs],
        "table_results": {
            "tables_found": totals["tables_found"],
            "tables_extracted": totals["tables_extracted"],
            "tables_needing_manual_review_count": totals["tables_needing_manual_review"],
            "tables_needing_manual_review": tables_needing_review,
            "table_extraction_warnings": table_warnings,
            "table_extraction_warnings_count": len(table_warnings),
        },
        "scanned_document_warnings": scanned_warnings,
        "scanned_document_warnings_count": len(scanned_warnings),
        "empty_pages": _page_groups(
            [{"source": d["source"], "pages": d["empty_pages"]} for d in processed]
        ),
        "near_empty_pages": _page_groups(
            [{"source": d["source"], "pages": d["near_empty_pages"]} for d in processed],
            key="pages",
        ),
        "scanned_page_candidates": _page_groups(
            [{"source": d["source"], "pages": d["scanned_page_candidates"]} for d in processed],
            key="pages",
        ),
        "suspicious_pages": _page_groups(
            [{"source": d["source"], "pages": d["suspicious_pages"]} for d in processed],
            key="pages",
        ),
        "extraction_errors": extraction_errors,
        "extraction_errors_count": len(extraction_errors),
        "duplicate_findings": duplicate_findings,
        "duplicate_findings_count": len(duplicate_findings),
        "broken_word_candidates": broken_word_candidates,
        "broken_word_candidates_count": len(broken_word_candidates),
        "manual_review_recommendations": _manual_review_recommendations(documents),
        "notes": [
            "Original PDFs are opened read-only and are never modified.",
            "Missing expected PDFs are reported as missing; no synthetic or substitute content is created.",
            "Table cells are rendered as 'Heading: value' blocks where headings are reliable; ambiguous tables are flagged, not guessed.",
            "Possible duplicate content is flagged only; nothing is deleted or merged.",
            "No chunking, embeddings, vector store or LLM processing is part of Phase 2.",
        ],
    }
    return report


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def _md(value: Any) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _join_pages(pages: Sequence[int]) -> str:
    return ", ".join(str(page) for page in pages) if pages else "none"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render the ingestion report as readable Markdown."""

    summary = report["summary"]
    lines: list[str] = [
        "# FinBase PDF Ingestion Report (Phase 2)",
        "",
        f"- Generated (UTC): {report['generated_at']}",
        f"- Data directory: `{report['data_directory']}`",
        f"- Reports directory: `{report['reports_directory']}`",
        "- Mode: PDF extraction and preprocessing only (no chunking, embeddings, vector store or LLM).",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Expected documents | {summary['expected_documents']} |",
        f"| Found documents | {summary['found_documents']} |",
        f"| Successfully processed documents | {summary['successfully_processed_documents']} |",
        f"| Cleanly processed (no extraction errors) | {summary['cleanly_processed_documents']} |",
        f"| Missing documents | {summary['missing_documents_count']} |",
        f"| Unexpected extra PDFs | {summary['unexpected_pdfs_count']} |",
        f"| Total pages | {summary['total_pages']} |",
        f"| Pages with extracted text | {summary['pages_with_extracted_text']} |",
        f"| Empty pages | {summary['empty_pages_count']} |",
        f"| Near-empty pages | {summary['near_empty_pages_count']} |",
        f"| Scanned-page candidates | {summary['scanned_page_candidates_count']} |",
        f"| Suspicious pages | {summary['suspicious_pages_count']} |",
        f"| Total extracted characters | {summary['total_extracted_chars']} |",
        f"| Total document records | {summary['total_document_records']} |",
        f"| Tables detected | {summary['tables_found']} |",
        f"| Tables extracted | {summary['tables_extracted']} |",
        f"| Tables needing manual review | {summary['tables_needing_manual_review']} |",
        f"| Table extraction warnings | {summary['table_extraction_warnings_count']} |",
        f"| Scanned-page warnings | {summary['scanned_page_warnings_count']} |",
        f"| Extraction errors | {summary['extraction_errors_count']} |",
        f"| Possible duplicate findings | {summary['duplicate_findings_count']} |",
        f"| Broken-word candidates | {summary['broken_word_candidates_count']} |",
        "",
        "## Documents",
        "",
        "| Source | Title | Category | Expected | Found | Status | Pages | Pages w/ text | Extracted chars | Tables extracted / found |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for document in report["documents"]:
        lines.append(
            "| "
            + " | ".join(
                _md(value)
                for value in (
                    f"`{document['source']}`",
                    document["title"] or "-",
                    f"`{document['category']}`" if document["category"] else "-",
                    "yes" if document["expected"] else "no (extra PDF)",
                    "yes" if document["found"] else "no",
                    document["status"],
                    document["page_count"],
                    document["pages_with_extracted_text"],
                    document["total_extracted_chars"],
                    f"{document['tables_extracted']} / {document['tables_found']}",
                )
            )
            + " |"
        )

    lines += ["", "## Missing documents", ""]
    if report["missing_documents"]:
        lines.append(
            "These expected PDFs were not found. Nothing was fabricated in their place."
        )
        lines.append("")
        for item in report["missing_documents"]:
            lines.append(
                f"- `{item['source']}` - {item['title']} (`{item['category']}`): {item['reason']}"
            )
    else:
        lines.append("None - all expected PDFs were found.")
    if report["unexpected_pdfs"]:
        lines += ["", "Additional PDFs found outside the expected list: " + ", ".join(
            f"`{source}`" for source in report["unexpected_pdfs"]
        )]

    lines += ["", "## Per-document details", ""]
    for document in report["documents"]:
        heading = f"### `{document['source']}`"
        if document["title"]:
            heading += f" - {document['title']}"
        lines += [heading, ""]
        if not document["found"]:
            lines += [
                f"- Status: **not found** (`{document['status']}`)",
                f"- Category: `{document['category']}`",
                f"- Detail: {document['error']}",
                "- Preview: none (file is missing)",
                "",
            ]
            continue
        lines += [
            f"- Category: `{document['category'] or 'unclassified'}`",
            f"- Status: `{document['status']}` (processed cleanly: {'yes' if document['processed_ok'] else 'no'})",
            f"- Pages: {document['page_count']} | pages with extracted text: {document['pages_with_extracted_text']} | pages with tables: {document['pages_with_tables']}",
            f"- Extracted characters: {document['total_extracted_chars']} (non-whitespace: {document['total_non_whitespace_chars']}; raw narrative: {document['total_raw_narrative_chars']})",
            f"- Tables: found {document['tables_found']}, extracted {document['tables_extracted']}, needing manual review {document['tables_needing_manual_review']}",
            f"- Empty pages: {_join_pages(document['empty_pages'])} | near-empty: {_join_pages(document['near_empty_pages'])} | scanned candidates: {_join_pages(document['scanned_page_candidates'])} | suspicious: {_join_pages(document['suspicious_pages'])}",
            f"- Extraction errors: {len(document['extraction_errors'])}",
            f"- Preview: `{document['preview_file']}`" if document["preview_file"] else "- Preview: none",
            "",
        ]
        if document["error"]:
            lines += [f"Error: {document['error']}", ""]
        if document["records"]:
            lines += [
                "| Page | Type | Section | Policy ref | Chars | Tables (review) | Flags |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for record in document["records"]:
                flags = ", ".join(record["flags"]) or "-"
                section = record["section"] or "[not identified]"
                parent = record["parent_section"]
                if parent and parent != section:
                    section = f"{section} (parent: {parent})"
                lines.append(
                    "| "
                    + " | ".join(
                        _md(value)
                        for value in (
                            record["page"],
                            record["extraction_type"],
                            section,
                            record["policy_reference"] or "-",
                            record["char_count"],
                            f"{record['table_count']} ({record['tables_needing_manual_review']})",
                            flags,
                        )
                    )
                    + " |"
                )
            lines.append("")
        if document["extraction_errors"]:
            lines += ["Extraction errors:", ""]
            lines += [f"- {error}" for error in document["extraction_errors"]]
            lines.append("")

    lines += ["## Table extraction results", ""]
    if report["table_results"]["tables_needing_manual_review"] or report["table_results"]["table_extraction_warnings"]:
        if report["table_results"]["tables_needing_manual_review"]:
            lines += [
                "| Source | Page | Table | Mode | Rows x Cols | Flags | Warnings |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
            for table in report["table_results"]["tables_needing_manual_review"]:
                flags = "failed" if table["extraction_failed"] else "manual review"
                lines.append(
                    "| "
                    + " | ".join(
                        _md(value)
                        for value in (
                            f"`{table['source']}`",
                            table["page"],
                            table["table_index"],
                            table["header_mode"],
                            f"{table['row_count']} x {table['column_count']}",
                            flags,
                            " ".join(table["warnings"]) or "-",
                        )
                    )
                    + " |"
                )
            lines.append("")
        if report["table_results"]["table_extraction_warnings"]:
            lines += ["All table extraction warnings:", ""]
            for warning in report["table_results"]["table_extraction_warnings"]:
                lines.append(
                    f"- `{warning['source']}` page {warning['page']}, table {warning['table_index']}: {warning['warning']}"
                )
            lines.append("")
    else:
        lines += [
            "No tables were extracted, and no table extraction warnings were raised."
            if report["summary"]["tables_found"] == 0
            else "Tables were extracted without warnings.",
            "",
        ]

    lines += ["## Scanned, empty and suspicious pages", ""]
    lines.append(
        f"- Scanned-page candidates: {_join_pages([p for item in report['scanned_page_candidates'] for p in item['pages']])}"
        if not report["scanned_page_candidates"]
        else "- Scanned-page candidates:"
    )
    for item in report["scanned_page_candidates"]:
        lines.append(f"  - `{item['source']}`: pages {_join_pages(item['pages'])}")
    if report["empty_pages"]:
        lines.append("- Empty pages:")
        for item in report["empty_pages"]:
            lines.append(f"  - `{item['source']}`: pages {_join_pages(item['pages'])}")
    else:
        lines.append("- Empty pages: none")
    if report["near_empty_pages"]:
        lines.append("- Near-empty pages:")
        for item in report["near_empty_pages"]:
            lines.append(f"  - `{item['source']}`: pages {_join_pages(item['pages'])}")
    else:
        lines.append("- Near-empty pages: none")
    if report["suspicious_pages"]:
        lines.append("- Suspicious pages (empty, scanned, near-empty, table or extraction issues):")
        for item in report["suspicious_pages"]:
            lines.append(f"  - `{item['source']}`: pages {_join_pages(item['pages'])}")
    else:
        lines.append("- Suspicious pages: none")
    if report["scanned_document_warnings"]:
        lines += ["", "Scanned-page warnings:", ""]
        for warning in report["scanned_document_warnings"]:
            lines.append(
                f"- `{warning['source']}` page {warning['page']}: {warning['reason']}. OCR was not performed."
            )
    lines.append("")

    lines += ["## Extraction errors", ""]
    if report["extraction_errors"]:
        for error in report["extraction_errors"]:
            lines.append(f"- `{error['source']}`: {error['error']}")
    else:
        lines.append("No extraction errors were recorded.")
    lines.append("")

    lines += ["## Possible duplicate content (flagged, not removed)", ""]
    if report["duplicate_findings"]:
        for finding in report["duplicate_findings"]:
            lines.append(
                f"- `{finding['source']}` page {finding['page']} "
                f"[{finding['kind']}]: {finding['detail']}"
            )
    else:
        lines.append("No possible duplicate content was detected.")
    lines.append("")

    lines += ["## Broken-word candidates (flagged, text unchanged)", ""]
    if report["broken_word_candidates"]:
        for candidate in report["broken_word_candidates"]:
            lines.append(
                f"- `{candidate['source']}` page {candidate['page']}, line {candidate['line_number']}: "
                f"...{candidate['line_ending']} | {candidate['next_line_start']}..."
            )
    else:
        lines.append("No possible broken words were detected.")
    lines.append("")

    lines += ["## Manual review recommendations", ""]
    for index, recommendation in enumerate(report["manual_review_recommendations"], start=1):
        lines.append(f"{index}. {recommendation}")
    lines.append("")

    lines += ["## Notes", ""]
    lines += [f"- {note}" for note in report["notes"]]
    lines.append("")

    lines += ["## Reproduce", "", "```powershell", "cd backend", "python -m app.scripts.inspect_documents", "```", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point used by the CLI and tests
# ---------------------------------------------------------------------------


def run_inspection(
    data_dir: str | Path,
    reports_dir: str | Path,
    *,
    loader: PdfDocumentLoader | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Run the full inspection and write reports and previews.

    Returns the JSON-serialisable report dict (including artifact names).
    """

    data_dir = Path(data_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    inspections = inspect_documents(data_dir, loader=loader)
    write_previews(inspections, reports_dir)
    report = build_report(
        inspections,
        data_dir=data_dir,
        reports_dir=reports_dir,
        generated_at=generated_at,
    )

    json_path = reports_dir / REPORT_JSON_NAME
    markdown_path = reports_dir / REPORT_MARKDOWN_NAME
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    markdown_path.write_text(
        render_markdown_report(report), encoding="utf-8", newline="\n"
    )
    return report
