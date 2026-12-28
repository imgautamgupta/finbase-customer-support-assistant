"""Phase 2 document ingestion services: PDF loading, preprocessing, inspection.

Retrieval, embeddings, chunking and chat services are intentionally not part of
this package yet; they belong to later phases.
"""

from app.services.document_inspector import (
    DocumentInspection,
    build_report,
    inspect_documents,
    render_markdown_report,
    run_inspection,
    write_previews,
)
from app.services.document_loader import PdfDocumentLoader, load_pdf_document
from app.services.metadata import (
    EXPECTED_DOCUMENTS,
    EXPECTED_DOCUMENT_COUNT,
    extract_policy_reference,
    get_category_for_source,
    get_expected_document,
)
from app.services.preprocessing import (
    assign_sections,
    clean_page_text,
    detect_broken_words,
    detect_duplicate_content,
    detect_headings,
    preprocess_records,
    render_table_text,
)

__all__ = [
    "EXPECTED_DOCUMENTS",
    "EXPECTED_DOCUMENT_COUNT",
    "DocumentInspection",
    "PdfDocumentLoader",
    "assign_sections",
    "build_report",
    "clean_page_text",
    "detect_broken_words",
    "detect_duplicate_content",
    "detect_headings",
    "extract_policy_reference",
    "get_category_for_source",
    "get_expected_document",
    "inspect_documents",
    "load_pdf_document",
    "preprocess_records",
    "render_markdown_report",
    "render_table_text",
    "run_inspection",
    "write_previews",
]
