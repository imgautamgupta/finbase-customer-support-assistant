"""Inspect FinBase knowledge-base PDFs and write Phase 2 ingestion reports.

Usage (from ``backend/``)::

    python -m app.scripts.inspect_documents
    python -m app.scripts.inspect_documents --data-dir data --reports-dir reports
    python -m app.scripts.inspect_documents --strict

Outputs:
    reports/ingestion_report.json
    reports/ingestion_report.md
    reports/previews/<name>.preview.txt   (one per PDF found in the data directory)

Only PDF extraction and preprocessing are performed. Missing expected PDFs are
reported as missing; no synthetic content is generated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.document_inspector import run_inspection  # noqa: E402
from app.services.metadata import EXPECTED_DOCUMENT_COUNT  # noqa: E402

DEFAULT_DATA_DIR = _BACKEND_DIR / "data"
DEFAULT_REPORTS_DIR = _BACKEND_DIR / "reports"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.scripts.inspect_documents",
        description=(
            "Inspect FinBase policy PDFs in the data directory, write JSON/Markdown "
            "ingestion reports and per-PDF text previews."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=f"Directory containing the PDFs (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help=f"Directory for reports and previews (default: {DEFAULT_REPORTS_DIR}).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Exit with status 1 if any expected PDF is missing, any found PDF could not "
            "be processed, or any extraction error was recorded."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir).resolve()
    reports_dir = Path(args.reports_dir).resolve()

    report = run_inspection(data_dir, reports_dir)
    summary = report["summary"]

    print("FinBase PDF ingestion inspection (Phase 2)")
    print(f"Data directory:    {data_dir}")
    print(f"Reports directory: {reports_dir}")
    print(
        "Documents: "
        f"expected={EXPECTED_DOCUMENT_COUNT} "
        f"found={summary['found_documents']} "
        f"processed={summary['successfully_processed_documents']} "
        f"clean={summary['cleanly_processed_documents']} "
        f"missing={summary['missing_documents_count']} "
        f"extra={summary['unexpected_pdfs_count']}"
    )
    if report["missing_documents"]:
        names = ", ".join(item["source"] for item in report["missing_documents"])
        print(f"Missing expected PDFs: {names}")
    if not data_dir.is_dir():
        print(f"NOTE: data directory does not exist: {data_dir}")
    print(
        "Extraction: "
        f"pages={summary['total_pages']} "
        f"pages_with_text={summary['pages_with_extracted_text']} "
        f"records={summary['total_document_records']} "
        f"extracted_chars={summary['total_extracted_chars']} "
        f"tables_found={summary['tables_found']} "
        f"tables_extracted={summary['tables_extracted']} "
        f"tables_needing_review={summary['tables_needing_manual_review']}"
    )
    print(
        "Warnings: "
        f"empty_pages={summary['empty_pages_count']} "
        f"near_empty_pages={summary['near_empty_pages_count']} "
        f"scanned_candidates={summary['scanned_page_candidates_count']} "
        f"suspicious_pages={summary['suspicious_pages_count']} "
        f"table_warnings={summary['table_extraction_warnings_count']} "
        f"extraction_errors={summary['extraction_errors_count']} "
        f"duplicate_findings={summary['duplicate_findings_count']} "
        f"broken_word_candidates={summary['broken_word_candidates_count']}"
    )
    for recommendation in report["manual_review_recommendations"]:
        print(f"Manual review: {recommendation}")
    print(f"JSON report:  {reports_dir / 'ingestion_report.json'}")
    print(f"Markdown:     {reports_dir / 'ingestion_report.md'}")
    print(f"Previews:     {reports_dir / 'previews'}")

    if args.strict:
        failed = [
            document["source"]
            for document in report["documents"]
            if document["expected"]
            and (not document["found"] or not document["processed_ok"])
        ]
        if failed:
            print(f"Strict mode: incomplete ingestion for {', '.join(failed)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
