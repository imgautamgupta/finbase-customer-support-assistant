"""Validate the supplied FinBase dataset before Phase 3 chunking/embeddings.

Usage (from ``backend/``)::

    python -m app.scripts.validate_dataset --data-dir ..\\pdfs
    python -m app.scripts.validate_dataset --data-dir ..\\pdfs --reports-dir reports

Outputs (under the reports directory, default ``backend/reports``):
    dataset_validation.json
    dataset_validation.md
    validation_previews/<name>.preview.txt

Exit codes:
    0 - PASS or PASS WITH WARNINGS (Phase 3 may proceed)
    1 - FAIL (missing, unreadable, empty, mis-mapped or seriously damaged PDF)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.dataset_validator import (  # noqa: E402
    FAIL,
    PASS_WITH_WARNINGS,
    run_validation,
)

DEFAULT_DATA_DIR = _BACKEND_DIR / "data"
DEFAULT_REPORTS_DIR = _BACKEND_DIR / "reports"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.scripts.validate_dataset",
        description=(
            "Part A dataset validation: check the six expected FinBase PDFs for "
            "presence, readability, text/tables, topic evidence and source limitations. "
            "Writes JSON/Markdown reports and short previews."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=(
            "Directory containing sample_1.pdf .. sample_6.pdf "
            f"(default: {DEFAULT_DATA_DIR}; the supplied PDFs are in ../pdfs)."
        ),
    )
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help=f"Directory for validation reports and previews (default: {DEFAULT_REPORTS_DIR}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data_dir).resolve()
    reports_dir = Path(args.reports_dir).resolve()

    report = run_validation(data_dir, reports_dir)
    if hasattr(sys.stdout, "reconfigure"):
        # Report text may contain non-ASCII extracted glyphs; never crash the
        # CLI while printing a validation warning on a legacy Windows console.
        sys.stdout.reconfigure(errors="replace")
    summary = report["summary"]

    print("FinBase dataset validation (Part A)")
    print(f"Data directory:    {data_dir}")
    print(f"Reports directory: {reports_dir}")
    print(f"Overall status:    {report['overall_status']}")
    print(
        "Documents: "
        f"expected={summary['expected_documents']} found={summary['found_documents']} "
        f"openable={summary['openable_documents']} passing={summary['documents_passing']} "
        f"warnings={summary['documents_with_warnings']} failing={summary['documents_failing']} "
        f"mis_mapped={summary['mis_mapped_documents']}"
    )
    print(
        "Content: "
        f"pages={summary['total_pages']} pages_with_text={summary['pages_with_extracted_text']} "
        f"extracted_chars={summary['total_extracted_chars']} "
        f"tables={summary['tables_found']} tables_needing_review={summary['tables_needing_manual_review']}"
    )
    print(
        "Source warnings: "
        f"currency_encoding_docs={summary['documents_with_currency_encoding_defect']} "
        f"I_before_digit_amounts={summary['ascii_I_before_digit_count']} "
        f"truncated_amount_docs={summary['documents_with_truncated_amounts']}"
    )
    for document in report["documents"]:
        print(
            f"  {document['source']}: {document['status'].upper()} | "
            f"content_category={document['detected_category']} | pages={document['page_count']} | "
            f"chars={document['extracted_chars']} | tables={document['tables_extracted']}/"
            f"{document['tables_found']} (review {document['tables_needing_manual_review']}) | "
            f"topics={document['topic_checks_passed']}/{document['topic_checks_total']}"
        )
        for issue in document["issues"]:
            if issue in document["warnings"]:
                print(f"    warning: {issue}")
            else:
                print(f"    FAIL: {issue}")
    print(f"Phase 3 may proceed: {'yes' if report['phase_3_may_proceed'] else 'NO'}")
    print(f"JSON report:  {reports_dir / 'dataset_validation.json'}")
    print(f"Markdown:     {reports_dir / 'dataset_validation.md'}")
    print(f"Previews:     {reports_dir / 'validation_previews'}")
    return 0 if report["overall_status"] != FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
