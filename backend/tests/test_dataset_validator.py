"""Tests for Part A dataset validation (synthetic, no real PDFs required)."""

from __future__ import annotations

from pathlib import Path

from app.schemas.document_schema import DocumentLoadResult, DocumentRecord
from app.services.dataset_validator import (
    FAIL,
    PASS_WITH_WARNINGS,
    build_validation_report,
    classify_content,
    render_validation_markdown,
    validate_document,
)
from app.services.document_inspector import DocumentInspection


def _inspection(
    source: str,
    *,
    found: bool = True,
    records: list[DocumentRecord] | None = None,
    title: str | None = "Fixed Deposits & Wealth Products",
    category: str | None = "fixed_deposits_wealth",
) -> DocumentInspection:
    records = records or []
    status = "processed" if found else "not_found"
    result = DocumentLoadResult(
        source=source,
        status=status,  # type: ignore[arg-type]
        category=category,  # type: ignore[arg-type]
        page_count=len(records),
        pages_with_text=sum(1 for record in records if (record.text or "").strip()),
        records=records,
        error=None if found else "Expected PDF not found",
    )
    return DocumentInspection(
        source=source,
        title=title,
        category=category,
        expected=True,
        found=found,
        result=result,
        records=records,
    )


def _fixed_deposit_record() -> DocumentRecord:
    text = (
        "FinBase Fixed Deposits & Wealth Products\n\n"
        "Fixed deposit interest rate is 7.25% p.a. with a minimum deposit of I1,00,000.\n"
        "Senior citizen rates apply. Premature withdrawal penalty applies.\n"
        "Mutual fund SIP and digital gold are wealth products."
    )
    table = {
        "index": 0,
        "headers": [],
        "rows": [["I1,00,000", "Minimum deposit"]],
        "header_mode": "none",
        "column_count": 2,
        "extraction_failed": False,
        "needs_manual_review": True,
        "warnings": ["Column headings could not be reliably identified."],
    }
    return DocumentRecord(
        text=text,
        source="sample_1.pdf",
        page=1,
        category="fixed_deposits_wealth",  # type: ignore[arg-type]
        extraction_type="text",
        policy_reference="FB-POL-FDW-2026-V3",
        metadata={"tables": [table]},
    )


def test_classify_content_uses_text_not_filename() -> None:
    record = DocumentRecord(
        text=(
            "FinBase Fixed Deposits & Wealth Products\n"
            "Fixed deposit interest rate 7.25% p.a. Minimum deposit I1,000.\n"
            "Senior citizen rates, premature withdrawal penalty, mutual fund and digital gold."
        ),
        source="sample_3.pdf",  # deliberately misleading filename
        page=1,
        category="credit_cards",  # type: ignore[arg-type]
        extraction_type="text",
    )
    classification = classify_content([record])
    assert classification["detected_category"] == "fixed_deposits_wealth"
    assert classification["detected_title"] == "FinBase Fixed Deposits & Wealth Products"


def test_missing_expected_pdf_fails_validation(tmp_path: Path) -> None:
    inspection = _inspection("sample_1.pdf", found=False)
    document = validate_document(inspection, data_dir=tmp_path)
    assert document["status"] == "fail"
    assert any("missing" in issue.lower() for issue in document["issues"])

    report = build_validation_report(
        [inspection],
        data_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        generated_at="2026-01-01T00:00:00+00:00",
    )
    assert report["overall_status"] == FAIL
    assert report["phase_3_may_proceed"] is False
    assert report["summary"]["missing_documents"] == ["sample_1.pdf"]
    assert "Overall status: **FAIL**" in render_validation_markdown(report)


def test_usable_document_with_source_warnings_is_pass_with_warnings(tmp_path: Path) -> None:
    (tmp_path / "sample_1.pdf").write_bytes(b"%PDF-1.4\n% synthetic placeholder\n")
    inspection = _inspection("sample_1.pdf", records=[_fixed_deposit_record()])

    document = validate_document(inspection, data_dir=tmp_path)

    assert document["status"] == "warning"
    assert document["category_match"] is True
    assert document["topic_checks_passed"] == document["topic_checks_total"] == 5
    assert document["currency_encoding"]["rupee_sign_u20b9_count"] == 0
    assert document["currency_encoding"]["ascii_I_before_digit_count"] >= 1
    assert document["currency_encoding"]["defect_detected"] is True
    assert document["tables_needing_manual_review"] == 1
    assert any("Currency glyph encoding defect" in warning for warning in document["warnings"])
    assert any("manual review" in warning for warning in document["warnings"])

    report = build_validation_report(
        [inspection],
        data_dir=tmp_path,
        reports_dir=tmp_path / "reports",
        generated_at="2026-01-01T00:00:00+00:00",
    )
    assert report["overall_status"] == PASS_WITH_WARNINGS
    assert report["phase_3_may_proceed"] is True
    impacts = {item["warning"]: item for item in report["impact_on_phase_3"]}
    assert all(item["blocks_phase_3"] is False for item in impacts.values())
    assert any("Currency glyph" in warning for warning in impacts)
    markdown = render_validation_markdown(report)
    assert "PASS WITH WARNINGS" in markdown
    assert "Currency glyph encoding defect" in markdown


def test_page_without_extractable_text_fails_validation(tmp_path: Path) -> None:
    (tmp_path / "sample_1.pdf").write_bytes(b"%PDF-1.4\n")
    empty_record = DocumentRecord(
        text="   \n\n ",
        source="sample_1.pdf",
        page=1,
        category="fixed_deposits_wealth",  # type: ignore[arg-type]
        extraction_type="empty",
    )
    inspection = _inspection("sample_1.pdf", records=[empty_record])

    document = validate_document(inspection, data_dir=tmp_path)

    assert document["status"] == "fail"
    assert any("no extractable text" in issue.lower() for issue in document["issues"])
