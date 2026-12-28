"""Tests for the Phase 2 PyMuPDF document loader.

All PDFs used here are tiny synthetic fixtures built in pytest's ``tmp_path``.
They never touch ``backend/data`` and do not represent FinBase policy content.
"""

from __future__ import annotations

from json import loads as json_loads
from pathlib import Path

import pymupdf
import pytest

from app.services.document_loader import PdfDocumentLoader, load_pdf_document
from app.services.preprocessing import preprocess_records

ROW_HEIGHT = 26


# ---------------------------------------------------------------------------
# Synthetic PDF helpers (test-only)
# ---------------------------------------------------------------------------


def _new_document() -> pymupdf.Document:
    return pymupdf.open()


def _save(document: pymupdf.Document, path: Path) -> Path:
    document.save(str(path))
    document.close()
    return path


def _add_text_page(document: pymupdf.Document, lines: list[str], heading: str | None = None) -> pymupdf.Page:
    page = document.new_page()
    y = 60.0
    if heading:
        page.insert_text((50, y), heading, fontsize=15, fontname="hebo")
        y += 28.0
    for line in lines:
        page.insert_text((50, y), line, fontsize=11, fontname="helv")
        y += 20.0
    return page


def _add_grid_table(
    page: pymupdf.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    rows: list[list[str]],
    row_height: float = ROW_HEIGHT,
    fontsize: float = 9,
    pad: float = 4,
) -> None:
    xs = [x0]
    for width in col_widths:
        xs.append(xs[-1] + width)
    ys = [y0 + index * row_height for index in range(len(rows) + 1)]
    for x in xs:
        page.draw_line(pymupdf.Point(x, ys[0]), pymupdf.Point(x, ys[-1]))
    for y in ys:
        page.draw_line(pymupdf.Point(xs[0], y), pymupdf.Point(xs[-1], y))
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            rect = pymupdf.Rect(
                xs[column_index] + pad,
                ys[row_index] + 2,
                xs[column_index + 1] - pad,
                ys[row_index + 1] - 2,
            )
            page.insert_textbox(rect, value, fontsize=fontsize, fontname="helv")


def _add_image_only_page(document: pymupdf.Document) -> pymupdf.Page:
    page = document.new_page()
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 240, 320), False)
    pixmap.set_rect(pixmap.irect, (235, 240, 250))
    page.insert_image(pymupdf.Rect(50, 50, 545, 750), pixmap=pixmap)
    return page


def _text_pdf(path: Path, pages: list[tuple[str | None, list[str]]]) -> Path:
    document = _new_document()
    for heading, lines in pages:
        _add_text_page(document, lines, heading)
    return _save(document, path)


# ---------------------------------------------------------------------------
# Valid extraction / metadata preservation
# ---------------------------------------------------------------------------


def test_valid_pdf_extraction_preserves_pages_and_filename(tmp_path: Path) -> None:
    pdf_path = _text_pdf(
        tmp_path / "sample_3.pdf",
        [
            ("Credit Card Basics", ["A credit card statement lists every transaction."]),
            (None, ["Interest is charged on unpaid balances."]),
            (None, ["Late payment fees may apply as per the fee schedule."]),
        ],
    )

    result = load_pdf_document(pdf_path)

    assert result.status == "processed"
    assert result.error is None
    assert result.processed_ok is True
    assert result.page_count == 3
    assert result.pages_with_text == 3
    assert result.empty_pages == []
    assert result.scanned_page_candidates == []
    assert result.extraction_errors == []
    assert result.category == "credit_cards"
    assert result.source == "sample_3.pdf"

    assert [record.page for record in result.records] == [1, 2, 3]
    assert {record.source for record in result.records} == {"sample_3.pdf"}
    assert {record.category for record in result.records} == {"credit_cards"}
    assert "statement lists every transaction" in result.records[0].text
    assert "unpaid balances" in result.records[1].text
    assert "Late payment fees" in result.records[2].text
    assert all(record.extraction_type == "text" for record in result.records)


def test_page_numbers_match_original_page_order(tmp_path: Path) -> None:
    pdf_path = _text_pdf(
        tmp_path / "sample_2.pdf",
        [
            ("Refunds", ["Marker P1 refunds are credited to the original payment method."]),
            ("Chargebacks", ["Marker P2 chargebacks require a written request."]),
            ("Disputes", ["Marker P3 disputes are reviewed within seven working days."]),
            ("Settlements", ["Marker P4 settlements follow the T+1 cycle."]),
        ],
    )

    result = PdfDocumentLoader().load(pdf_path)

    markers = {record.page: record.text for record in result.records}
    assert set(markers) == {1, 2, 3, 4}
    for page_number in (1, 2, 3, 4):
        assert f"Marker P{page_number}" in markers[page_number]
    assert result.page_count == 4


@pytest.mark.parametrize(
    ("filename", "expected_category"),
    [
        ("sample_1.pdf", "fixed_deposits_wealth"),
        ("sample_2.pdf", "payments_upi"),
        ("sample_3.pdf", "credit_cards"),
        ("sample_4.pdf", "savings_banking"),
        ("sample_5.pdf", "personal_loans"),
        ("sample_6.pdf", "kyc_security"),
    ],
)
def test_category_mapping_for_expected_filenames(
    tmp_path: Path, filename: str, expected_category: str
) -> None:
    pdf_path = _text_pdf(
        tmp_path / filename,
        [(None, ["Synthetic fixture line for category mapping."])],
    )

    result = PdfDocumentLoader().load(pdf_path)

    assert result.category == expected_category
    assert [record.category for record in result.records] == [expected_category]


def test_unknown_filename_has_no_category(tmp_path: Path) -> None:
    pdf_path = _text_pdf(tmp_path / "other_document.pdf", [(None, ["Some text."])])

    result = PdfDocumentLoader().load(pdf_path)

    assert result.category is None
    assert result.records[0].category is None
    assert result.status == "processed"


def test_source_filename_is_kept_exactly_as_provided(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "folder"
    nested.mkdir(parents=True, exist_ok=True)
    pdf_path = _text_pdf(nested / "sample_1.pdf", [(None, ["Text."])])

    result = PdfDocumentLoader().load(str(pdf_path))

    assert result.source == "sample_1.pdf"
    assert result.records[0].source == "sample_1.pdf"


# ---------------------------------------------------------------------------
# Empty / near-empty / scanned pages
# ---------------------------------------------------------------------------


def test_empty_and_near_empty_pages_are_detected(tmp_path: Path) -> None:
    document = _new_document()
    _add_text_page(document, ["This page contains normal text content."])
    document.new_page()  # fully empty page
    _add_text_page(document, ["Page 3"])  # near-empty: far fewer than 20 characters
    pdf_path = _save(document, tmp_path / "sample_4.pdf")

    result = PdfDocumentLoader().load(pdf_path)

    assert result.page_count == 3
    assert result.empty_pages == [2]
    assert result.near_empty_pages == [3]
    assert result.scanned_page_candidates == []
    assert result.suspicious_pages == [2, 3]

    empty_record = result.records[1]
    assert empty_record.page == 2
    assert empty_record.extraction_type == "empty"
    assert "empty_page" in empty_record.metadata["flags"]
    assert empty_record.text == ""

    near_empty_record = result.records[2]
    assert near_empty_record.page == 3
    assert "near_empty_page" in near_empty_record.metadata["flags"]
    assert near_empty_record.text.strip() == "Page 3"

    processed = preprocess_records(result.records)
    assert processed[1].extraction_type == "empty"
    assert "empty_page" in processed[1].metadata["flags"]
    assert processed[2].extraction_type == "text"


def test_image_only_page_is_flagged_as_scanned_candidate(tmp_path: Path) -> None:
    document = _new_document()
    _add_image_only_page(document)
    _add_text_page(document, ["A text page follows the scanned page."])
    pdf_path = _save(document, tmp_path / "sample_6.pdf")

    result = PdfDocumentLoader().load(pdf_path)

    assert result.status == "processed"
    assert result.page_count == 2
    assert result.scanned_page_candidates == [1]
    assert result.empty_pages == []
    assert result.pages_with_text == 1
    assert result.suspicious_pages == [1]

    scanned_record = result.records[0]
    assert scanned_record.extraction_type == "scanned"
    assert scanned_record.metadata["is_scanned_candidate"] is True
    assert scanned_record.metadata["image_count"] >= 1
    assert "scanned_page_candidate" in scanned_record.metadata["flags"]
    assert "OCR" in (scanned_record.metadata.get("scan_reason") or "")
    assert any("scanned" in warning.lower() for warning in result.warnings)

    processed = preprocess_records(result.records)
    assert processed[0].extraction_type == "scanned"


# ---------------------------------------------------------------------------
# Invalid / inaccessible PDF handling
# ---------------------------------------------------------------------------


def test_missing_file_is_reported_without_raising(tmp_path: Path) -> None:
    result = PdfDocumentLoader().load(tmp_path / "sample_5.pdf")

    assert result.status == "not_found"
    assert result.source == "sample_5.pdf"
    assert result.category == "personal_loans"
    assert result.page_count == 0
    assert result.records == []
    assert result.error
    assert result.processed_ok is False


def test_corrupt_and_zero_byte_pdfs_are_reported_without_raising(tmp_path: Path) -> None:
    garbage = tmp_path / "sample_1.pdf"
    garbage.write_bytes(b"this is definitely not a pdf file")
    empty = tmp_path / "sample_2.pdf"
    empty.write_bytes(b"")

    garbage_result = PdfDocumentLoader().load(garbage)
    empty_result = PdfDocumentLoader().load(empty)

    assert garbage_result.status == "invalid_pdf"
    assert garbage_result.records == []
    assert garbage_result.page_count == 0
    assert garbage_result.error
    assert garbage_result.processed_ok is False

    assert empty_result.status == "invalid_pdf"
    assert empty_result.records == []
    assert empty_result.error


def test_non_pdf_file_with_pdf_name_is_reported_as_invalid(tmp_path: Path) -> None:
    fake_png = tmp_path / "sample_3.pdf"
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pixmap.set_rect(pixmap.irect, (10, 20, 30))
    fake_png.write_bytes(pixmap.tobytes("png"))

    result = PdfDocumentLoader().load(fake_png)

    assert result.status == "invalid_pdf"
    assert result.records == []


def test_encrypted_pdf_is_reported_as_encrypted(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample_6.pdf"
    document = _new_document()
    _add_text_page(document, ["Confidential synthetic content."])
    document.save(
        str(pdf_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
    )
    document.close()

    result = PdfDocumentLoader().load(pdf_path)

    assert result.status == "encrypted"
    assert result.records == []
    assert "password" in (result.error or "").lower()
    assert result.processed_ok is False


def test_directory_path_is_reported_as_unreadable(tmp_path: Path) -> None:
    result = PdfDocumentLoader().load(tmp_path)

    assert result.status == "unreadable"
    assert result.records == []
    assert result.error


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _add_fee_table_page(document: pymupdf.Document) -> None:
    page = document.new_page()
    page.insert_text((50, 60), "Credit card fee schedule", fontsize=14, fontname="hebo")
    _add_grid_table(
        page,
        50,
        85,
        [160, 90, 90, 100],
        [
            ["Product", "Joining Fee", "Annual Fee", "Cashback"],
            ["FinBase Neo Card", "499", "1,999", "5%"],
            ["FinBase Platinum Card", "999", "2,999", "3%"],
        ],
    )


def _add_key_value_table_page(document: pymupdf.Document) -> None:
    page = document.new_page()
    page.insert_text((50, 60), "Card fee summary", fontsize=14, fontname="hebo")
    _add_grid_table(
        page,
        50,
        90,
        [170, 220],
        [
            ["Product", "FinBase Neo Card"],
            ["Joining Fee", "499"],
            ["Annual Fee", "1,999"],
            ["Cashback", "5%"],
        ],
    )


def test_header_table_is_detected_and_rendered_as_heading_value_text(tmp_path: Path) -> None:
    document = _new_document()
    _add_fee_table_page(document)
    pdf_path = _save(document, tmp_path / "sample_3.pdf")

    result = PdfDocumentLoader().load(pdf_path)

    assert result.status == "processed"
    assert result.tables_found == 1
    assert result.tables_extracted == 1
    assert result.pages_with_tables == 1
    record = result.records[0]
    assert record.extraction_type == "text_and_tables"
    tables = record.metadata["tables"]
    assert len(tables) == 1
    table = tables[0]
    assert table["header_mode"] == "detected"
    assert table["headers"] == ["Product", "Joining Fee", "Annual Fee", "Cashback"]
    assert table["rows"] == [
        ["FinBase Neo Card", "499", "1,999", "5%"],
        ["FinBase Platinum Card", "999", "2,999", "3%"],
    ]
    assert table["needs_manual_review"] is False
    assert table["extraction_failed"] is False

    processed = preprocess_records(result.records)
    text = processed[0].text
    assert processed[0].extraction_type == "text_and_tables"
    assert "Product: FinBase Neo Card" in text
    assert "Joining Fee: 499" in text
    assert "Annual Fee: 1,999" in text
    assert "Cashback: 5%" in text
    assert "Product: FinBase Platinum Card" in text
    # Table-region text is replaced by one structured rendering, not duplicated.
    assert text.count("FinBase Neo Card") == 1
    assert processed[0].metadata["char_count"] == len(text)


def test_key_value_table_is_rendered_as_pairs(tmp_path: Path) -> None:
    document = _new_document()
    _add_key_value_table_page(document)
    pdf_path = _save(document, tmp_path / "sample_3.pdf")

    result = PdfDocumentLoader().load(pdf_path)

    tables = result.records[0].metadata["tables"]
    assert len(tables) == 1
    table = tables[0]
    assert table["header_mode"] == "key_value"
    assert table["rows"] == [
        ["Product", "FinBase Neo Card"],
        ["Joining Fee", "499"],
        ["Annual Fee", "1,999"],
        ["Cashback", "5%"],
    ]
    # A two-column layout whose first row could also be a header is flagged.
    assert table["needs_manual_review"] is True
    assert any("label/value" in warning for warning in table["warnings"])

    processed = preprocess_records(result.records)
    text = processed[0].text
    assert "Product: FinBase Neo Card" in text
    assert "Joining Fee: 499" in text
    assert "Annual Fee: 1,999" in text
    assert "Cashback: 5%" in text


def test_ambiguous_text_only_table_is_flagged_and_never_discarded(tmp_path: Path) -> None:
    document = _new_document()
    page = document.new_page()
    page.insert_text((50, 60), "Plan comparison", fontsize=14, fontname="hebo")
    _add_grid_table(
        page,
        50,
        85,
        [180, 150, 150],
        [
            ["Feature", "Basic Plan", "Premium Plan"],
            ["UPI transfers", "Included", "Included"],
            ["Rewards", "One percent", "Two percent"],
        ],
    )
    pdf_path = _save(document, tmp_path / "sample_2.pdf")

    result = PdfDocumentLoader().load(pdf_path)

    table = result.records[0].metadata["tables"][0]
    assert table["header_mode"] == "none"
    assert table["needs_manual_review"] is True
    assert table["extraction_failed"] is False
    assert any("Column N" in warning for warning in table["warnings"])
    assert len(table["rows"]) == 3  # every extracted row is retained
    assert 1 in result.suspicious_pages
    assert "table_needs_manual_review" in result.records[0].metadata["flags"]

    processed = preprocess_records(result.records)
    text = processed[0].text
    assert "[Table 1]" in text
    assert "Column 1: Feature" in text
    assert "Column 2: Basic Plan" in text
    assert "Column 3: Premium Plan" in text
    assert "Column 2: One percent" in text
    assert "Column 3: Two percent" in text
    assert processed[0].metadata["tables_needing_manual_review"] == 1
    assert "table_needs_manual_review" in processed[0].metadata["flags"]


def test_table_detection_failure_is_recorded_and_page_text_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: pymupdf.Page, *args: object, **kwargs: object) -> None:
        raise RuntimeError("simulated table finder failure")

    monkeypatch.setattr(pymupdf.Page, "find_tables", boom)
    pdf_path = _text_pdf(
        tmp_path / "sample_1.pdf",
        [(None, ["Fixed deposit rates are published monthly.", "Rates are subject to change."])],
    )

    result = PdfDocumentLoader().load(pdf_path)

    assert result.status == "processed"
    assert result.processed_ok is False
    assert result.records[0].text.startswith("Fixed deposit rates")
    record = result.records[0]
    assert "table_detection_failed" in record.metadata["flags"]
    assert "table_detection_error" in record.metadata
    assert "simulated table finder failure" in record.metadata["table_detection_error"]
    assert any("table detection failed" in error for error in result.extraction_errors)
    assert 1 in result.suspicious_pages
    assert result.tables_found == 0


# ---------------------------------------------------------------------------
# Inspection pipeline and CLI (end-to-end with temporary data directories)
# ---------------------------------------------------------------------------


def _inspection_corpus(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    document = _new_document()
    _add_text_page(
        document,
        [
            "Section 1: Fixed Deposit Overview",
            "A fixed deposit locks funds for the selected tenure.",
        ],
        heading=None,
    )
    _add_fee_table_page(document)
    _save(document, data_dir / "sample_1.pdf")

    document = _new_document()
    _add_image_only_page(document)
    _add_text_page(document, ["Payments are settled on the next working day."])
    _save(document, data_dir / "sample_2.pdf")


def test_inspection_report_missing_documents_previews_and_recommendations(tmp_path: Path) -> None:
    from app.services.document_inspector import run_inspection

    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    _inspection_corpus(data_dir)

    report = run_inspection(
        data_dir, reports_dir, generated_at="2026-01-02T03:04:05+00:00"
    )

    summary = report["summary"]
    assert summary["expected_documents"] == 6
    assert summary["found_documents"] == 2
    assert summary["successfully_processed_documents"] == 2
    assert summary["missing_documents_count"] == 4
    assert [item["source"] for item in report["missing_documents"]] == [
        "sample_3.pdf",
        "sample_4.pdf",
        "sample_5.pdf",
        "sample_6.pdf",
    ]
    assert summary["total_pages"] == 4
    assert summary["total_document_records"] == 4
    assert summary["scanned_page_candidates_count"] == 1
    assert summary["extraction_errors_count"] == 0
    assert summary["tables_found"] == 1
    assert summary["tables_extracted"] == 1

    by_source = {document["source"]: document for document in report["documents"]}
    assert by_source["sample_1.pdf"]["category"] == "fixed_deposits_wealth"
    assert by_source["sample_1.pdf"]["pages_with_extracted_text"] == 2
    assert by_source["sample_1.pdf"]["tables_found"] == 1
    assert by_source["sample_2.pdf"]["category"] == "payments_upi"
    assert by_source["sample_2.pdf"]["scanned_page_candidates"] == [1]
    assert by_source["sample_3.pdf"]["found"] is False
    assert by_source["sample_3.pdf"]["preview_file"] is None

    # Files are written and parseable.
    json_path = reports_dir / "ingestion_report.json"
    markdown_path = reports_dir / "ingestion_report.md"
    assert json_path.is_file()
    assert markdown_path.is_file()
    parsed = json_loads(json_path.read_text(encoding="utf-8"))
    assert parsed["summary"]["missing_documents_count"] == 4
    assert parsed["generated_at"] == "2026-01-02T03:04:05+00:00"

    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# FinBase PDF Ingestion Report (Phase 2)" in markdown
    assert "| Expected documents | 6 |" in markdown
    assert "| Missing documents | 4 |" in markdown
    assert "sample_6.pdf" in markdown
    assert "## Manual review recommendations" in markdown
    assert "no chunking, embeddings, vector store or LLM" in markdown

    previews_dir = reports_dir / "previews"
    preview_files = sorted(path.name for path in previews_dir.glob("*.txt"))
    assert preview_files == ["sample_1.preview.txt", "sample_2.preview.txt"]
    preview_one = (previews_dir / "sample_1.preview.txt").read_text(encoding="utf-8")
    assert "Source: sample_1.pdf" in preview_one
    assert "Category: fixed_deposits_wealth" in preview_one
    assert "Page 1" in preview_one
    assert "Annual Fee: 1,999" in preview_one
    preview_two = (previews_dir / "sample_2.preview.txt").read_text(encoding="utf-8")
    assert "Extraction type: scanned" in preview_two
    assert "Scanned-page candidates" in markdown

    recommendations = "\n".join(report["manual_review_recommendations"])
    assert "sample_3.pdf" in recommendations
    assert "OCR was not performed" in recommendations
    assert "compare them with the original PDFs" in recommendations


def test_inspection_flags_cross_document_duplicates_without_merging(tmp_path: Path) -> None:
    from app.services.document_inspector import run_inspection

    shared = (
        "Fixed deposits earn interest at the published rate. "
        "Premature withdrawal may attract a penalty."
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _text_pdf(
        data_dir / "sample_1.pdf",
        [(None, [shared, "Policy Reference: FD-2024-01"])],
    )
    _text_pdf(
        data_dir / "sample_4.pdf",
        [(None, [shared, "Policy Reference: SB-2025-09"])],
    )
    reports_dir = tmp_path / "reports"

    report = run_inspection(data_dir, reports_dir)

    assert report["duplicate_findings_count"] >= 1
    duplicate_sources = {(item["source"], item["similar_to_source"]) for item in report["duplicate_findings"]}
    assert ("sample_4.pdf", "sample_1.pdf") in duplicate_sources

    by_source = {document["source"]: document for document in report["documents"]}
    assert by_source["sample_1.pdf"]["policy_references_found"][0]["policy_reference"] == "FD-2024-01"
    assert by_source["sample_4.pdf"]["policy_references_found"][0]["policy_reference"] == "SB-2025-09"
    assert "possible_duplicate_content" in by_source["sample_4.pdf"]["records"][0]["flags"]
    preview_four = (reports_dir / "previews" / "sample_4.preview.txt").read_text(encoding="utf-8")
    assert "SB-2025-09" in preview_four
    assert "Duplicate finding" in preview_four


def test_inspection_reports_invalid_pdf_without_crashing(tmp_path: Path) -> None:
    from app.services.document_inspector import run_inspection

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sample_5.pdf").write_bytes(b"not a pdf at all")
    report = run_inspection(data_dir, tmp_path / "reports")

    by_source = {document["source"]: document for document in report["documents"]}
    assert by_source["sample_5.pdf"]["found"] is True
    assert by_source["sample_5.pdf"]["status"] == "invalid_pdf"
    assert by_source["sample_5.pdf"]["processed"] is False
    assert report["summary"]["successfully_processed_documents"] == 0
    assert report["summary"]["extraction_errors_count"] >= 1
    assert any("sample_5.pdf" in item and "invalid_pdf" in item for item in report["manual_review_recommendations"])
    preview = (tmp_path / "reports" / "previews" / "sample_5.preview.txt").read_text(encoding="utf-8")
    assert "Status: invalid_pdf" in preview


def test_inspection_cli_module_runs_and_strict_mode_fails_on_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.scripts.inspect_documents import main as inspect_main

    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    _inspection_corpus(data_dir)

    exit_code = inspect_main(["--data-dir", str(data_dir), "--reports-dir", str(reports_dir)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "expected=6 found=2 processed=2 clean=2 missing=4" in output
    assert "Missing expected PDFs: sample_3.pdf, sample_4.pdf, sample_5.pdf, sample_6.pdf" in output
    assert (reports_dir / "ingestion_report.json").is_file()
    assert (reports_dir / "previews" / "sample_1.preview.txt").is_file()

    strict_exit_code = inspect_main(
        ["--data-dir", str(data_dir), "--reports-dir", str(reports_dir), "--strict"]
    )
    captured = capsys.readouterr()
    assert strict_exit_code == 1
    assert "Strict mode" in captured.err


def test_load_many_returns_one_result_per_path(tmp_path: Path) -> None:
    first = _text_pdf(tmp_path / "sample_1.pdf", [(None, ["First document text."])])
    second = tmp_path / "sample_2.pdf"  # missing on purpose
    third = _text_pdf(tmp_path / "sample_4.pdf", [(None, ["Third document text."])])

    results = PdfDocumentLoader().load_many([first, second, third])

    assert [result.source for result in results] == [
        "sample_1.pdf",
        "sample_2.pdf",
        "sample_4.pdf",
    ]
    assert [result.status for result in results] == [
        "processed",
        "not_found",
        "processed",
    ]
    assert [result.category for result in results] == [
        "fixed_deposits_wealth",
        "payments_upi",
        "savings_banking",
    ]
