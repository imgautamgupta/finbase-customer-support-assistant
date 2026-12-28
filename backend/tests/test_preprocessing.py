"""Tests for Phase 2 preprocessing: cleaning, sections, tables and duplicates.

These tests use inline text and hand-built ``DocumentRecord`` objects; no PDFs
are required and no real FinBase policy content is represented here.
"""

from __future__ import annotations

import pytest

from app.schemas.document_schema import DocumentRecord, ExtractedTable
from app.services.metadata import extract_policy_reference
from app.services.preprocessing import (
    assign_sections,
    clean_page_text,
    detect_broken_words,
    detect_duplicate_content,
    detect_headings,
    normalize_inline_whitespace,
    preprocess_records,
    render_table_text,
)


def _record(
    text: str,
    page: int = 1,
    *,
    source: str = "sample_1.pdf",
    metadata: dict | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        text=text,
        source=source,
        page=page,
        category="fixed_deposits_wealth",
        section=None,
        policy_reference=None,
        extraction_type="text",
        metadata=dict(metadata or {}),
    )


# ---------------------------------------------------------------------------
# Whitespace and structure
# ---------------------------------------------------------------------------


def test_whitespace_cleanup_collapses_runs_without_joining_paragraphs() -> None:
    raw = (
        "Interest   is\tcalculated  on\n"
        "  the   outstanding   amount.\n"
        "\n"
        "\n"
        "Prepayment   charges\u00a0apply   as per the schedule."
    )

    cleaned = clean_page_text(raw)

    assert cleaned == (
        "Interest is calculated on the outstanding amount.\n\n"
        "Prepayment charges apply as per the schedule."
    )
    assert "  " not in cleaned
    assert "\t" not in cleaned


def test_normalize_inline_whitespace_keeps_visible_characters() -> None:
    assert normalize_inline_whitespace("  ₹ 1,999   plus\t18% GST  ") == "₹ 1,999 plus 18% GST"


def test_paragraphs_bullets_and_numbered_clauses_stay_separated() -> None:
    raw = (
        "Paragraph one wraps across\n"
        "multiple lines and keeps going.\n"
        "\n"
        "Paragraph two is separate.\n"
        "\n"
        "• First bullet item\n"
        "• Second bullet item\n"
        "\n"
        "1. First numbered clause\n"
        "2. Second numbered clause"
    )

    cleaned = clean_page_text(raw)

    assert cleaned == (
        "Paragraph one wraps across multiple lines and keeps going.\n\n"
        "Paragraph two is separate.\n\n"
        "• First bullet item\n"
        "• Second bullet item\n\n"
        "1. First numbered clause\n"
        "2. Second numbered clause"
    )


def test_wrapped_line_ending_with_sentence_punctuation_is_a_new_block() -> None:
    raw = "The first condition ends here.\nThe second condition starts here."
    cleaned = clean_page_text(raw)
    assert cleaned == "The first condition ends here.\n\nThe second condition starts here."


def test_heading_stays_separate_from_following_paragraph() -> None:
    raw = (
        "Section 9: Refund Timelines\n"
        "Refunds are processed within seven working days of approval."
    )

    cleaned = clean_page_text(raw, heading_line_numbers={1})

    assert cleaned == (
        "Section 9: Refund Timelines\n\n"
        "Refunds are processed within seven working days of approval."
    )


# ---------------------------------------------------------------------------
# Heading and section detection
# ---------------------------------------------------------------------------


def test_headings_preserved_and_detected_from_section_and_numbering_patterns() -> None:
    raw = (
        "Section 4: Interest Rate Mechanics\n"
        "4.1 Annual Percentage Rate\n"
        "The annual percentage rate is the effective annual cost of credit.\n"
        "4.2 Processing Charges\n"
        "Processing charges are 2% of the sanctioned loan amount."
    )

    headings = detect_headings(raw)

    assert [(heading.text, heading.level, heading.method) for heading in headings] == [
        ("Section 4: Interest Rate Mechanics", 1, "section_pattern"),
        ("4.1 Annual Percentage Rate", 2, "numbered_pattern"),
        ("4.2 Processing Charges", 2, "numbered_pattern"),
    ]

    processed = preprocess_records([_record(raw)])[0]

    assert processed.text.startswith("Section 4: Interest Rate Mechanics\n\n4.1 Annual Percentage Rate\n\n")
    assert "4.2 Processing Charges\n\nProcessing charges are 2% of the sanctioned loan amount." in processed.text
    assert processed.section == "4.2 Processing Charges"
    assert processed.metadata["parent_section"] == "Section 4: Interest Rate Mechanics"
    assert processed.metadata["section_level"] == 2
    assert processed.metadata["headings_detected"] == 3
    assert [heading["text"] for heading in processed.metadata["headings"]] == [
        "Section 4: Interest Rate Mechanics",
        "4.1 Annual Percentage Rate",
        "4.2 Processing Charges",
    ]
    assert "headings_detected" in processed.metadata["flags"]


def test_section_carries_into_subsequent_pages_until_next_heading() -> None:
    page_1 = (
        "Section 4: Interest Rate Mechanics\n"
        "4.1 Annual Percentage Rate\n"
        "The APR is the effective annual cost of credit.\n"
        "4.2 Processing Charges\n"
        "Processing charges are 2% of the loan amount."
    )
    page_2 = "The processing fee is non-refundable once the loan is disbursed."
    page_3 = "Section 5: Repayment Terms\nEMIs are debited on the due date."
    page_4 = "Late payment may attract additional charges."

    processed = preprocess_records(
        [
            _record(page_1, 1),
            _record(page_2, 2),
            _record(page_3, 3),
            _record(page_4, 4),
        ]
    )

    assert processed[0].section == "4.2 Processing Charges"
    assert processed[0].metadata["parent_section"] == "Section 4: Interest Rate Mechanics"
    assert processed[1].section == "4.2 Processing Charges"
    assert processed[1].metadata["parent_section"] == "Section 4: Interest Rate Mechanics"
    assert processed[2].section == "Section 5: Repayment Terms"
    assert processed[2].metadata["parent_section"] is None
    assert processed[3].section == "Section 5: Repayment Terms"
    assert processed[3].text.startswith("Late payment may attract additional charges.")


def test_section_is_null_before_any_confident_heading() -> None:
    processed = preprocess_records(
        [_record("Fixed deposits earn interest at the published rate.")]
    )[0]

    assert processed.section is None
    assert processed.metadata["parent_section"] is None
    assert processed.metadata["section_level"] is None
    assert processed.metadata["headings_detected"] == 0
    assert "headings_detected" not in processed.metadata["flags"]


def test_plain_title_case_line_without_formatting_is_not_guessed_as_heading() -> None:
    text = "Credit card fee schedule\nJoining fee is 499."

    headings = detect_headings(text)
    processed = preprocess_records([_record(text)])[0]

    assert headings == []
    assert processed.section is None


def test_bold_formatted_title_is_detected_but_bold_sentence_is_not() -> None:
    text = "Fee Schedule\nJoining fee is 499.\nInterest is charged monthly."
    formatted = [
        {"text": "Fee Schedule", "is_bold": True, "is_large": False},
        {"text": "Joining fee is 499.", "is_bold": True, "is_large": False},
    ]

    headings = detect_headings(text, formatted)

    assert [(heading.text, heading.method) for heading in headings] == [
        ("Fee Schedule", "formatting")
    ]

    processed = preprocess_records(
        [_record(text, metadata={"formatted_lines": formatted})]
    )[0]
    assert processed.section == "Fee Schedule"


def test_numbered_clause_like_line_is_not_detected_as_heading_when_unformatted() -> None:
    assert detect_headings("1. Repay using UPI or NEFT.") == []
    assert detect_headings("2. Refunds are credited within T+2 business days.") == []


# ---------------------------------------------------------------------------
# Financial value preservation
# ---------------------------------------------------------------------------


def test_currency_values_are_preserved_exactly() -> None:
    raw = (
        "Joining fee is ₹499 and annual fee is ₹ 1,999 for the classic card.\n"
        "Senior citizens earn 0.50% extra, with a minimum deposit of ₹1,00,000.\n"
        "Legacy cheques may mention Rs. 2,500 or INR 10,000."
    )

    processed = preprocess_records([_record(raw)])[0]

    for value in ("₹499", "₹ 1,999", "₹1,00,000", "Rs. 2,500", "INR 10,000"):
        assert value in processed.text
    assert "?" not in processed.text


def test_percentages_are_preserved_exactly() -> None:
    raw = (
        "Processing fee: 3.49% per month on the sanctioned amount plus 18% GST.\n"
        "Interest is charged at 7.25% p.a. and penal interest at 0.5% extra."
    )

    processed = preprocess_records([_record(raw)])[0]

    for value in ("3.49% per month", "18% GST", "7.25% p.a.", "0.5% extra"):
        assert value in processed.text


def test_numeric_values_dates_durations_and_identifiers_are_preserved() -> None:
    raw = (
        "The minimum deposit is ₹1,00,000 for a tenure of 12 months.\n"
        "Refunds are credited within T+2 business days from 31 March 2026.\n"
        "Policy Code: FD-2024-07 applies; reference IFSC HDFC0001234 and UPI PIN.\n"
        "Interest of 7.10% is credited quarterly; maturity value 1,07,100."
    )

    processed = preprocess_records([_record(raw)])[0]

    for value in (
        "₹1,00,000",
        "12 months",
        "T+2 business days",
        "31 March 2026",
        "FD-2024-07",
        "HDFC0001234",
        "UPI PIN",
        "7.10%",
        "1,07,100",
    ):
        assert value in processed.text
    assert processed.policy_reference == "FD-2024-07"


def test_wrapped_financial_sentence_is_joined_with_single_space_only() -> None:
    raw = "A late fee of ₹500 plus applicable taxes\nmay be charged after the due date.\nGST at 18% applies."

    cleaned = clean_page_text(raw)

    assert cleaned == (
        "A late fee of ₹500 plus applicable taxes may be charged after the due date.\n\n"
        "GST at 18% applies."
    )


# ---------------------------------------------------------------------------
# Broken-word detection (flag only, never rewrite)
# ---------------------------------------------------------------------------


def test_possible_broken_word_is_flagged_and_left_unchanged() -> None:
    raw = "The loan agree-\nment is binding on both parties."

    candidates = detect_broken_words(raw)
    processed = preprocess_records([_record(raw)])[0]

    assert len(candidates) == 1
    assert candidates[0].line_number == 1
    assert candidates[0].line_ending.endswith("agree-")
    assert candidates[0].next_line_start.startswith("ment")
    assert "agree-\nment" in processed.text
    assert "agreement" not in processed.text.lower()
    assert processed.metadata["broken_word_candidates"][0]["line_number"] == 1
    assert "broken_word_candidates" in processed.metadata["flags"]


def test_broken_word_candidate_is_not_created_for_ordinary_next_line() -> None:
    raw = "The loan agreement is binding.\nInterest is charged monthly."
    assert detect_broken_words(raw) == []


def test_hyphenated_word_ending_a_complete_sentence_is_not_broken() -> None:
    raw = "Charges are tax-\nFree for senior citizens."
    # The next line starts with an uppercase letter, so this is not a split word.
    assert detect_broken_words(raw) == []


# ---------------------------------------------------------------------------
# Table rendering
# ---------------------------------------------------------------------------


def test_render_detected_header_table_as_heading_value_blocks() -> None:
    table = ExtractedTable(
        index=0,
        headers=["Product", "Joining Fee", "Annual Fee"],
        rows=[["Neo Card", "₹499", "₹1,999"], ["Platinum Card", "₹999", "₹2,999"]],
        header_mode="detected",
        column_count=3,
    )

    rendered = render_table_text(table, 1)

    assert rendered == (
        "[Table 1]\n"
        "Row 1:\n"
        "Product: Neo Card\n"
        "Joining Fee: ₹499\n"
        "Annual Fee: ₹1,999\n"
        "\n"
        "Row 2:\n"
        "Product: Platinum Card\n"
        "Joining Fee: ₹999\n"
        "Annual Fee: ₹2,999"
    )


def test_render_single_row_and_key_value_tables() -> None:
    single_row = ExtractedTable(
        index=0,
        headers=["Product", "Joining Fee"],
        rows=[["Neo Card", "₹499"]],
        header_mode="detected",
        column_count=2,
    )
    assert render_table_text(single_row, 1) == "[Table 1]\nProduct: Neo Card\nJoining Fee: ₹499"

    key_value = ExtractedTable(
        index=0,
        rows=[["Product", "Neo Card"], ["Joining Fee", "₹499"], ["Cashback", "5%"]],
        header_mode="key_value",
        column_count=2,
    )
    assert render_table_text(key_value, 2) == (
        "[Table 2]\nProduct: Neo Card\nJoining Fee: ₹499\nCashback: 5%"
    )


def test_render_blank_cells_explicitly_instead_of_guessing() -> None:
    table = ExtractedTable(
        index=0,
        headers=["Product", "Joining Fee"],
        rows=[["Neo Card", ""]],
        header_mode="detected",
        column_count=2,
    )
    rendered = render_table_text(table, 1)
    assert "Joining Fee: [blank cell]" in rendered
    assert "0" not in rendered.replace("[Table 1]", "")


def test_render_ambiguous_table_with_positional_columns_never_discards_rows() -> None:
    table = ExtractedTable(
        index=0,
        rows=[["Feature", "Basic Plan", "Premium Plan"], ["Rewards", "One percent", "Two percent"]],
        header_mode="none",
        column_count=3,
        needs_manual_review=True,
        warnings=["Column headings could not be identified reliably."],
    )

    rendered = render_table_text(table, 1)

    assert rendered == (
        "[Table 1]\n"
        "Row 1: Column 1: Feature | Column 2: Basic Plan | Column 3: Premium Plan\n"
        "Row 2: Column 1: Rewards | Column 2: One percent | Column 3: Two percent"
    )


def test_render_failed_or_empty_table_marks_it_for_manual_review() -> None:
    failed = ExtractedTable(
        index=0,
        extraction_failed=True,
        needs_manual_review=True,
        warnings=["Table extraction failed (RuntimeError: boom)."],
    )
    empty = ExtractedTable(index=0, header_mode="none", column_count=0)

    failed_text = render_table_text(failed, 1)
    empty_text = render_table_text(empty, 2)

    assert failed_text.startswith("[Table 1] Extraction failed - flagged for manual review.")
    assert "boom" in failed_text
    assert "No extractable cells" in empty_text
    assert "[Table 2]" in empty_text


def test_preprocess_records_renders_stored_tables_and_flags_review() -> None:
    detected = ExtractedTable(
        index=0,
        headers=["Product", "Joining Fee"],
        rows=[["Neo Card", "₹499"]],
        header_mode="detected",
        column_count=2,
    )
    ambiguous = ExtractedTable(
        index=1,
        rows=[["Feature", "Basic Plan", "Premium Plan"]],
        header_mode="none",
        column_count=3,
        needs_manual_review=True,
        warnings=["Column headings could not be identified reliably."],
    )
    record = _record(
        "Fee schedule\nThese fees apply to the listed cards.",
        metadata={
            "tables": [detected.model_dump(mode="json"), ambiguous.model_dump(mode="json")],
            "flags": ["tables_detected"],
        },
    )

    processed = preprocess_records([record])[0]

    assert processed.extraction_type == "text_and_tables"
    assert "These fees apply to the listed cards." in processed.text
    assert "Product: Neo Card" in processed.text
    assert "Joining Fee: ₹499" in processed.text
    assert "[Table 2]" in processed.text
    assert "Column 1: Feature" in processed.text
    assert processed.metadata["table_count"] == 2
    assert processed.metadata["tables_needing_manual_review"] == 1
    assert "table_needs_manual_review" in processed.metadata["flags"]
    assert "tables_detected" in processed.metadata["flags"]


def test_tables_only_and_empty_records_have_correct_extraction_types() -> None:
    table = ExtractedTable(
        index=0,
        rows=[["Product", "Neo Card"], ["Joining Fee", "₹499"]],
        header_mode="key_value",
        column_count=2,
    )
    tables_only = _record(
        "",
        page=1,
        metadata={
            "tables": [table.model_dump(mode="json")],
            "is_scanned_candidate": False,
            "flags": ["tables_detected"],
        },
    )
    empty = _record("", page=2, metadata={"tables": [], "flags": ["empty_page"]})
    scanned = _record(
        "",
        page=3,
        metadata={
            "tables": [],
            "is_scanned_candidate": True,
            "flags": ["scanned_page_candidate"],
        },
    )

    processed = preprocess_records([tables_only, empty, scanned])

    assert processed[0].extraction_type == "tables_only"
    assert "Joining Fee: ₹499" in processed[0].text
    assert processed[1].extraction_type == "empty"
    assert processed[1].text == ""
    assert "empty_page" in processed[1].metadata["flags"]
    assert processed[2].extraction_type == "scanned"
    assert processed[2].text == ""
    assert "empty_page" not in processed[2].metadata["flags"]


# ---------------------------------------------------------------------------
# Policy references
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Policy Reference: FD-2024-07", "FD-2024-07"),
        ("Policy Code: KYC-002", "KYC-002"),
        ("Document Reference: CC/2025/19 applies.", "CC/2025/19"),
        ("Policy Code: as applicable", None),
        ("The policy reference is available on request.", None),
        ("No identifier appears in this sentence.", None),
    ],
)
def test_policy_reference_extraction_is_explicit_only(text: str, expected: str | None) -> None:
    assert extract_policy_reference(text) == expected


def test_policy_reference_is_populated_from_table_text_and_never_invented() -> None:
    table = ExtractedTable(
        index=0,
        rows=[["Policy Reference", "FD-2024-07"], ["Joining Fee", "₹0"]],
        header_mode="key_value",
        column_count=2,
    )
    record = _record(
        "Product terms are listed below.",
        metadata={"tables": [table.model_dump(mode="json")]},
    )

    processed = preprocess_records([record])[0]

    assert processed.policy_reference == "FD-2024-07"

    no_reference = preprocess_records([_record("Fees are listed in the schedule.")])[0]
    assert no_reference.policy_reference is None


# ---------------------------------------------------------------------------
# Duplicate detection without automatic deletion
# ---------------------------------------------------------------------------


DUP_TEXT_A = (
    "Fixed deposits earn interest at the published rate. Premature withdrawal may "
    "attract a penalty as per the applicable policy for all customers."
)
DUP_TEXT_B = (
    "Fixed deposits earn interest at the published rate. Premature withdrawal may "
    "attract a penalty as per the applicable policy for senior citizens."
)


def test_exact_duplicate_pages_are_flagged_but_both_records_are_kept() -> None:
    records = [
        _record(DUP_TEXT_A, 1),
        _record(DUP_TEXT_A, 2),
        _record("A different page about nomination and joint holders.", 3),
    ]

    processed = preprocess_records(records)

    assert len(processed) == 3
    assert processed[0].text == processed[1].text
    assert processed[0].metadata["duplicate_findings"] == []
    assert "possible_duplicate_content" not in processed[0].metadata["flags"]

    findings = processed[1].metadata["duplicate_findings"]
    assert len(findings) == 1
    assert findings[0]["kind"] == "exact_page_duplicate"
    assert findings[0]["similar_to_page"] == 1
    assert findings[0]["similar_to_source"] == "sample_1.pdf"
    assert findings[0]["similarity"] == 1.0
    assert "possible_duplicate_content" in processed[1].metadata["flags"]
    assert processed[2].metadata["duplicate_findings"] == []


def test_near_duplicate_pages_with_different_policy_codes_are_flagged_not_merged() -> None:
    text_a = f"{DUP_TEXT_A} Policy Reference: FD-2024-01"
    text_b = f"{DUP_TEXT_B} Policy Reference: FD-2024-02"

    processed = preprocess_records([_record(text_a, 1), _record(text_b, 2)])

    assert processed[0].policy_reference == "FD-2024-01"
    assert processed[1].policy_reference == "FD-2024-02"
    assert processed[0].text != processed[1].text
    findings = processed[1].metadata["duplicate_findings"]
    assert any(finding["kind"] == "near_page_duplicate" for finding in findings)
    near = next(finding for finding in findings if finding["kind"] == "near_page_duplicate")
    assert near["similar_to_page"] == 1
    assert 0.9 <= near["similarity"] < 1.0
    assert "possible_duplicate_content" in processed[1].metadata["flags"]
    assert "FD-2024-02" in processed[1].text
    assert "FD-2024-01" in processed[0].text


def test_repeated_long_line_across_pages_is_flagged_without_deleting_it() -> None:
    shared_line = (
        "This disclosure line is long enough to be checked across pages and must "
        "not be removed automatically by the ingestion pipeline."
    )
    page_1 = f"{shared_line}\nAlpha chapter about savings accounts and nominations."
    page_2 = "Beta chapter about debit cards and their daily transaction limits."
    page_3 = f"{shared_line}\nGamma chapter about personal loans and repayment."

    processed = preprocess_records([_record(page_1, 1), _record(page_2, 2), _record(page_3, 3)])

    assert len(processed) == 3
    assert shared_line in processed[0].text
    assert shared_line in processed[2].text
    assert processed[0].text == page_1.replace("\n", "\n\n").strip()
    findings = processed[2].metadata["duplicate_findings"]
    repeated = [finding for finding in findings if finding["kind"] == "repeated_long_line"]
    assert len(repeated) == 1
    assert repeated[0]["similar_to_page"] == 1
    assert "possible_duplicate_content" in processed[2].metadata["flags"]
    assert processed[1].metadata["duplicate_findings"] == []


def test_detect_duplicate_content_does_not_mutate_input_records() -> None:
    records = [_record(DUP_TEXT_A, 1), _record(DUP_TEXT_A, 2)]
    before = [record.model_dump(mode="json") for record in records]

    findings = detect_duplicate_content(records)

    assert [record.model_dump(mode="json") for record in records] == before
    assert len(findings) == 1
    assert findings[0].source == "sample_1.pdf"
    assert findings[0].page == 2


def test_assign_sections_handles_two_top_level_sections() -> None:
    records = [
        _record("Section 1: Scope\nThis policy covers savings accounts.", 1),
        _record("Section 2: Definitions\nTerms used in this policy.", 2),
    ]

    processed = preprocess_records(records)

    assert processed[0].section == "Section 1: Scope"
    assert processed[1].section == "Section 2: Definitions"
    assert processed[0].metadata["parent_section"] is None
    assert processed[1].metadata["parent_section"] is None

    assign_sections(processed)
    assert processed[1].section == "Section 2: Definitions"
