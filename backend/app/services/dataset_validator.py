"""Part A dataset validation for the supplied FinBase PDFs.

The validator runs on top of the Phase 2 loader and preprocessor: it never
modifies the PDFs or invents content. It checks that every expected file is
present, openable, extractable, mapped to the right topic (using actual page
content, not just the filename), contains usable tables/topic evidence, and
records every source-data or extraction limitation for manual review.

The output status is one of:

* ``PASS`` - all six files are usable and no warnings were raised.
* ``PASS WITH WARNINGS`` - all six files are usable and topics match, but
  source/extraction issues need manual review (e.g. currency-glyph encoding).
* ``FAIL`` - any expected file is missing, unreadable, empty, mis-mapped or
  has a serious extraction problem. Phase 3 must not start on FAIL.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from app.schemas.document_schema import DocumentRecord
from app.services.document_inspector import DocumentInspection, inspect_documents
from app.services.metadata import EXPECTED_DOCUMENTS

VALIDATION_JSON_NAME = "dataset_validation.json"
VALIDATION_MARKDOWN_NAME = "dataset_validation.md"
VALIDATION_PREVIEW_DIR_NAME = "validation_previews"

PASS = "PASS"
PASS_WITH_WARNINGS = "PASS WITH WARNINGS"
FAIL = "FAIL"

# Literal rupee sign (U+20B9) built via chr() so this module stays readable in
# any source encoding. The supplied PDFs encode it as a ZapfDingbats glyph
# which extracts as capital "I" before digits.
RUPEE_SIGN = chr(0x20B9)
_TRUNCATED_I_AMOUNT = re.compile(r"(?<![A-Za-z0-9])I\d{1,2}(?:,\d{2})*,\d(?!\d)")
_I_AMOUNT = re.compile(r"(?<![A-Za-z0-9])I(?=\d)")
_FAQ_QUESTION = re.compile(r"(?m)^Q\d{3}:")


# ---------------------------------------------------------------------------
# Content profiles: topic checks and content-based category detection
# ---------------------------------------------------------------------------

# Every ``all_of`` pattern group must match somewhere in the extracted text.
# These are presence checks only - no expected financial value is hardcoded.
TOPIC_CHECKS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "fixed_deposits_wealth": (
        ("fixed_deposit_interest_rates", (r"fixed deposit", r"interest rate", r"\d+\.\d+\s*%")),
        ("minimum_deposit_terms", (r"minimum deposit",)),
        ("senior_citizen_rate", (r"senior citizen",)),
        ("premature_withdrawal_penalty", (r"premature", r"penalt")),
        ("wealth_products_sip_gold", (r"mutual fund|SIP", r"digital gold")),
    ),
    "payments_upi": (
        ("upi_limits", (r"\bUPI\b", r"daily limit")),
        ("refund_reversal_timeline", (r"refund|reversal", r"T\+\d|business day|turnaround|TAT")),
        ("failed_transaction_compensation", (r"compensat",)),
        ("chargeback_terms", (r"chargeback",)),
        ("payment_error_protocols", (r"PAY-ERR-", r"response code|\bU\d{2}\b")),
    ),
    "credit_cards": (
        ("credit_card_variants", (r"\bNeo\b|\bLuxe\b|\bMetal\b", r"credit card")),
        ("annual_joining_fees", (r"annual fee|joining fee",)),
        ("interest_apr_terms", (r"\bAPR\b|annual percentage", r"interest")),
        ("cashback_rewards", (r"cashback|reward",)),
        ("foreign_currency_markup", (r"foreign currency markup|markup",)),
    ),
    "savings_banking": (
        ("savings_interest_slabs", (r"Daily Balance Slab|savings.*interest", r"Annual Interest Rate")),
        ("minimum_average_balance", (r"Minimum Average Balance|\bMAB\b",)),
        ("transfer_limits_charges", (r"\bUPI\b|\bIMPS\b|\bNEFT\b", r"limit|fee|charge")),
        ("account_closure_fee", (r"Account Closure Fee|closure",)),
        ("gst_charges", (r"\bGST\b",)),
    ),
    "personal_loans": (
        ("loan_eligibility_criteria", (r"eligib", r"age", r"income", r"credit score|CIBIL")),
        ("loan_amount_tenure", (r"loan amount|quantum", r"tenure")),
        ("interest_apr_terms", (r"\bAPR\b|annual percentage", r"interest rate")),
        ("processing_fee_gst", (r"processing fee|processing charge", r"\bGST\b")),
        ("foreclosure_prepayment", (r"foreclosure|prepayment",)),
    ),
    "kyc_security": (
        ("kyc_tiers", (r"Minimum KYC|Full KYC", r"\bKYC\b")),
        ("ovd_documents", (r"\bOVD\b|Officially Valid Document", r"Aadhaar|PAN")),
        ("kyc_limits", (r"monthly credit limit|transaction limit|limit",)),
        ("security_2fa", (r"2FA|Two-Factor", r"authentication")),
        ("fraud_reporting", (r"fraud", r"helpline|report")),
        ("compliance_rbi", (r"\bRBI\b", r"compliance|regulatory")),
    ),
}

# Content-based classification signals. Title phrases are checked on the first
# page; keyword patterns across the whole document. Filenames are never used
# to pick the detected category.
CATEGORY_PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    "fixed_deposits_wealth": {
        "title_phrases": ("fixed deposits", "wealth products", "wealth management"),
        "keywords": (r"fixed deposit", r"wealth", r"senior citizen", r"mutual fund", r"digital gold", r"FD"),
    },
    "payments_upi": {
        "title_phrases": ("payments", "upi", "refund settlement"),
        "keywords": (r"\bUPI\b", r"refund", r"reversal", r"chargeback", r"PAY-ERR-", r"payment gateway"),
    },
    "credit_cards": {
        "title_phrases": ("credit cards", "cardholder agreement", "credit card"),
        "keywords": (r"credit card", r"cardholder", r"annual fee", r"cashback", r"reward points", r"APR"),
    },
    "savings_banking": {
        "title_phrases": ("savings accounts", "banking operations", "savings"),
        "keywords": (r"savings account", r"daily balance slab", r"minimum average balance", r"\bMAB\b", r"\bIMPS\b", r"\bNEFT\b"),
    },
    "personal_loans": {
        "title_phrases": ("personal loans", "loan", "underwriting"),
        "keywords": (r"personal loan", r"loan amount", r"foreclosure", r"processing fee", r"credit score", r"EMI"),
    },
    "kyc_security": {
        "title_phrases": ("kyc", "compliance", "security", "master document"),
        "keywords": (r"\bKYC\b", r"\bOVD\b", r"Aadhaar", r"2FA", r"fraud", r"\bRBI\b", r"information security"),
    },
}


def _snippet(text: str, start: int, end: int, margin: int = 90) -> str:
    left = max(0, start - margin)
    right = min(len(text), end + margin)
    return re.sub(r"\s+", " ", text[left:right]).strip()


def _topic_check(records: Sequence[DocumentRecord], name: str, patterns: Iterable[str]) -> dict[str, Any]:
    patterns = tuple(patterns)
    per_pattern = []
    all_found = True
    pages: set[int] = set()
    evidence_count = 0
    excerpt = ""
    for pattern in patterns:
        count = 0
        pattern_pages: set[int] = set()
        first_excerpt = ""
        compiled = re.compile(pattern, re.IGNORECASE)
        for record in records:
            text = record.text or ""
            matches = list(compiled.finditer(text))
            if not matches:
                continue
            count += len(matches)
            pattern_pages.add(record.page)
            if not first_excerpt:
                first_excerpt = _snippet(text, matches[0].start(), matches[0].end())
        found = count > 0
        all_found = all_found and found
        pages |= pattern_pages
        evidence_count += count
        per_pattern.append({"pattern": pattern, "found": found, "count": count})
        if not excerpt and first_excerpt:
            excerpt = first_excerpt
    return {
        "name": name,
        "found": all_found,
        "evidence_count": evidence_count,
        "pages": sorted(pages),
        "patterns": per_pattern,
        "sample_excerpt": excerpt,
    }


def classify_content(records: Sequence[DocumentRecord]) -> dict[str, Any]:
    """Classify a document by its actual text (not its filename)."""

    all_text = "\n".join(record.text or "" for record in records)
    first_page_text = next((record.text or "" for record in records if record.page == 1), "")
    first_lower = re.sub(r"\s+", " ", first_page_text).lower()
    scores: dict[str, int] = {}
    evidence: dict[str, dict[str, Any]] = {}
    for category, profile in CATEGORY_PROFILES.items():
        title_hits = [phrase for phrase in profile["title_phrases"] if phrase in first_lower]
        keyword_counts = {
            pattern: len(re.findall(pattern, all_text, re.IGNORECASE))
            for pattern in profile["keywords"]
        }
        # A title phrase is strong evidence; generic keywords only add a
        # capped amount so long repetitive documents cannot drown the title.
        score = 10 * len(title_hits) + sum(
            min(count, 15) for count in keyword_counts.values()
        )
        scores[category] = score
        evidence[category] = {
            "score": score,
            "title_hits": title_hits,
            "keyword_counts": keyword_counts,
        }
    ranked = sorted(scores, key=lambda category: (-scores[category], category))
    best = ranked[0] if ranked and scores[ranked[0]] > 0 else None
    detected_title = None
    if best is not None:
        # First non-empty line of page 1 is the document title as printed.
        lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
        detected_title = lines[0] if lines else None
    return {
        "detected_category": best,
        "detected_title": detected_title,
        "scores": scores,
        "evidence": evidence[best] if best else None,
    }


def _file_fingerprint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"exists": False, "size_bytes": None, "sha256": None, "pdf_header": None}
    data = path.read_bytes()
    return {
        "exists": True,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "pdf_header": data[:5].decode("latin-1", errors="replace"),
    }


def _dedupe(values: Iterable[Any]) -> list[Any]:
    seen: list[Any] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return seen


def validate_document(
    inspection: DocumentInspection,
    *,
    data_dir: Path,
) -> dict[str, Any]:
    """Validate one expected document and return its report entry."""

    source = inspection.source
    expected_category = inspection.category
    file_info = _file_fingerprint(data_dir / source)
    result = inspection.result
    found = bool(inspection.found)
    processed = bool(inspection.processed)
    processed_ok = bool(inspection.processed_ok)
    records = list(inspection.records) if processed else []
    all_text = "\n".join(record.text or "" for record in records)

    classification = classify_content(records) if records and all_text.strip() else {
        "detected_category": None,
        "detected_title": None,
        "scores": {},
        "evidence": None,
    }
    detected_category = classification["detected_category"]

    issues: list[str] = []
    warnings: list[str] = []
    fatal: list[str] = []

    if not found or not file_info["exists"]:
        fatal.append(f"Expected PDF missing in data directory: {source}")
    else:
        if file_info["pdf_header"] != "%PDF-":
            fatal.append(
                f"File does not begin with a PDF header (found {file_info['pdf_header']!r})."
            )
        if not processed:
            fatal.append(
                f"PDF could not be opened/processed (status: {result.status}"
                + (f", error: {result.error}" if result.error else "")
                + ")."
            )
        elif not processed_ok:
            fatal.append(
                "PDF opened but at least one extraction error was recorded: "
                + "; ".join(result.extraction_errors)
            )

    table_pages: list[dict[str, Any]] = []
    table_pages_review: list[int] = []
    duplicate_pages: list[int] = []
    table_review_reasons: list[str] = []
    for record in records:
        metadata = record.metadata or {}
        tables = [table for table in (metadata.get("tables") or []) if isinstance(table, dict)]
        for table in tables:
            review = bool(table.get("needs_manual_review") or table.get("extraction_failed"))
            entry = {
                "page": record.page,
                "table_index": int(table.get("index", 0)) + 1,
                "header_mode": table.get("header_mode"),
                "row_count": len(table.get("rows") or []),
                "column_count": table.get("column_count"),
                "extraction_failed": bool(table.get("extraction_failed")),
                "needs_manual_review": review,
                "warnings": list(table.get("warnings") or []),
            }
            table_pages.append(entry)
            if review:
                table_pages_review.append(record.page)
                for warning in entry["warnings"] or [
                    "Table marked for manual review without a specific warning."
                ]:
                    table_review_reasons.append(
                        f"page {record.page}, table {entry['table_index']}: {warning}"
                    )
        if metadata.get("duplicate_findings"):
            duplicate_pages.append(record.page)

    page_count = result.page_count if processed else 0
    pages_with_text = len([record for record in records if (record.text or "").strip()])
    extracted_chars = sum(len(record.text or "") for record in records)
    non_ws_chars = sum(
        sum(1 for character in (record.text or "") if not character.isspace())
        for record in records
    )
    empty_pages = list(result.empty_pages) if processed else []
    near_empty_pages = list(result.near_empty_pages) if processed else []
    scanned_pages = list(result.scanned_page_candidates) if processed else []
    suspicious_pages = list(result.suspicious_pages) if processed else []

    if processed and page_count == 0:
        fatal.append("PDF contains zero pages.")
    if processed and pages_with_text == 0:
        fatal.append("PDF contains no extractable text on any page (empty or image-only).")
    if processed and (empty_pages or near_empty_pages or scanned_pages):
        if scanned_pages:
            fatal.append(
                "Scanned/image-only page candidate(s) detected with no extractable text: "
                + ", ".join(str(page) for page in scanned_pages)
            )
        if empty_pages:
            warnings.append(
                "Empty page(s) detected: " + ", ".join(str(page) for page in empty_pages)
            )
        if near_empty_pages:
            warnings.append(
                "Near-empty page(s) detected: " + ", ".join(str(page) for page in near_empty_pages)
            )
    if processed and not processed_ok:
        fatal.append(
            "Extraction errors: " + "; ".join(result.extraction_errors or ["unknown error"])
        )

    # Topic evidence and content-to-category match.
    topic_checks: list[dict[str, Any]] = []
    category_match = False
    if processed and all_text.strip() and expected_category in TOPIC_CHECKS:
        topic_checks = [
            _topic_check(records, name, patterns)
            for name, patterns in TOPIC_CHECKS[expected_category]
        ]
        failed_checks = [check["name"] for check in topic_checks if not check["found"]]
        if failed_checks:
            fatal.append(
                "Content does not contain expected topic evidence for: "
                + ", ".join(failed_checks)
            )
        if detected_category != expected_category:
            fatal.append(
                f"Content appears to match category {detected_category!r}, not the expected "
                f"{expected_category!r} (filename was not used for classification)."
            )
        category_match = detected_category == expected_category and not failed_checks
    elif found and processed:
        fatal.append("No usable extracted text available to verify the document topic.")

    # Headings, sections, subsections, FAQ entries, policy codes.
    headings: list[str] = []
    for record in records:
        for heading in (record.metadata or {}).get("headings") or []:
            if isinstance(heading, dict) and heading.get("text"):
                headings.append(str(heading["text"]))
    sections = _dedupe(
        match.group(0)
        for match in re.finditer(r"(?m)^Section\s+[^\n]+", all_text)
    )
    subsections = _dedupe(
        match.group(0)
        for match in re.finditer(r"(?m)^\d+\.\d+\s+[^\n]+", all_text)
    )
    faq_questions = _FAQ_QUESTION.findall(all_text)
    policy_codes = _dedupe(
        [record.policy_reference for record in records if record.policy_reference]
        + re.findall(r"\b(?:FB|WLTH|CC|SAV|PAY|SEC|KYC)-[A-Z]{2,}(?:-[A-Z0-9]+)+\b", all_text)
    )

    # Currency-symbol encoding finding. The literal rupee sign count is checked
    # without any replacement; standalone "I" before digits is flagged only.
    rupee_sign_count = all_text.count(RUPEE_SIGN)
    ascii_i_amount_count = len(_I_AMOUNT.findall(all_text))
    currency_encoding = {
        "rupee_sign_u20b9_count": rupee_sign_count,
        "ascii_I_before_digit_count": ascii_i_amount_count,
        "inr_text_count": len(re.findall(r"\bINR\b", all_text)),
        "defect_detected": rupee_sign_count == 0 and ascii_i_amount_count > 0,
    }
    if currency_encoding["defect_detected"]:
        warnings.append(
            "Currency glyph encoding defect: the text layer contains "
            f"{ascii_i_amount_count} amount(s) written as capital 'I' followed by digits "
            f"(e.g. 'I1,000') and no literal rupee sign (U+20B9). This comes from the "
            "source PDF's ZapfDingbats glyph mapping; amounts were preserved exactly as "
            "extracted and were NOT silently rewritten."
        )

    # Source-table quality issues (truncation, ambiguity).
    truncated_matches: list[dict[str, Any]] = []
    for record in records:
        for match in _TRUNCATED_I_AMOUNT.finditer(record.text or ""):
            truncated_matches.append(
                {
                    "page": record.page,
                    "value": match.group(0),
                    "snippet": _snippet(record.text or "", match.start(), match.end()),
                }
            )
    if truncated_matches:
        warning_pages = sorted({item["page"] for item in truncated_matches})
        values = _dedupe(item["value"] for item in truncated_matches)
        warnings.append(
            f"Truncated amount-like value(s) in the source text layer on page(s) "
            f"{', '.join(str(page) for page in warning_pages)}: "
            f"{', '.join(values)}. These look like clipped cell values; they were preserved "
            "as-is and need comparison with the source PDF."
        )
    if table_pages_review:
        warnings.append(
            f"{len(table_pages_review)} table(s) on page(s) "
            f"{', '.join(str(page) for page in sorted(set(table_pages_review)))} "
            "were classified as ambiguous (column headings not reliably identified) and "
            "rendered with positional 'Column N' labels; values need manual review."
        )
    if duplicate_pages:
        warnings.append(
            "Possible duplicate content flagged by Phase 2 preprocessing on "
            f"{len(duplicate_pages)} page(s); nothing was removed or merged."
        )

    all_issues = _dedupe(fatal + warnings + issues)
    if fatal:
        status = "fail"
    elif warnings:
        status = "warning"
    else:
        status = "pass"

    table_status = "not_available"
    if processed:
        if not table_pages:
            table_status = "none_found"
        elif table_pages_review:
            table_status = "extracted_with_manual_review"
        else:
            table_status = "extracted"

    return {
        "source": source,
        "expected_title": inspection.title,
        "expected_category": expected_category,
        "detected_title": classification["detected_title"],
        "detected_category": detected_category,
        "category_match": category_match,
        "category_scores": classification["scores"],
        "category_evidence": classification["evidence"],
        "status": status,
        "found": found,
        "file": file_info,
        "openable": processed,
        "encrypted": result.status == "encrypted",
        "extraction_status": result.status if found else "not_found",
        "processed_ok": processed_ok,
        "page_count": page_count,
        "pages_with_extracted_text": pages_with_text,
        "extracted_chars": extracted_chars,
        "non_whitespace_chars": non_ws_chars,
        "empty_pages": empty_pages,
        "near_empty_pages": near_empty_pages,
        "scanned_page_candidates": scanned_pages,
        "suspicious_pages": suspicious_pages,
        "extraction_errors": list(result.extraction_errors) if processed else [],
        "table_status": table_status,
        "tables_found": len(table_pages),
        "tables_extracted": sum(1 for table in table_pages if not table["extraction_failed"]),
        "tables_needing_manual_review": len(table_pages_review),
        "pages_with_tables": sorted({table["page"] for table in table_pages}),
        "table_review_pages": sorted(set(table_pages_review)),
        "table_review_reasons": _dedupe(table_review_reasons),
        "tables": table_pages,
        "headings_count": len(headings),
        "sections_count": len(sections),
        "subsections_count": len(subsections),
        "faq_question_count": len(faq_questions),
        "policy_codes": policy_codes,
        "topic_checks": topic_checks,
        "topic_checks_passed": sum(1 for check in topic_checks if check["found"]),
        "topic_checks_total": len(topic_checks),
        "currency_encoding": currency_encoding,
        "truncated_amount_matches": truncated_matches,
        "duplicate_flagged_pages": sorted(set(duplicate_pages)),
        "duplicate_findings_count": sum(
            len((record.metadata or {}).get("duplicate_findings") or [])
            for record in records
        ),
        "warnings": warnings,
        "issues": all_issues,
    }


def _impact_assessment(documents: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Explain whether the observed warnings block or affect Phase 3."""

    currency_warnings = [
        document for document in documents if document["currency_encoding"]["defect_detected"]
    ]
    table_warnings = [
        document for document in documents if document["tables_needing_manual_review"]
    ]
    truncated = [
        document for document in documents if document["truncated_amount_matches"]
    ]
    duplicates = [
        document for document in documents if document["duplicate_flagged_pages"]
    ]
    return [
        {
            "warning": "Currency glyph extracts as capital 'I' before digits",
            "affected_documents": [document["source"] for document in currency_warnings],
            "blocks_phase_3": False,
            "affects_chunking": (
                "No - chunks preserve amounts exactly as extracted (for example "
                "'I1,00,000') and never rewrite the symbol. Financial values stay intact "
                "inside their section/table context."
            ),
            "affects_retrieval": (
                "Potentially - semantic embeddings are robust to symbol spelling, but a "
                "future lexical/query layer comparing a user's literal rupee sign against "
                "'I'-prefixed text could miss exact matches. Address with query-side "
                "awareness/reranking in a later retrieval phase; do not mutate source text."
            ),
        },
        {
            "warning": "Ambiguous tables rendered with positional Column labels",
            "affected_documents": [document["source"] for document in table_warnings],
            "blocks_phase_3": False,
            "affects_chunking": (
                "Chunking keeps each '[Table N]' block and its Row/Column field lines "
                "together (splitting only on row boundaries if a table exceeds the chunk "
                "size) and attaches section/policy metadata. It does not guess headings."
            ),
            "affects_retrieval": (
                "Yes, for answer quality on those tables: retrieved context can contain "
                "'Column 3: I5,00,0'-style values, so answers must cite the source and "
                "not present ambiguous cells as verified facts. Manual comparison with "
                "the source PDF remains required."
            ),
        },
        {
            "warning": "Truncated source amounts/labels",
            "affected_documents": [document["source"] for document in truncated],
            "blocks_phase_3": False,
            "affects_chunking": "No - truncated values are preserved verbatim, not repaired.",
            "affects_retrieval": (
                "Yes, for any question whose answer depends on those cells: the source "
                "PDF itself contains the clipped value, so retrieval cannot recover the "
                "missing digits. Surface warnings and avoid definitive answers there."
            ),
        },
        {
            "warning": "Near-duplicate / repeated boilerplate lines",
            "affected_documents": [document["source"] for document in duplicates],
            "blocks_phase_3": False,
            "affects_chunking": (
                "No - nothing is deleted or merged. Chunking keeps each FAQ question and "
                "its answer/reference together so distinct policy references are not mixed."
            ),
            "affects_retrieval": (
                "Potentially - repeated boilerplate can produce several similar chunks; "
                "top-k retrieval/reranking should consider diversity or deduplication in a "
                "later phase. Distinct policy/clause references remain in chunk text."
            ),
        },
    ]


def build_validation_report(
    inspections: Sequence[DocumentInspection],
    *,
    data_dir: str | Path,
    reports_dir: str | Path,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the Part A JSON report from Phase 2 inspections."""

    data_dir = Path(data_dir)
    reports_dir = Path(reports_dir)
    expected = {document.filename: document for document in EXPECTED_DOCUMENTS}
    expected_inspections = [
        inspection
        for inspection in inspections
        if inspection.source in expected
    ]
    # Keep expected file order even if a caller supplied inspections out of order.
    by_source = {inspection.source: inspection for inspection in expected_inspections}
    ordered = [by_source[document.filename] for document in EXPECTED_DOCUMENTS if document.filename in by_source]

    documents = [validate_document(inspection, data_dir=data_dir) for inspection in ordered]
    unexpected = [inspection.source for inspection in inspections if inspection.source not in expected]

    any_fail = any(document["status"] == "fail" for document in documents)
    any_warning = any(document["status"] == "warning" for document in documents)
    if any_fail:
        overall_status = FAIL
    elif any_warning:
        overall_status = PASS_WITH_WARNINGS
    else:
        overall_status = PASS

    processed_documents = [document for document in documents if document["openable"]]
    summary = {
        "overall_status": overall_status,
        "phase_3_may_proceed": overall_status in {PASS, PASS_WITH_WARNINGS},
        "expected_documents": len(EXPECTED_DOCUMENTS),
        "found_documents": sum(1 for document in documents if document["found"]),
        "openable_documents": sum(1 for document in documents if document["openable"]),
        "documents_passing": sum(1 for document in documents if document["status"] == "pass"),
        "documents_with_warnings": sum(
            1 for document in documents if document["status"] == "warning"
        ),
        "documents_failing": sum(1 for document in documents if document["status"] == "fail"),
        "mis_mapped_documents": sum(
            1 for document in documents if document["found"] and not document["category_match"]
        ),
        "missing_documents": [
            document["source"]
            for document in documents
            if not document["found"]
        ],
        "unexpected_pdfs": unexpected,
        "total_pages": sum(document["page_count"] for document in processed_documents),
        "pages_with_extracted_text": sum(
            document["pages_with_extracted_text"] for document in processed_documents
        ),
        "empty_pages_count": sum(
            len(document["empty_pages"]) for document in processed_documents
        ),
        "near_empty_pages_count": sum(
            len(document["near_empty_pages"]) for document in processed_documents
        ),
        "scanned_page_candidates_count": sum(
            len(document["scanned_page_candidates"]) for document in processed_documents
        ),
        "total_extracted_chars": sum(
            document["extracted_chars"] for document in processed_documents
        ),
        "total_non_whitespace_chars": sum(
            document["non_whitespace_chars"] for document in processed_documents
        ),
        "tables_found": sum(document["tables_found"] for document in processed_documents),
        "tables_needing_manual_review": sum(
            document["tables_needing_manual_review"] for document in processed_documents
        ),
        "documents_with_currency_encoding_defect": sum(
            1 for document in documents if document["currency_encoding"]["defect_detected"]
        ),
        "ascii_I_before_digit_count": sum(
            document["currency_encoding"]["ascii_I_before_digit_count"]
            for document in processed_documents
        ),
        "documents_with_truncated_amounts": sum(
            1 for document in documents if document["truncated_amount_matches"]
        ),
    }

    manual_review: list[dict[str, Any]] = []
    for document in documents:
        if document["status"] == "fail":
            manual_review.append(
                {
                    "source": document["source"],
                    "severity": "fail",
                    "pages": [],
                    "reason": "; ".join(
                        issue for issue in document["issues"] if issue not in document["warnings"]
                    )
                    or "Document failed validation.",
                }
            )
            continue
        for warning in document["warnings"]:
            review_pages = sorted(
                set(document["table_review_pages"])
                | {item["page"] for item in document["truncated_amount_matches"]}
                | set(document["duplicate_flagged_pages"])
                | set(document["empty_pages"])
                | set(document["near_empty_pages"])
            )
            manual_review.append(
                {
                    "source": document["source"],
                    "severity": "warning",
                    "pages": review_pages,
                    "reason": warning,
                }
            )

    report: dict[str, Any] = {
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "validation_scope": "Part A - dataset validation of the six supplied FinBase PDFs",
        "data_directory": str(data_dir),
        "reports_directory": str(reports_dir),
        "overall_status": overall_status,
        "phase_3_may_proceed": overall_status in {PASS, PASS_WITH_WARNINGS},
        "summary": summary,
        "documents": documents,
        "manual_review": manual_review,
        "impact_on_phase_3": _impact_assessment(documents),
        "notes": [
            "All checks are read-only; original PDFs are never modified or copied.",
            "Detected categories are computed from extracted text, not from filenames.",
            "Financial values, symbols, percentages, dates and policy codes are reported "
            "exactly as extracted; none are invented, rounded or corrected.",
            "Known source/extraction limitations are reported as warnings and do not fail "
            "an otherwise usable document; missing, empty, corrupt or mis-mapped content fails.",
            "This report validates dataset usability for chunking/embedding; it does not "
            "replace human verification of policy values against the original PDFs.",
        ],
    }
    return report


def render_validation_markdown(report: dict[str, Any]) -> str:
    """Render the Part A validation report as Markdown."""

    def md(value: Any) -> str:
        text = "" if value is None else str(value)
        return text.replace("|", "\\|").replace("\n", " ").strip()

    def pages_list(pages: Sequence[int]) -> str:
        return ", ".join(str(page) for page in pages) if pages else "none"

    summary = report["summary"]
    status = report["overall_status"]
    lines: list[str] = [
        "# FinBase Dataset Validation Report (Part A)",
        "",
        f"## Overall status: **{status}**",
        "",
        f"- Generated (UTC): {report['generated_at']}",
        f"- Data directory: `{report['data_directory']}`",
        f"- Reports directory: `{report['reports_directory']}`",
        f"- Phase 3 (chunking + embeddings) may proceed: **{'yes' if report['phase_3_may_proceed'] else 'NO'}**",
        f"- Expected / found / openable documents: {summary['expected_documents']} / "
        f"{summary['found_documents']} / {summary['openable_documents']}",
        f"- Documents passing: {summary['documents_passing']} | with warnings: "
        f"{summary['documents_with_warnings']} | failing: {summary['documents_failing']}",
        "",
        "## Summary",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| Expected PDFs | {summary['expected_documents']} |",
        f"| Found | {summary['found_documents']} |",
        f"| Openable / processed | {summary['openable_documents']} |",
        f"| Missing | {len(summary['missing_documents'])} |",
        f"| Mis-mapped (content mismatch) | {summary['mis_mapped_documents']} |",
        f"| Total pages | {summary['total_pages']} |",
        f"| Pages with extracted text | {summary['pages_with_extracted_text']} |",
        f"| Empty / near-empty / scanned candidates | {summary['empty_pages_count']} / "
        f"{summary['near_empty_pages_count']} / {summary['scanned_page_candidates_count']} |",
        f"| Extracted chars (non-whitespace) | {summary['total_extracted_chars']} "
        f"({summary['total_non_whitespace_chars']}) |",
        f"| Tables found (needing manual review) | {summary['tables_found']} "
        f"({summary['tables_needing_manual_review']}) |",
        f"| Docs with currency encoding defect | {summary['documents_with_currency_encoding_defect']} |",
        f"| `I`-before-digit amount occurrences | {summary['ascii_I_before_digit_count']} |",
        f"| Docs with truncated amount values | {summary['documents_with_truncated_amounts']} |",
        "",
        "## Per-PDF results",
        "",
        "| File | Detected category (content) | Pages | Extracted chars | Extraction status | Table status | Empty/suspicious pages | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for document in report["documents"]:
        lines.append(
            "| "
            + " | ".join(
                md(value)
                for value in (
                    f"`{document['source']}`",
                    f"`{document['detected_category'] or 'undetected'}`",
                    document["page_count"],
                    document["extracted_chars"],
                    f"{document['extraction_status']}"
                    + ("" if document["processed_ok"] else " (errors)"),
                    f"{document['table_status']} "
                    f"({document['tables_extracted']}/{document['tables_found']} extracted, "
                    f"{document['tables_needing_manual_review']} review)",
                    f"empty {pages_list(document['empty_pages'])}; "
                    f"suspicious {pages_list(document['suspicious_pages'])}",
                    document["status"].upper(),
                )
            )
            + " |"
        )

    lines += ["", "## Per-PDF details", ""]
    for document in report["documents"]:
        lines += [f"### `{document['source']}` - {document['status'].upper()}", ""]
        if not document["found"]:
            lines += [
                f"- Expected title/category: {document['expected_title']} / "
                f"`{document['expected_category']}`",
                "- File: **missing**",
                "- Status: **FAIL** - Phase 3 must not proceed until this file is supplied.",
                "",
            ]
            continue
        enc = document["currency_encoding"]
        lines += [
            f"- Expected title/category: {document['expected_title']} / "
            f"`{document['expected_category']}`",
            f"- Detected title (page 1): {document['detected_title'] or '[not identified]'}",
            f"- Detected category (from content): `{document['detected_category']}` - match: "
            f"**{'yes' if document['category_match'] else 'NO'}**",
            f"- File: {document['file']['size_bytes']} bytes, PDF header "
            f"`{document['file']['pdf_header']}`, SHA-256 `{document['file']['sha256']}`",
            f"- Openable: {'yes' if document['openable'] else 'no'} | encrypted: "
            f"{'yes' if document['encrypted'] else 'no'} | pages: {document['page_count']} | "
            f"pages with text: {document['pages_with_extracted_text']}",
            f"- Extracted chars: {document['extracted_chars']} (non-whitespace: "
            f"{document['non_whitespace_chars']})",
            f"- Extraction status: `{document['extraction_status']}` | processed cleanly: "
            f"{'yes' if document['processed_ok'] else 'no'}",
            f"- Empty / near-empty / scanned / suspicious pages: "
            f"{pages_list(document['empty_pages'])} / {pages_list(document['near_empty_pages'])} / "
            f"{pages_list(document['scanned_page_candidates'])} / "
            f"{pages_list(document['suspicious_pages'])}",
            f"- Tables: {document['tables_found']} found, {document['tables_extracted']} extracted, "
            f"{document['tables_needing_manual_review']} need manual review "
            f"(status: `{document['table_status']}`; pages with tables: "
            f"{pages_list(document['pages_with_tables'])})",
            f"- Headings/sections/subsections/FAQ questions: {document['headings_count']} / "
            f"{document['sections_count']} / {document['subsections_count']} / "
            f"{document['faq_question_count']}",
            f"- Policy/reference codes seen: {', '.join(f'`{code}`' for code in document['policy_codes']) or 'none'}",
            f"- Currency encoding: literal rupee sign count = {enc['rupee_sign_u20b9_count']}; "
            f"standalone 'I' before digits = {enc['ascii_I_before_digit_count']}; "
            f"defect detected = **{'yes' if enc['defect_detected'] else 'no'}**",
            "",
            f"Topic checks passed: **{document['topic_checks_passed']} / {document['topic_checks_total']}**",
            "",
        ]
        if document["topic_checks"]:
            lines += [
                "| Check | Found | Evidence matches | Pages | Sample evidence |",
                "| --- | --- | --- | --- | --- |",
            ]
            for check in document["topic_checks"]:
                lines.append(
                    "| "
                    + " | ".join(
                        md(value)
                        for value in (
                            check["name"],
                            "yes" if check["found"] else "NO",
                            check["evidence_count"],
                            pages_list(check["pages"]),
                            check["sample_excerpt"] or "-",
                        )
                    )
                    + " |"
                )
            lines.append("")
        if document["table_review_reasons"]:
            lines += ["Table items for manual review:", ""]
            lines += [f"- {reason}" for reason in document["table_review_reasons"]]
            lines.append("")
        if document["truncated_amount_matches"]:
            lines += [
                "Truncated amount-like values preserved as-is:",
                "",
            ]
            for item in document["truncated_amount_matches"][:20]:
                lines.append(
                    f"- page {item['page']}: `{item['value']}` - ...{item['snippet']}..."
                )
            if len(document["truncated_amount_matches"]) > 20:
                lines.append(
                    f"- ... and {len(document['truncated_amount_matches']) - 20} more "
                    "(see JSON report)."
                )
            lines.append("")
        lines += ["Issues / warnings:", ""]
        if document["issues"]:
            lines += [f"- {issue}" for issue in document["issues"]]
        else:
            lines.append("- None.")
        lines.append("")

    lines += [
        "## Warnings, manual review and impact on Phase 3",
        "",
        "| Warning | Affected documents | Blocks Phase 3? | Chunking | Retrieval |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in report["impact_on_phase_3"]:
        lines.append(
            "| "
            + " | ".join(
                md(value)
                for value in (
                    item["warning"],
                    ", ".join(f"`{name}`" for name in item["affected_documents"]) or "-",
                    "yes" if item["blocks_phase_3"] else "no",
                    item["affects_chunking"],
                    item["affects_retrieval"],
                )
            )
            + " |"
        )
    lines += [
        "",
        "### Decision",
        "",
        (
            "All six expected PDFs are present, open cleanly without encryption/corruption, "
            "contain extractable text and financial tables, and their actual content matches "
            "the expected topics. The warnings above are source/extraction limitations that "
            "need manual review but do not prevent chunking or embedding, so the dataset "
            "status is **PASS WITH WARNINGS** and Phase 3 may proceed. No extracted value "
            "was rewritten or 'corrected' during validation."
            if status == PASS_WITH_WARNINGS
            else (
                "All six expected PDFs are present, usable and content-matched with no warnings."
                if status == PASS
                else "Validation FAILED. Phase 3 must not start until every failing item "
                "above is resolved (missing, corrupt/unreadable, empty, mis-mapped or "
                "seriously damaged source PDFs)."
            )
        ),
        "",
        "## Previews for manual inspection",
        "",
        (
            f"Short text previews are written under "
            f"`{report['reports_directory']}/{VALIDATION_PREVIEW_DIR_NAME}/`. "
            "They contain extracted policy text and are gitignored."
        ),
        "",
        "## Reproduce",
        "",
        "```powershell",
        "cd backend",
        ".venv\\Scripts\\python.exe -m app.scripts.validate_dataset --data-dir ..\\pdfs",
        "```",
        "",
        "## Notes",
        "",
    ]
    lines += [f"- {note}" for note in report["notes"]]
    lines.append("")
    return "\n".join(lines)


def _short_preview(inspection: DocumentInspection, document: dict[str, Any], limit: int = 5000) -> str:
    """Build a bounded preview: header, topic evidence excerpts and flagged pages."""

    lines: list[str] = [
        f"Source: {inspection.source}",
        f"Expected title/category: {inspection.title} / {inspection.category}",
        f"Detected category (content): {document['detected_category']}",
        f"Status: {document['status'].upper()}",
        f"Pages: {document['page_count']} | extracted chars: {document['extracted_chars']}",
        f"Tables: {document['tables_found']} found, {document['tables_extracted']} extracted, "
        f"{document['tables_needing_manual_review']} need manual review",
        "",
    ]
    if not document["found"] or not inspection.records:
        lines.append("[no extractable content]")
        return "\n".join(lines).rstrip() + "\n"

    first_page = next((record for record in inspection.records if record.page == 1), None)
    if first_page is not None:
        lines += ["=" * 72, "PAGE 1 - TOP (short preview)", "=" * 72]
        lines.append((first_page.text or "")[:1500])
        lines.append("")

    if document["topic_checks"]:
        lines += ["=" * 72, "TOPIC EVIDENCE EXCERPTS", "=" * 72]
        for check in document["topic_checks"]:
            status = "found" if check["found"] else "MISSING"
            lines.append(f"- {check['name']} [{status}] pages {check['pages']}")
            if check["sample_excerpt"]:
                lines.append(f"  > {check['sample_excerpt'][:260]}")
        lines.append("")

    flagged_pages = sorted(
        set(document["table_review_pages"])
        | {item["page"] for item in document["truncated_amount_matches"]}
    )
    if flagged_pages:
        lines += ["=" * 72, "FLAGGED TABLE / VALUE PAGES (short excerpts)", "=" * 72]
        for page_number in flagged_pages[:6]:
            record = next(
                (item for item in inspection.records if item.page == page_number), None
            )
            if record is None:
                continue
            lines.append(f"--- page {page_number} ---")
            lines.append((record.text or "")[:700])
            lines.append("")

    text = "\n".join(lines).rstrip() + "\n"
    if len(text) > limit:
        text = text[: limit - 40].rstrip() + "\n...[preview truncated]\n"
    return text


def write_validation_previews(
    inspections: Sequence[DocumentInspection],
    documents: Sequence[dict[str, Any]],
    reports_dir: str | Path,
) -> list[dict[str, str]]:
    """Write one short preview per processed expected PDF."""

    previews_dir = Path(reports_dir) / VALIDATION_PREVIEW_DIR_NAME
    previews_dir.mkdir(parents=True, exist_ok=True)
    for old_preview in previews_dir.glob("*.preview.txt"):
        old_preview.unlink()
    by_source = {inspection.source: inspection for inspection in inspections}
    written: list[dict[str, str]] = []
    for document in documents:
        if not document["found"] or document["source"] not in by_source:
            continue
        inspection = by_source[document["source"]]
        if not inspection.records:
            continue
        preview_file = previews_dir / f"{Path(document['source']).stem}.preview.txt"
        preview_file.write_text(
            _short_preview(inspection, document), encoding="utf-8", newline="\n"
        )
        written.append(
            {
                "source": document["source"],
                "preview": f"{VALIDATION_PREVIEW_DIR_NAME}/{preview_file.name}",
            }
        )
    return written


def run_validation(
    data_dir: str | Path,
    reports_dir: str | Path,
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Run Phase 2 inspection + Part A validation and write JSON/MD/previews."""

    data_dir = Path(data_dir)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    inspections = inspect_documents(data_dir)
    report = build_validation_report(
        inspections,
        data_dir=data_dir,
        reports_dir=reports_dir,
        generated_at=generated_at,
    )
    previews = write_validation_previews(inspections, report["documents"], reports_dir)
    report["artifacts"] = {
        "json_report": VALIDATION_JSON_NAME,
        "markdown_report": VALIDATION_MARKDOWN_NAME,
        "previews_directory": VALIDATION_PREVIEW_DIR_NAME,
        "previews": previews,
    }
    json_path = reports_dir / VALIDATION_JSON_NAME
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    markdown_path = reports_dir / VALIDATION_MARKDOWN_NAME
    markdown_path.write_text(
        render_validation_markdown(report), encoding="utf-8", newline="\n"
    )
    return report
