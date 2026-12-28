"""Tests for Phase 3 section-aware chunking and local embeddings.

All chunking and embedding unit tests use synthetic text, hand-built
``DocumentRecord``/``ExtractedTable`` fixtures and a deterministic in-process
fake embedding model, so they need no PDFs, no network and no model download.
A single opt-in integration test exercises the six supplied PDFs when present.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.schemas.chunk_schema import ChunkConfig, ChunkCorpusStats, ChunkRecord
from app.schemas.document_schema import DocumentRecord, ExtractedTable
from app.services import embedding_service as embedding_module
from app.services.chunking import (
    chunk_documents,
    chunk_records,
    chunk_statistics,
    read_chunks_jsonl,
    write_chunks_jsonl,
)
from app.services.embedding_service import (
    EmbeddingError,
    EmbeddingInputError,
    EmbeddingService,
    clear_embedding_service_cache,
    get_embedding_service,
    read_embeddings,
    validate_embeddings,
    write_embeddings,
)
from app.services.preprocessing import render_table_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = PROJECT_ROOT / "pdfs"
EXPECTED_PDFS = tuple(f"sample_{index}.pdf" for index in range(1, 7))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _record(
    text: str,
    page: int = 1,
    *,
    source: str = "sample_1.pdf",
    category: str | None = "fixed_deposits_wealth",
    policy_reference: str | None = None,
    section: str | None = None,
    metadata: dict | None = None,
) -> DocumentRecord:
    return DocumentRecord(
        text=text,
        source=source,
        page=page,
        category=category,  # type: ignore[arg-type]
        section=section,
        policy_reference=policy_reference,
        extraction_type="text",
        metadata=dict(metadata or {}),
    )


def _table_page(
    narrative: str,
    table: ExtractedTable,
    *,
    page: int = 1,
    source: str = "sample_1.pdf",
    category: str | None = "fixed_deposits_wealth",
    policy_reference: str | None = None,
) -> DocumentRecord:
    rendered = render_table_text(table, table_number=1)
    text = f"{narrative}\n\n{rendered}".strip() if narrative.strip() else rendered
    return _record(
        text,
        page,
        source=source,
        category=category,
        policy_reference=policy_reference,
        metadata={"tables": [table.model_dump(mode="json")]},
    )


class _FakeEmbeddingModel:
    """Deterministic stand-in for a SentenceTransformer model."""

    def __init__(
        self,
        dimension: int = 4,
        *,
        transform=None,
    ) -> None:
        self.dimension = dimension
        self.transform = transform
        self.calls: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(
        self,
        sentences,
        *,
        batch_size: int = 32,
        convert_to_numpy: bool = True,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        batch = list(sentences)
        self.calls.append(batch)
        vectors = np.zeros((len(batch), self.dimension), dtype=np.float32)
        for row, text in enumerate(batch):
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            for column in range(self.dimension):
                vectors[row, column] = (digest[column] + 1) / 256.0
        if normalize_embeddings:
            vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        if self.transform is not None:
            vectors = self.transform(vectors)
        return vectors


def _chunked_text(chunk: ChunkRecord) -> str:
    return chunk.text


# ---------------------------------------------------------------------------
# Chunking: sections, metadata, FAQ, front matter
# ---------------------------------------------------------------------------


def test_normal_section_chunking_preserves_metadata_and_separates_sections() -> None:
    text = (
        "FinBase Synthetic Fixed Deposit Guide\n\n"
        "Document Code: SYN-POL-FDW-2026-V1\n\n"
        "Table of Contents\n1. Fixed Deposit Basics\n2. Premature Withdrawal\n\n"
        "Section 1: Fixed Deposit Basics\n\n"
        "Fixed deposits earn 7.25% p.a. for a tenure of 2 years.\n\n"
        "Section 2: Premature Withdrawal\n\n"
        "Premature withdrawal attracts a penalty of 0.50%."
    )
    record = _record(text, policy_reference="SYN-POL-FDW-2026-V1", section="Section 2: Premature Withdrawal")
    chunks = chunk_records([record])
    assert chunks

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.source == "sample_1.pdf"
        assert chunk.category == "fixed_deposits_wealth"
        assert chunk.page_number == 1
        assert chunk.policy_reference == "SYN-POL-FDW-2026-V1"
        assert len(chunk.text) == chunk.char_count <= 700
        assert chunk.chunk_id.startswith("chk_")

    front = [chunk for chunk in chunks if "FinBase Synthetic Fixed Deposit Guide" in chunk.text]
    assert len(front) == 1
    assert front[0].section is None
    assert "7.25% p.a." not in front[0].text
    assert "Premature withdrawal attracts" not in front[0].text

    section_one = [chunk for chunk in chunks if "7.25% p.a." in chunk.text]
    section_two = [chunk for chunk in chunks if "penalty of 0.50%" in chunk.text]
    assert len(section_one) == 1 and len(section_two) == 1
    assert section_one[0].section == "Section 1: Fixed Deposit Basics"
    assert section_two[0].section == "Section 2: Premature Withdrawal"
    assert "Fixed deposits earn" not in section_two[0].text
    assert "Section 2: Premature Withdrawal" not in section_one[0].text
    # The heading is packed with the first paragraph of its own section.
    assert "Section 1: Fixed Deposit Basics" in section_one[0].text
    assert "Section 2: Premature Withdrawal" in section_two[0].text

    # Deterministic: repeating chunking yields identical IDs, order and text.
    assert [c.model_dump() for c in chunk_records([record])] == [c.model_dump() for c in chunks]


def test_subsection_headings_are_tracked_without_mixing_sections() -> None:
    text = (
        "Section 2: Loan Eligibility\n\n"
        "2.1 Salaried Applicants\n\n"
        "Minimum net monthly income is I25,000 for salaried applicants.\n\n"
        "2.2 Self-Employed Applicants\n\n"
        "Self-employed applicants need two years of ITR documents.\n\n"
        "Section 3: Repayment\n\n"
        "EMI is debited on the fifth of each month."
    )
    chunks = chunk_records([_record(text, category="personal_loans", source="sample_5.pdf")])

    salaried = next(c for c in chunks if "I25,000" in c.text)
    self_employed = next(c for c in chunks if "ITR documents" in c.text)
    emi = next(c for c in chunks if "fifth of each month" in c.text)

    assert salaried.section == "Section 2: Loan Eligibility"
    assert salaried.subsection == "2.1 Salaried Applicants"
    assert self_employed.section == "Section 2: Loan Eligibility"
    assert self_employed.subsection == "2.2 Self-Employed Applicants"
    assert emi.section == "Section 3: Repayment"
    assert emi.subsection is None
    assert "I25,000" not in self_employed.text
    assert "ITR documents" not in salaried.text


def test_faq_questions_are_isolated_and_keep_their_answer_and_reference() -> None:
    text = (
        "Section 3: Frequently Asked Questions\n\n"
        "Q001: What is the annual fee?\n\n"
        "[Reference: SYN-POL-CC-2026-V1]\nThe annual fee is disclosed in the schedule.\n\n"
        "Q002: How is interest calculated?\n\n"
        "[Reference: SYN-POL-CC-2026-V1]\nInterest is calculated daily and billed monthly.\n\n"
        "Q003: How do I report a lost card?\n\n"
        "[Reference: SYN-POL-CC-2026-V1]\nCall the 24x7 helpline immediately."
    )
    chunks = chunk_records(
        [_record(text, category="credit_cards", source="sample_3.pdf")]
    )

    faq_one = [c for c in chunks if "Q001:" in c.text]
    faq_two = [c for c in chunks if "Q002:" in c.text]
    faq_three = [c for c in chunks if "Q003:" in c.text]
    assert len(faq_one) == len(faq_two) == len(faq_three) == 1
    assert "annual fee is disclosed" in faq_one[0].text
    assert "Interest is calculated daily" not in faq_one[0].text
    assert "Q002:" not in faq_one[0].text and "Q003:" not in faq_one[0].text
    assert "Interest is calculated daily" in faq_two[0].text
    assert "Q001:" not in faq_two[0].text
    assert "Q002:" not in faq_three[0].text
    for chunk in faq_one + faq_two + faq_three:
        assert chunk.section == "Section 3: Frequently Asked Questions"
        assert chunk.page_number == 1


def test_section_stays_active_across_pages_and_page_numbers_stay_exact() -> None:
    page_one = _record(
        "Section 1: Fixed Deposit Basics\n\nFixed deposits earn 7.25% p.a.",
        page=1,
        policy_reference="SYN-POL-FDW-2026-V1",
    )
    page_two = _record(
        "Premature withdrawal attracts a penalty of 0.50%.\n\n"
        "Section 2: Withdrawal Rules\n\nWithdrawal requests take 2 business days.",
        page=2,
    )
    # Deliberately shuffled input: chunking must restore page order.
    chunks = chunk_records([page_two, page_one])
    assert chunks

    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    penalties = next(c for c in chunks if "penalty of 0.50%" in c.text)
    assert penalties.page_number == 2
    assert penalties.section == "Section 1: Fixed Deposit Basics"
    assert penalties.policy_reference == "SYN-POL-FDW-2026-V1"
    rules = next(c for c in chunks if "Section 2: Withdrawal Rules" in c.text)
    assert rules.page_number == 2
    assert rules.section == "Section 2: Withdrawal Rules"
    assert rules.policy_reference == "SYN-POL-FDW-2026-V1"
    basics = next(c for c in chunks if "Fixed deposits earn 7.25% p.a." in c.text)
    assert basics.page_number == 1
    assert basics.section == "Section 1: Fixed Deposit Basics"


def test_missing_metadata_is_never_invented() -> None:
    record = _record(
        "An unlabelled page with a generic fee of I500 and a rate of 4.00% p.a.",
        source="custom.pdf",
        category=None,
        policy_reference=None,
    )
    chunks = chunk_records([record])
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.section is None
    assert chunk.subsection is None
    assert chunk.policy_reference is None
    assert chunk.category is None
    assert chunk.clause_references == []
    assert chunk.page_number == 1


def test_financial_values_symbols_dates_and_codes_are_preserved_verbatim() -> None:
    rupee = chr(0x20B9)
    text = (
        "Section 4: Charges and Rates\n\n"
        f"Minimum deposit is {rupee}1,000 and the legacy glyph variant is I1,25,000. "
        "Interest is 7.25% p.a. effective 01-Apr-2026 under code FB-POL-FDW-2026-V3. "
        "Penalty: I0.50% per premature withdrawal within 15 days."
    )
    chunks = chunk_records([_record(text, policy_reference="SYN-POL-FDW-2026-V1")])
    combined = "\n".join(chunk.text for chunk in chunks)
    assert f"{rupee}1,000" in combined
    assert "I1,25,000" in combined
    assert "I0.50%" in combined
    assert "7.25% p.a." in combined
    assert "01-Apr-2026" in combined
    assert "FB-POL-FDW-2026-V3" in combined
    # The legacy-encoding glyph is never silently rewritten.
    assert f"{rupee}1,25,000" not in combined
    assert any("FB-POL-FDW-2026-V3" in chunk.clause_references for chunk in chunks)


# ---------------------------------------------------------------------------
# Chunking: size limits, long sections, overlap
# ---------------------------------------------------------------------------


def test_long_section_splits_under_limit_with_bounded_overlap() -> None:
    paragraphs = [
        (
            f"Clause {index:02d} token-{index:02d} applies to deposits of I{index},00,000 "
            f"and carries a rate of {5 + index / 10:.1f}% p.a. for the chosen tenure."
        )
        for index in range(1, 15)
    ]
    text = "Section 5: Long Deposit Terms\n\n" + "\n\n".join(paragraphs)
    config = ChunkConfig(chunk_size=320, chunk_overlap=60)
    chunks = chunk_records([_record(text)], config)
    assert len(chunks) > 4

    for position, chunk in enumerate(chunks):
        assert len(chunk.text) <= config.chunk_size
        assert chunk.section == "Section 5: Long Deposit Terms"
        assert chunk.page_number == 1
        assert chunk.chunk_index == position

    combined = "\n".join(chunk.text for chunk in chunks)
    for index in range(1, 15):
        assert f"token-{index:02d}" in combined
        assert f"I{index},00,000" in combined
        assert f"{5 + index / 10:.1f}% p.a." in combined

    overlaps: list[int] = []
    for previous, following in zip(chunks, chunks[1:]):
        common = 0
        for size in range(min(len(previous.text), len(following.text), 120), 0, -1):
            if previous.text.endswith(following.text[:size]):
                common = size
                break
        overlaps.append(common)
    assert any(overlap > 0 for overlap in overlaps), "expected bounded overlap between adjacent chunks"
    assert all(overlap <= config.chunk_overlap for overlap in overlaps)
    # Overlaps start at word boundaries (never mid-token) and are plain text.
    for previous, following in zip(chunks, chunks[1:]):
        common = next(
            (
                size
                for size in range(min(len(previous.text), len(following.text), 120), 0, -1)
                if previous.text.endswith(following.text[:size])
            ),
            0,
        )
        if common and common < len(previous.text):
            assert previous.text[-common - 1].isspace()
        if common:
            assert not following.text[0].isspace()
            assert following.text[:common] == following.text[:common].strip()


def test_single_oversized_paragraph_splits_on_sentence_boundaries() -> None:
    sentences = [
        (
            f"Sentence {index:02d} explains that the fee is I{index}50 and the rate is "
            f"{index}.25% p.a. under the published schedule."
        )
        for index in range(1, 16)
    ]
    text = "Section 6: Oversized Clause\n\n" + " ".join(sentences)
    config = ChunkConfig(chunk_size=240, chunk_overlap=40)
    chunks = chunk_records([_record(text)], config)
    assert len(chunks) > 3

    for chunk in chunks:
        assert len(chunk.text) <= config.chunk_size
        assert chunk.section == "Section 6: Oversized Clause"
        assert chunk.text.rstrip().endswith("."), f"sentence cut mid-way: {chunk.text!r}"

    combined = " ".join(chunk.text for chunk in chunks)
    for index in range(1, 16):
        assert f"Sentence {index:02d}" in combined
        assert f"I{index}50" in combined
        assert f"{index}.25% p.a." in combined

    longest = 0
    for previous, following in zip(chunks, chunks[1:]):
        for size in range(min(len(previous.text), len(following.text), 80), 0, -1):
            if previous.text.endswith(following.text[:size]):
                longest = max(longest, size)
                break
    assert 0 < longest <= config.chunk_overlap


def test_zero_overlap_configuration_is_supported() -> None:
    text = "Section 7: No Overlap\n\n" + "\n\n".join(
        f"Paragraph {index} contains unique-token-{index} and value I{index}00."
        for index in range(1, 12)
    )
    config = ChunkConfig(chunk_size=180, chunk_overlap=0)
    chunks = chunk_records([_record(text)], config)
    assert len(chunks) > 2
    assert all(len(chunk.text) <= config.chunk_size for chunk in chunks)
    for chunk in chunks:
        assert chunk.section == "Section 7: No Overlap"
    for token in (f"unique-token-{index}" for index in range(1, 12)):
        assert any(token in chunk.text for chunk in chunks)


def test_invalid_chunk_config_is_rejected() -> None:
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=99)
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=8001)
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=300, chunk_overlap=300)
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=300, chunk_overlap=-1)


def test_chunk_record_rejects_invalid_shapes() -> None:
    with pytest.raises(ValueError):
        ChunkRecord(
            chunk_id="chk_x",
            text="",
            source="sample_1.pdf",
            page_number=1,
            chunk_index=0,
            char_count=0,
        )
    with pytest.raises(ValueError):
        ChunkRecord(
            chunk_id="chk_x",
            text="content",
            source="sample_1.pdf",
            page_number=0,
            chunk_index=0,
            char_count=7,
        )


# ---------------------------------------------------------------------------
# Chunking: tables
# ---------------------------------------------------------------------------


def test_long_table_splits_on_row_boundaries_and_keeps_relationships() -> None:
    rows = [
        ["7 days to 180 days", "5.50% p.a.", "6.00% p.a.", "At Maturity"],
        ["181 days to 364 days", "6.25% p.a.", "6.75% p.a.", "Quarterly Compounded"],
        ["1 year to less than 2 years", "7.50% p.a.", "8.00% p.a.", "Quarterly Compounded"],
        ["2 years to 3 years", "7.25% p.a.", "7.75% p.a.", "Quarterly Compounded"],
        ["3 years to 5 years", "7.00% p.a.", "7.50% p.a.", "Quarterly Compounded"],
        ["Above 5 years", "6.75% p.a.", "7.25% p.a.", "Quarterly Compounded"],
    ]
    table = ExtractedTable(
        index=0,
        headers=[
            "Tenure Bucket",
            "Regular Rate",
            "Senior Citizen Rate",
            "Compounding Frequency",
        ],
        rows=rows,
        header_mode="detected",
        column_count=4,
        needs_manual_review=False,
    )
    narrative = (
        "Section 4: Deposit Rate Card\n\n"
        "Rates are effective from 01-Apr-2026 and must not be altered."
    )
    record = _table_page(narrative, table)
    config = ChunkConfig(chunk_size=300, chunk_overlap=40)
    chunks = chunk_records([record], config)

    table_chunks = [chunk for chunk in chunks if "[Table 1]" in chunk.text]
    assert len(table_chunks) >= 2
    for chunk in table_chunks:
        assert len(chunk.text) <= config.chunk_size
        assert chunk.text.startswith("[Table 1]\n")
        assert chunk.section == "Section 4: Deposit Rate Card"
        assert chunk.page_number == 1
        assert "Rates are effective" not in chunk.text
        assert "Section 4: Deposit Rate Card" not in chunk.text
        # Detected headings are repeated inside every rendered row block.
        assert "Tenure Bucket:" in chunk.text
        assert "Senior Citizen Rate:" in chunk.text

    # Every row's label and its financial values remain in one chunk together.
    for row in rows:
        holders = [chunk for chunk in table_chunks if row[0] in chunk.text]
        assert len(holders) == 1, f"row split across chunks: {row[0]}"
        for value in row:
            assert value in holders[0].text
        assert "Tenure Bucket:" in holders[0].text

    # Narrative itself stays in a separate, non-table chunk.
    narrative_chunks = [chunk for chunk in chunks if "Rates are effective" in chunk.text]
    assert narrative_chunks and all("[Table 1]" not in c.text for c in narrative_chunks)


def test_ambiguous_table_keeps_positional_labels_and_truncated_values_verbatim() -> None:
    table = ExtractedTable(
        index=0,
        headers=[],
        rows=[
            ["I5,00,0", "Minimum Average Balance (MAB) Non-mainte"],
            ["I1,00,0", "Account Closure Fee (15 days to 12 month"],
        ],
        header_mode="none",
        column_count=2,
        needs_manual_review=True,
        warnings=["Column headings could not be reliably identified."],
    )
    record = _table_page(
        "Section 8: Savings Account Charges",
        table,
        source="sample_4.pdf",
        category="savings_banking",
    )
    chunks = chunk_records([record], ChunkConfig(chunk_size=700, chunk_overlap=100))
    table_chunk = next(chunk for chunk in chunks if "[Table 1]" in chunk.text)
    assert "Row 1: Column 1: I5,00,0 | Column 2: Minimum Average Balance (MAB) Non-mainte" in table_chunk.text
    assert "Row 2: Column 1: I1,00,0 | Column 2: Account Closure Fee (15 days to 12 month" in table_chunk.text
    assert table_chunk.source == "sample_4.pdf"
    assert table_chunk.category == "savings_banking"
    assert table_chunk.section == "Section 8: Savings Account Charges"


def test_table_only_page_still_produces_metadata_bearing_chunks() -> None:
    table = ExtractedTable(
        index=0,
        headers=[],
        rows=[["PAN Card", "Identity proof"], ["Aadhaar", "Address proof"]],
        header_mode="key_value",
        column_count=2,
    )
    record = _table_page("", table, category="kyc_security", policy_reference="SYN-POL-KYC-2026-V1")
    chunks = chunk_records([record])
    assert len(chunks) == 1
    assert chunks[0].text == "[Table 1]\nPAN Card: Identity proof\nAadhaar: Address proof"
    assert chunks[0].category == "kyc_security"
    assert chunks[0].policy_reference == "SYN-POL-KYC-2026-V1"


# ---------------------------------------------------------------------------
# Chunking: empty input, multi-document helpers, persistence
# ---------------------------------------------------------------------------


def test_empty_and_whitespace_records_produce_no_chunks() -> None:
    assert chunk_records([]) == []
    assert chunk_records([_record("   \n\n \t  "), _record("", page=2)]) == []
    assert chunk_documents([]) == []
    assert chunk_documents({}) == []
    stats = chunk_statistics([], 700)
    assert stats == ChunkCorpusStats(
        document_count=0,
        chunk_count=0,
        total_chars=0,
        max_chunk_chars=0,
        min_chunk_chars=0,
        chunks_truncated=0,
    )


def test_chunk_documents_chunks_each_source_independently() -> None:
    doc_a = [
        _record("Section 1: A\n\nContent A with I100.", source="sample_1.pdf", page=1),
    ]
    doc_b = [
        _record(
            "Section 1: B\n\nContent B with I200.",
            source="sample_2.pdf",
            page=1,
            category="payments_upi",
        ),
    ]
    chunks = chunk_documents({"a": doc_a, "b": doc_b})
    assert {chunk.source for chunk in chunks} == {"sample_1.pdf", "sample_2.pdf"}
    assert {chunk.chunk_id for chunk in chunks if chunk.source == "sample_1.pdf"} != {
        chunk.chunk_id for chunk in chunks if chunk.source == "sample_2.pdf"
    }
    stats = chunk_statistics(chunks, 700)
    assert stats.document_count == 2
    assert stats.chunk_count == len(chunks)
    assert stats.chunks_truncated == 0
    assert stats.max_chunk_chars <= 700


def test_persistence_is_atomic_deterministic_and_idempotent(tmp_path: Path) -> None:
    text = (
        "Section 1: Persistence\n\n"
        "Deposits earn 7.25% p.a. with a minimum of I1,000.\n\n"
        "Section 2: Charges\n\n"
        "A penalty of 0.50% applies."
    )
    chunks = chunk_records([_record(text, policy_reference="SYN-POL-FDW-2026-V1")])
    path = tmp_path / "processed" / "chunks.jsonl"
    assert write_chunks_jsonl(chunks, path) == len(chunks)
    first_bytes = path.read_bytes()
    first_mtime = path.stat().st_mtime_ns

    # Reprocessing the same records replaces the file with identical bytes.
    assert write_chunks_jsonl(chunks, path) == len(chunks)
    assert path.read_bytes() == first_bytes
    assert path.stat().st_mtime_ns >= first_mtime

    # Duplicate chunk objects collapse by deterministic chunk_id.
    assert write_chunks_jsonl(chunks + chunks, path) == len(chunks)
    assert path.read_bytes() == first_bytes
    assert read_chunks_jsonl(path) == chunks
    assert not list(path.parent.glob("*.tmp"))

    # Every persisted line is valid JSON with the required metadata fields.
    lines = [json.loads(line) for line in first_bytes.decode("utf-8").splitlines()]
    assert len(lines) == len(chunks)
    for line in lines:
        for field in (
            "chunk_id",
            "text",
            "source",
            "category",
            "page_number",
            "section",
            "policy_reference",
            "chunk_index",
        ):
            assert field in line
    assert read_chunks_jsonl(tmp_path / "missing.jsonl") == []


# ---------------------------------------------------------------------------
# Embeddings: batching, validation, persistence, reuse
# ---------------------------------------------------------------------------


def test_embedding_service_batches_and_normalizes() -> None:
    model = _FakeEmbeddingModel(dimension=4)
    service = EmbeddingService(
        model_name="fake-local-model",
        device="cpu",
        batch_size=2,
        expected_dimension=4,
        model=model,
    )
    assert service.is_loaded
    assert service.dimension == 4

    texts = ["alpha", "beta", "gamma", "delta", "epsilon"]
    embeddings = service.embed_texts(texts)
    assert embeddings.shape == (5, 4)
    assert embeddings.dtype == np.float32
    assert np.all(np.isfinite(embeddings))
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert [len(batch) for batch in model.calls] == [2, 2, 1]
    assert [text for batch in model.calls for text in batch] == texts

    # Reuse of the same service/model instance is deterministic and ordered.
    repeated = service.embed_texts(texts)
    assert np.array_equal(repeated, embeddings)
    assert len(model.calls) == 6
    assert service.embed_query("solo query").shape == (4,)

    chunks = chunk_records([_record("Section 1: Embed\n\nEmbedding input chunk.")])
    assert service.embed_chunks(chunks).shape == (len(chunks), 4)
    with pytest.raises(EmbeddingInputError):
        service.embed_chunks([])


def test_embedding_service_is_lazy_without_a_model() -> None:
    service = EmbeddingService(expected_dimension=384)
    assert service.is_loaded is False
    assert service.load_count == 0
    assert service.dimension == 384


@pytest.mark.parametrize(
    "texts",
    [
        [],
        "a single string",
        b"bytes",
        ["valid", ""],
        ["valid", "   "],
        ["valid", 123],
        [None],
    ],
)
def test_embedding_service_rejects_invalid_input_before_inference(texts) -> None:
    model = _FakeEmbeddingModel(dimension=4)
    service = EmbeddingService(
        model_name="fake-local-model", expected_dimension=4, model=model
    )
    with pytest.raises(EmbeddingInputError):
        service.embed_texts(texts)  # type: ignore[arg-type]
    assert model.calls == []


def test_embed_query_rejects_blank_or_non_string_queries() -> None:
    service = EmbeddingService(
        model_name="fake-local-model",
        expected_dimension=4,
        model=_FakeEmbeddingModel(dimension=4),
        batch_size=1,
    )
    for invalid in ("", "   ", None, 42):
        with pytest.raises(EmbeddingInputError):
            service.embed_query(invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "transform, match",
    [
        (lambda vectors: vectors[0], "shape"),
        (lambda vectors: np.ones((vectors.shape[0], 3), dtype=np.float32), "dimension"),
        (
            lambda vectors: np.where(
                np.arange(vectors.size).reshape(vectors.shape) == 0, np.nan, vectors
            ),
            "non-finite",
        ),
        (lambda vectors: np.zeros_like(vectors), "normalised"),
        (lambda vectors: vectors * 2.0, "normalised"),
    ],
)
def test_embedding_service_detects_invalid_model_output(transform, match) -> None:
    model = _FakeEmbeddingModel(dimension=4, transform=transform)
    service = EmbeddingService(
        model_name="fake-local-model",
        expected_dimension=4,
        model=model,
    )
    with pytest.raises(EmbeddingError, match=match):
        service.embed_texts(["valid input"])


def test_embedding_service_detects_model_dimension_mismatch() -> None:
    model = _FakeEmbeddingModel(dimension=8)
    service = EmbeddingService(
        model_name="fake-local-model", expected_dimension=4, model=model
    )
    with pytest.raises(EmbeddingError, match="8"):
        service.embed_texts(["valid input"])


def test_embedding_service_rejects_invalid_configuration() -> None:
    with pytest.raises(EmbeddingInputError):
        EmbeddingService(model_name="")
    with pytest.raises(EmbeddingInputError):
        EmbeddingService(device=" ")
    with pytest.raises(EmbeddingInputError):
        EmbeddingService(batch_size=0)
    with pytest.raises(EmbeddingInputError):
        EmbeddingService(expected_dimension=0)


def test_embedding_service_singleton_is_cached_per_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict] = []

    class _SpyService:
        def __init__(self, **kwargs) -> None:
            created.append(kwargs)

    monkeypatch.setattr(embedding_module, "EmbeddingService", _SpyService)
    clear_embedding_service_cache()
    try:
        first = get_embedding_service(
            model_name="model-a",
            device="cpu",
            batch_size=4,
            expected_dimension=8,
        )
        second = get_embedding_service(
            model_name="model-a",
            device="cpu",
            batch_size=4,
            expected_dimension=8,
        )
        third = get_embedding_service(
            model_name="model-b",
            device="cpu",
            batch_size=4,
            expected_dimension=8,
        )
        assert first is second
        assert third is not first
        assert len(created) == 2
    finally:
        clear_embedding_service_cache()


def test_validate_embeddings_and_persistence_roundtrip(tmp_path: Path) -> None:
    service = EmbeddingService(
        model_name="fake-local-model",
        expected_dimension=4,
        model=_FakeEmbeddingModel(dimension=4),
        batch_size=2,
    )
    chunks = chunk_records(
        [
            _record(
                "Section 1: Embed\n\nFirst persisted chunk with I100.\n\n"
                "Section 2: Second\n\nSecond persisted chunk with I200."
            )
        ]
    )
    embeddings = service.embed_chunks(chunks)
    output_dir = tmp_path / "processed"
    manifest = write_embeddings(
        chunks,
        embeddings,
        output_dir,
        model_name="fake-local-model",
        dimension=4,
    )
    assert manifest.chunk_count == len(chunks)
    assert manifest.dimension == 4
    assert manifest.normalized is True
    assert manifest.chunk_ids == [chunk.chunk_id for chunk in chunks]
    assert (output_dir / "embeddings.npz").is_file()
    assert (output_dir / "embedding_manifest.json").is_file()

    loaded, chunk_ids, loaded_manifest = read_embeddings(output_dir)
    assert loaded.shape == embeddings.shape
    assert loaded.dtype == np.float32
    assert np.allclose(loaded, embeddings)
    assert chunk_ids == manifest.chunk_ids
    assert loaded_manifest["embedding_model"] == "fake-local-model"
    assert loaded_manifest["dimension"] == 4
    assert loaded_manifest["chunk_count"] == len(chunks)


def test_embedding_persistence_rejects_inconsistent_arrays(tmp_path: Path) -> None:
    chunks = chunk_records([_record("Section 1: Embed\n\nSome content for persistence.")])
    valid = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(EmbeddingError):
        validate_embeddings(np.asarray([1.0, 0.0, 0.0, 0.0]), normalized=False)
    with pytest.raises(EmbeddingError):
        validate_embeddings(np.zeros((0, 4), dtype=np.float32), normalized=False)
    with pytest.raises(EmbeddingError):
        validate_embeddings(valid, expected_dimension=8, normalized=False)
    with pytest.raises(EmbeddingError):
        validate_embeddings(valid * 2.0, normalized=True)
    with pytest.raises(EmbeddingError):
        validate_embeddings(
            np.asarray([[np.nan, 0.0, 0.0, 0.0]], dtype=np.float32), normalized=False
        )
    with pytest.raises(EmbeddingError):
        write_embeddings(
            chunks,
            np.zeros((0, 4), dtype=np.float32),
            tmp_path / "out",
            model_name="fake-local-model",
            dimension=4,
        )
    with pytest.raises(EmbeddingError):
        write_embeddings(
            chunks,
            np.vstack([valid, valid]),
            tmp_path / "out",
            model_name="fake-local-model",
            dimension=4,
        )
    with pytest.raises(EmbeddingError):
        write_embeddings(
            chunks + chunks,
            np.vstack([valid, valid]),
            tmp_path / "out",
            model_name="fake-local-model",
            dimension=4,
        )
    with pytest.raises(EmbeddingError):
        read_embeddings(tmp_path / "missing")


# ---------------------------------------------------------------------------
# Integration test against the six supplied PDFs (skipped when absent)
# ---------------------------------------------------------------------------


def _pdfs_available() -> bool:
    return all((PDF_DIR / name).is_file() for name in EXPECTED_PDFS)


@pytest.mark.skipif(
    not _pdfs_available(),
    reason=f"Supplied FinBase PDFs not found under {PDF_DIR}",
)
def test_integration_real_six_pdf_corpus_chunking_and_embeddings() -> None:
    from app.services.chunking import chunk_statistics as statistics_for
    from app.services.document_inspector import inspect_documents
    from app.services.metadata import EXPECTED_DOCUMENTS

    inspections = inspect_documents(PDF_DIR)
    by_source = {inspection.source: inspection for inspection in inspections}
    config = ChunkConfig(chunk_size=700, chunk_overlap=100)
    all_chunks: list[ChunkRecord] = []
    per_source_chunks: dict[str, int] = {}

    for expected in EXPECTED_DOCUMENTS:
        inspection = by_source[expected.filename]
        assert inspection.found, expected.filename
        assert inspection.processed_ok, expected.filename
        chunks = chunk_records(inspection.records, config)
        per_source_chunks[expected.filename] = len(chunks)
        assert chunks, f"no chunks produced for {expected.filename}"
        pages = {record.page for record in inspection.records}
        for chunk in chunks:
            assert chunk.source == expected.filename
            assert chunk.category == expected.category
            assert chunk.page_number in pages
            assert len(chunk.text) == chunk.char_count <= config.chunk_size
            assert chunk.chunk_id.startswith("chk_")
        all_chunks.extend(chunks)

    assert set(per_source_chunks) == set(EXPECTED_PDFS)
    stats = statistics_for(all_chunks, config.chunk_size)
    assert stats.document_count == 6
    assert stats.chunk_count == len(all_chunks)
    assert stats.chunks_truncated == 0
    assert len({chunk.chunk_id for chunk in all_chunks}) == len(all_chunks)

    # The known source currency-glyph quirk is preserved, never rewritten.
    joined = "\n".join(chunk.text for chunk in all_chunks)
    assert chr(0x20B9) not in joined
    assert "I1,00,000" in joined or "I5,00,0" in joined or "I1,00,0" in joined
    # Tables appear as isolated chunks that start with their own marker.
    table_chunks = [chunk for chunk in all_chunks if chunk.text.startswith("[Table ")]
    assert table_chunks
    assert all(chunk.text.split("\n", 1)[0].startswith("[Table ") for chunk in table_chunks)

    # Embeddings: use persisted real artifacts when present, otherwise skip the
    # real model call unless the model is already cached locally.
    manifest_path = Settings().processed_data_dir / "embedding_manifest.json"
    if manifest_path.is_file():
        persisted = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert persisted["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert persisted["dimension"] == 384
        assert persisted["chunk_count"] == len(all_chunks)
        embeddings, chunk_ids, _ = read_embeddings(manifest_path.parent)
        assert embeddings.shape == (len(all_chunks), 384)
        assert chunk_ids == [chunk.chunk_id for chunk in all_chunks]
    else:
        pytest.skip(
            "Real artifacts not built yet; run python -m app.scripts.build_chunks "
            "before running the full integration verification."
        )
