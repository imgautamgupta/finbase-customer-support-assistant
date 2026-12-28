"""Phase 5 semantic retrieval tests.

Covers query preparation, quality-aware ranking/filtering, duplicate handling,
ChromaDB-backed retrieval over a temporary synthetic index, the FastAPI route,
and a read-only integration check against the real indexed corpus.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import BACKEND_DIR, Settings, load_settings
from app.main import create_app
from app.schemas.chunk_schema import ChunkRecord
from app.schemas.retrieval_schema import RetrievalRequest
from app.services.embedding_service import EmbeddingService
from app.services.answer_generation_service import assess_evidence
from app.services.evidence_classification import classify_non_supporting
from app.services.query_preparation import (
    QueryPreparationError,
    compose_followup_query,
    expand_query_variants,
    normalize_query,
)
from app.services.retrieval_service import (
    RetrievalIndexUnavailableError,
    RetrievalInputError,
    RetrievalService,
)
from app.services.vector_store import (
    FLAG_AMBIGUOUS_TABLE,
    FLAG_CURRENCY_GLYPH,
    FLAG_SUSPICIOUS_TEXT_PAGE,
    FLAG_TRUNCATED_AMOUNT,
    DocumentQualityFindings,
    VectorStoreService,
    build_chunk_metadata,
    chunk_content_type,
)

DIM = 384
REAL_DB_DIR = BACKEND_DIR / "data" / "chroma_db"
REAL_COLLECTION = "finbase_policy_chunks"


def _vec(axis: int, *, sign: float = 1.0, dim: int = DIM) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    vector[axis] = sign
    return vector


def _unit(values: dict[int, float], *, dim: int = DIM) -> list[float]:
    vector = np.zeros(dim, dtype=np.float32)
    for index, value in values.items():
        vector[index] = value
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise AssertionError("test vector must not be zero")
    return (vector / norm).astype(np.float32).tolist()


class FakeEmbeddingService:
    """Deterministic query embedder; no model download or network access."""

    def __init__(self, mapping: dict[str, list[float]], *, default: list[float] | None = None):
        self.mapping = mapping
        self.default = default or _unit({0: 1.0})
        self.calls: list[str] = []
        self.model_name = "fake-embedding-model"
        self.dimension = DIM

    def embed_query(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            from app.services.embedding_service import EmbeddingInputError

            raise EmbeddingInputError("query must be a non-empty string.")
        self.calls.append(query)
        vector = self.mapping.get(query, self.default)
        return np.asarray(vector, dtype=np.float32)


def _chunk(
    *,
    chunk_id: str,
    source: str,
    page_number: int,
    text: str,
    category: str,
    chunk_index: int = 0,
    section: str | None = None,
    subsection: str | None = None,
    policy_reference: str | None = None,
    clause_references: list[str] | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        source=source,
        page_number=page_number,
        section=section,
        subsection=subsection,
        policy_reference=policy_reference,
        clause_references=clause_references or [],
        chunk_index=chunk_index,
        char_count=len(text),
        category=category,  # type: ignore[arg-type]
        text=text,
    )


def _write_chunks_jsonl(path: Path, chunks: list[ChunkRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.model_dump(mode="json"), ensure_ascii=False) + "\n")


def _seed_collection(
    *,
    tmp_path: Path,
    chunks: list[ChunkRecord],
    embeddings: list[list[float]],
    findings: dict[str, dict] | None = None,
    collection_name: str = "retrieval_test_chunks",
) -> Path:
    assert len(chunks) == len(embeddings)
    db_dir = tmp_path / "chroma_db"
    processed_dir = tmp_path / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    _write_chunks_jsonl(processed_dir / "chunks.jsonl", chunks)

    import chromadb
    from chromadb.config import Settings as ChromaSettings

    client = chromadb.PersistentClient(
        path=str(db_dir),
        settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [chunk.chunk_id for chunk in chunks]
    documents = [chunk.text for chunk in chunks]
    metadatas = []
    for chunk in chunks:
        finding = (findings or {}).get(chunk.source, {})
        doc_flags = set(finding.get("flags", []))
        page_flags = list(finding.get("pages", {}).get(chunk.page_number, []))
        import re as _re
        table_match = _re.search(r"\[Table\s+(\d+)\]", chunk.text)
        table_idx = int(table_match.group(1)) if table_match else 0
        finding_obj = DocumentQualityFindings(
            source=chunk.source,
            status="warning" if (doc_flags or page_flags) else "ok",
            suspicious_pages=frozenset(
                {chunk.page_number} if FLAG_SUSPICIOUS_TEXT_PAGE in page_flags else set()
            ),
            ambiguous_tables=frozenset(
                {(chunk.page_number, table_idx)} if FLAG_AMBIGUOUS_TABLE in (doc_flags | set(page_flags)) else set()
            ),
            truncated_amounts=tuple(
                [(chunk.page_number, "I5,00,0")] if FLAG_TRUNCATED_AMOUNT in (doc_flags | set(page_flags)) else []
            ),
            currency_glyph_defect=FLAG_CURRENCY_GLYPH in doc_flags,
        )
        metadata = build_chunk_metadata(chunk, finding_obj)
        # Keep content_type aligned with our chunk text heuristic.
        metadata["content_type"] = chunk_content_type(chunk)
        metadatas.append(metadata)
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    return db_dir


def _settings_for_db(db_dir: Path, **overrides) -> Settings:
    base = dict(
        chroma_db_dir=db_dir,
        chroma_collection_name=overrides.pop("chroma_collection_name", "retrieval_test_chunks"),
        embedding_model="fake-embedding-model",
        embedding_dimension=DIM,
        retrieval_top_k=overrides.pop("retrieval_top_k", 5),
        retrieval_min_relevance=overrides.pop("retrieval_min_relevance", 0.35),
        retrieval_max_distance=overrides.pop("retrieval_max_distance", None),
        retrieval_candidate_pool_size=overrides.pop("retrieval_candidate_pool_size", 20),
        retrieval_flagged_penalty=overrides.pop("retrieval_flagged_penalty", 0.02),
        retrieval_duplicate_threshold=overrides.pop("retrieval_duplicate_threshold", 0.92),
    )
    base.update(overrides)
    return Settings(**base)


# ---------------------------------------------------------------------------
# Query preparation
# ---------------------------------------------------------------------------


def test_normalize_query_trims_collapses_and_preserves_financial_tokens() -> None:
    raw = "  What   is I5,00,000\u200b limit\tfor  UPI?  "
    assert normalize_query(raw) == "What is I5,00,000 limit for UPI?"


def test_normalize_query_rejects_empty_and_overlong() -> None:
    with pytest.raises(QueryPreparationError, match="empty"):
        normalize_query("   \n\t  ")
    with pytest.raises(QueryPreparationError, match="at most"):
        normalize_query("a" * 50, max_chars=10)


def test_compose_followup_query_is_explicit_and_stateless() -> None:
    assert compose_followup_query("What about senior citizens?") == "What about senior citizens?"
    composed = compose_followup_query("What about senior citizens?", "FD interest rates")
    assert composed == "FD interest rates What about senior citizens?"
    # No stored memory / no rewriting of the original question content.
    assert compose_followup_query("  same  question  ") == "same question"


# ---------------------------------------------------------------------------
# Retrieval core (synthetic temp Chroma)
# ---------------------------------------------------------------------------


def _base_corpus() -> list[ChunkRecord]:
    return [
        _chunk(
            chunk_id="fd_rate_clean",
            source="sample_1.pdf",
            page_number=11,
            section="3. FAQ",
            policy_reference="FINBASE-WLTH-001",
            clause_references=["WLTH-POL-021"],
            chunk_index=0,
            category="fixed_deposits_wealth",
            text=(
                "Q021: What is the interest rate for senior citizens on a 1-year Fixed Deposit? "
                "Senior citizens (aged 60 and above) receive an extra 0.50% p.a. over the regular "
                "rate of 7.50% p.a., earning an effective rate of 8.00% p.a. on a 1 to 2-year FD."
            ),
        ),
        _chunk(
            chunk_id="upi_refund_clean",
            source="sample_2.pdf",
            page_number=7,
            section="3. FAQ",
            policy_reference="FINBASE-PAY-001",
            clause_references=["UPI-POL-001"],
            chunk_index=1,
            category="payments_upi",
            text=(
                "Q001: What happens if my UPI transaction fails but money is debited? "
                "If a UPI transaction fails but the amount is debited, the amount is auto-reversed "
                "to the source account within T+1 business days as per NPCI guidelines."
            ),
        ),
        _chunk(
            chunk_id="credit_markup_clean",
            source="sample_3.pdf",
            page_number=2,
            section="1. Fees and Charges Schedule",
            policy_reference="FINBASE-CC-001",
            clause_references=[],
            chunk_index=2,
            category="credit_cards",
            text=(
                "Foreign Currency Markup: The markup is 3.50% for the FinBase Platinum Card and 2.00% "
                "for the FinBase Luxe Card on all international transactions."
            ),
        ),
        _chunk(
            chunk_id="ambiguous_table",
            source="sample_3.pdf",
            page_number=6,
            section="3. FAQ",
            policy_reference="FINBASE-CC-001",
            clause_references=["CC-POL-001"],
            chunk_index=3,
            category="credit_cards",
            text=(
                "[Table 1] Row 1: Fee Type: Forex Markup | Value: 3.50%/2.00% | Reference: CC-OPS-001 "
                "Row 2: Fee Type: Annual Fee | Value: I0/I5,000"
            ),
        ),
        _chunk(
            chunk_id="truncated_amount",
            source="sample_4.pdf",
            page_number=9,
            section="1. Account Fees and Limits",
            policy_reference="FINBASE-SAV-001",
            clause_references=[],
            chunk_index=4,
            category="savings_banking",
            text=(
                "[Table 1] Contactless Tap limit is I5,00,0 monthly cap I25,000. "
                "Cash Deposit Partner limit is I50,000."
            ),
        ),
        _chunk(
            chunk_id="offtopic_noise",
            source="sample_6.pdf",
            page_number=3,
            section="2. Troubleshooting & Grievance Redressal",
            policy_reference="FINBASE-KYC-001",
            clause_references=[],
            chunk_index=5,
            category="kyc_security",
            text="Video KYC agent availability and biometric liveness checks are described here.",
        ),
    ]


def _base_embeddings() -> list[list[float]]:
    return [
        _unit({10: 1.0}),  # fd_rate_clean
        _unit({20: 1.0}),  # upi_refund_clean
        _unit({30: 1.0}),  # credit_markup_clean
        _unit({30: 0.85, 31: 0.15}),  # ambiguous_table (close to credit query)
        _unit({40: 1.0}),  # truncated_amount
        _unit({50: 1.0}),  # offtopic_noise
    ]


def _base_findings() -> dict[str, dict]:
    return {
        "sample_3.pdf": {
            "flags": [FLAG_CURRENCY_GLYPH, FLAG_AMBIGUOUS_TABLE, FLAG_SUSPICIOUS_TEXT_PAGE],
            "pages": {6: [FLAG_CURRENCY_GLYPH, FLAG_AMBIGUOUS_TABLE, FLAG_SUSPICIOUS_TEXT_PAGE]},
        },
        "sample_4.pdf": {
            "flags": [FLAG_CURRENCY_GLYPH, FLAG_SUSPICIOUS_TEXT_PAGE, FLAG_TRUNCATED_AMOUNT],
            "pages": {9: [FLAG_CURRENCY_GLYPH, FLAG_SUSPICIOUS_TEXT_PAGE, FLAG_TRUNCATED_AMOUNT]},
        },
        "sample_6.pdf": {
            "flags": [FLAG_CURRENCY_GLYPH],
            "pages": {},
        },
    }


def test_relevant_question_returns_semantically_appropriate_chunk(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    service = RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=FakeEmbeddingService({"What is the senior citizen FD rate?": _unit({10: 1.0})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="What is the senior citizen FD rate?", top_k=3)

    assert response.relevant_evidence_found is True
    assert response.results[0].chunk_id == "fd_rate_clean"
    assert response.results[0].source == "sample_1.pdf"
    assert response.results[0].page_number == 11
    assert "sample_1.pdf" in response.results[0].citation
    assert "page 11" in response.results[0].citation
    assert response.results[0].distance < 0.01
    assert response.results[0].relevance_score > 0.99
    assert response.results[0].is_reliable_for_exact_amount is True


def test_upi_failed_transaction_returns_relevant_chunk(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    service = RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=FakeEmbeddingService({"UPI failed but money debited refund timeline": _unit({20: 1.0})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="UPI failed but money debited refund timeline")

    assert response.results[0].chunk_id == "upi_refund_clean"
    assert response.results[0].category == "payments_upi"
    assert "T+1 business days" in response.results[0].text
    assert response.evidence_status == "clean_evidence"


def test_unsupported_question_returns_no_confident_evidence(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    service = RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=FakeEmbeddingService({"What is the CEO's salary at FinBase?": _unit({99: 1.0})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="What is the CEO's salary at FinBase?")

    assert response.relevant_evidence_found is False
    assert response.results == []
    assert response.evidence_status == "no_relevant_evidence"
    assert response.uncertainty_notice is not None
    assert "must not guess" in response.uncertainty_notice


def test_ambiguous_query_returns_no_evidence_when_below_threshold(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    # Vector is orthogonal to all corpus vectors, so cosine similarity is 0.0.
    unrelated = _unit({99: 1.0})
    service = RetrievalService(
        settings=_settings_for_db(db_dir, retrieval_min_relevance=0.35),
        embedding_service=FakeEmbeddingService({"Tell me about it": unrelated}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="Tell me about it")

    assert response.relevant_evidence_found is False
    assert response.evidence_status == "no_relevant_evidence"


def test_duplicate_chunks_do_not_dominate_top_results(tmp_path: Path) -> None:
    chunks = [
        _chunk(
            chunk_id="dup_a",
            source="sample_1.pdf",
            page_number=11,
            section="3. FAQ",
            policy_reference="FINBASE-WLTH-001",
            clause_references=["WLTH-POL-001"],
            chunk_index=0,
            category="fixed_deposits_wealth",
            text="Q001: What is the senior citizen FD rate? Senior citizens get 0.50% extra over 7.50% p.a. [Reference: Clause WLTH-POL-001].",
        ),
        _chunk(
            chunk_id="dup_b",
            source="sample_1.pdf",
            page_number=12,
            section="3. FAQ",
            policy_reference="FINBASE-WLTH-001",
            clause_references=["WLTH-POL-011"],
            chunk_index=1,
            category="fixed_deposits_wealth",
            text="Q011: What is the senior citizen FD rate? Senior citizens get 0.50% extra over 7.50% p.a. [Reference: Clause WLTH-POL-011].",
        ),
        _chunk(
            chunk_id="different_clean",
            source="sample_1.pdf",
            page_number=7,
            section="2. Premature Withdrawal & Penalties",
            policy_reference="FINBASE-WLTH-001",
            clause_references=[],
            chunk_index=2,
            category="fixed_deposits_wealth",
            text="Premature withdrawal penalty is 1.00% deducted from the applicable interest rate for the period the deposit was held.",
        ),
    ]
    embeddings = [_unit({10: 1.0}), _unit({10: 0.999, 11: 0.001}), _unit({10: 0.8, 12: 0.2})]
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=chunks, embeddings=embeddings)
    service = RetrievalService(
        settings=_settings_for_db(db_dir, retrieval_top_k=3, retrieval_duplicate_threshold=0.92),
        embedding_service=FakeEmbeddingService({"senior citizen FD rate": _unit({10: 1.0})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="senior citizen FD rate", top_k=3)

    ids = [result.chunk_id for result in response.results]
    assert ids.count("dup_a") + ids.count("dup_b") == 1
    assert "different_clean" in ids
    assert response.duplicates_collapsed >= 1
    assert response.results[0].chunk_id == "dup_a"


def test_flagged_chunks_are_marked_uncertain_and_not_reliable_for_exact_amount(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    service = RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=FakeEmbeddingService({"contactless tap limit": _unit({40: 1.0})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="contactless tap limit", top_k=2)

    assert response.relevant_evidence_found is True
    top = response.results[0]
    assert top.chunk_id == "truncated_amount"
    assert FLAG_TRUNCATED_AMOUNT in top.data_quality_flags
    assert top.needs_manual_review is True
    assert top.is_reliable_for_exact_amount is False
    assert response.has_quality_warnings is True
    assert response.only_uncertain_evidence is True
    assert response.evidence_status == "uncertain_evidence_only"
    assert "not verified" in (response.uncertainty_notice or "").lower()


def test_ambiguous_table_is_not_reliable_for_exact_amount(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    service = RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=FakeEmbeddingService({"forex markup table": _unit({30: 0.85, 31: 0.15})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="forex markup table", top_k=2)
    ambiguous = next(result for result in response.results if result.chunk_id == "ambiguous_table")

    assert FLAG_AMBIGUOUS_TABLE in ambiguous.data_quality_flags
    assert ambiguous.is_reliable_for_exact_amount is False
    assert ambiguous.needs_manual_review is True
    # Original text is preserved (no glyph rewriting).
    assert "I0/I5,000" in ambiguous.text
    assert "₹" not in ambiguous.text


def test_clean_evidence_preferred_when_relevance_comparable(tmp_path: Path) -> None:
    chunks = _base_corpus()
    embeddings = _base_embeddings()
    # Make ambiguous table marginally closer by raw distance; clean chunk should win after penalty.
    embeddings[2] = _unit({30: 0.75, 32: 0.25})  # clean credit markup
    embeddings[3] = _unit({30: 0.76, 31: 0.24})  # ambiguous table, marginally closer
    findings = {
        "sample_3.pdf": {
            "flags": [],  # no doc-wide glyph flag in this synthetic case
            "pages": {6: [FLAG_AMBIGUOUS_TABLE, FLAG_SUSPICIOUS_TEXT_PAGE]},
        }
    }
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=chunks, embeddings=embeddings, findings=findings)
    service = RetrievalService(
        settings=_settings_for_db(db_dir, retrieval_flagged_penalty=0.05),
        embedding_service=FakeEmbeddingService({"international markup": _unit({30: 1.0})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    response = service.search(question="international markup", top_k=2)

    assert response.results[0].chunk_id == "credit_markup_clean"
    assert response.results[0].needs_manual_review is False
    assert any(result.chunk_id == "ambiguous_table" for result in response.results)
    assert response.evidence_status == "mixed_quality_evidence"


def test_category_and_source_filters_work(tmp_path: Path) -> None:
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=_base_corpus(), embeddings=_base_embeddings(), findings=_base_findings())
    service = RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=FakeEmbeddingService({"refund timeline": _unit({20: 0.7, 10: 0.3})}),
        vector_store=VectorStoreService(db_dir=db_dir, collection_name="retrieval_test_chunks", embedding_dimension=DIM),
    )

    by_category = service.search(question="refund timeline", category="payments_upi")
    assert by_category.results
    assert {result.category for result in by_category.results} == {"payments_upi"}

    by_source = service.search(question="refund timeline", source="sample_1.pdf")
    assert by_source.results
    assert {result.source for result in by_source.results} == {"sample_1.pdf"}
    assert by_source.retrieval_config.source_filter == "sample_1.pdf"


def test_unavailable_index_raises_clear_error(tmp_path: Path) -> None:
    service = RetrievalService(
        settings=_settings_for_db(tmp_path / "missing_db"),
        embedding_service=FakeEmbeddingService({}),
        vector_store=VectorStoreService(
            db_dir=tmp_path / "missing_db",
            collection_name="retrieval_test_chunks",
            embedding_dimension=DIM,
        ),
    )

    with pytest.raises(RetrievalIndexUnavailableError, match="Build the persistent index"):
        service.search(question="What is the FD rate?")


def test_empty_query_rejected_by_schema_and_service() -> None:
    with pytest.raises(Exception):
        RetrievalRequest(question="   ")

    service = RetrievalService(
        settings=_settings_for_db(Path("unused")),
        embedding_service=FakeEmbeddingService({}),
        vector_store=VectorStoreService(
            db_dir=Path("unused"),
            collection_name="retrieval_test_chunks",
            embedding_dimension=DIM,
        ),
    )
    with pytest.raises(RetrievalInputError, match="empty"):
        service.search(question="   ")



# ---------------------------------------------------------------------------
# FastAPI route
# ---------------------------------------------------------------------------


def _make_fake_service(db_dir: Path, fake: FakeEmbeddingService) -> RetrievalService:
    return RetrievalService(
        settings=_settings_for_db(db_dir),
        embedding_service=fake,
        vector_store=VectorStoreService(
            db_dir=db_dir,
            collection_name="retrieval_test_chunks",
            embedding_dimension=DIM,
        ),
    )


def _app_with_fake_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, FakeEmbeddingService]:
    db_dir = _seed_collection(
        tmp_path=tmp_path,
        chunks=_base_corpus(),
        embeddings=_base_embeddings(),
        findings=_base_findings(),
        collection_name="retrieval_test_chunks",
    )
    settings = _settings_for_db(db_dir)
    fake = FakeEmbeddingService(
        {
            "What is the senior citizen FD rate?": _unit({10: 1.0}),
            "UPI failed but money debited refund timeline": _unit({20: 1.0}),
            "What is the CEO's salary at FinBase?": _unit({99: 1.0}),
            "contactless tap limit": _unit({40: 1.0}),
        }
    )
    app = create_app(settings)
    from app.routes import retrieval as retrieval_route

    real_service = _make_fake_service(db_dir, fake)

    class _FixedService:
        @classmethod
        def from_settings(cls, _settings):
            return real_service

    monkeypatch.setattr(retrieval_route, "RetrievalService", _FixedService)
    return TestClient(app), fake


def test_api_search_returns_structured_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, fake = _app_with_fake_retrieval(tmp_path, monkeypatch)

    response = client.post(
        "/api/retrieval/search",
        json={"question": "What is the senior citizen FD rate?", "top_k": 2},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["original_query"] == "What is the senior citizen FD rate?"
    assert payload["relevant_evidence_found"] is True
    assert payload["results"][0]["chunk_id"] == "fd_rate_clean"
    assert payload["results"][0]["citation"].startswith("sample_1.pdf, page 11")
    assert payload["retrieval_config"]["top_k"] == 2
    assert payload["retrieval_config"]["distance_space"] == "cosine"
    assert "distance" in payload["results"][0]
    assert "relevance_score" in payload["results"][0]
    assert "is_reliable_for_exact_amount" in payload["results"][0]
    assert fake.calls == ["What is the senior citizen FD rate?"]


def test_api_search_no_evidence_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _app_with_fake_retrieval(tmp_path, monkeypatch)

    response = client.post(
        "/api/retrieval/search",
        json={"question": "What is the CEO's salary at FinBase?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["relevant_evidence_found"] is False
    assert payload["results"] == []
    assert payload["evidence_status"] == "no_relevant_evidence"


def test_api_empty_question_returns_422(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _app_with_fake_retrieval(tmp_path, monkeypatch)

    response = client.post("/api/retrieval/search", json={"question": "   "})

    assert response.status_code == 422
    body = response.json()
    assert body["detail"] == "Request validation failed."


def test_api_invalid_category_returns_422(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _app_with_fake_retrieval(tmp_path, monkeypatch)

    response = client.post(
        "/api/retrieval/search",
        json={"question": "refund timeline", "category": "not_a_real_category"},
    )

    assert response.status_code == 422


def test_api_unavailable_index_returns_503(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_for_db(tmp_path / "missing_db")
    app = create_app(settings)

    from app.routes import retrieval as retrieval_route

    class _MissingService:
        @classmethod
        def from_settings(cls, _settings):
            return RetrievalService(
                settings=settings,
                embedding_service=FakeEmbeddingService({"q": _unit({1: 1.0})}),
                vector_store=VectorStoreService(
                    db_dir=tmp_path / "missing_db",
                    collection_name="retrieval_test_chunks",
                    embedding_dimension=DIM,
                ),
            )

    monkeypatch.setattr(retrieval_route, "RetrievalService", _MissingService)
    client = TestClient(app)

    response = client.post("/api/retrieval/search", json={"question": "What is FD rate?"})

    assert response.status_code == 503
    assert "Build the persistent index" in response.json()["detail"]
    assert "traceback" not in response.text.lower()


def test_api_does_not_leak_internal_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings_for_db(tmp_path / "missing_db")
    app = create_app(settings)

    from app.routes import retrieval as retrieval_route

    class _BrokenService:
        @classmethod
        def from_settings(cls, _settings):
            raise RuntimeError("secret /tmp/path and stack details")

    monkeypatch.setattr(retrieval_route, "RetrievalService", _BrokenService)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/api/retrieval/search", json={"question": "valid question"})

    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "An unexpected internal server error occurred."
    assert "secret" not in response.text
    assert "/tmp/path" not in response.text


# ---------------------------------------------------------------------------
# Real indexed corpus integration (read-only; no model download/network required
# when the local sentence-transformers cache is present).
# ---------------------------------------------------------------------------


def _real_embedding_service() -> EmbeddingService:
    service = EmbeddingService(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
        expected_dimension=384,
        local_files_only=True,
    )
    try:
        service.embed_query("health check")
    except Exception as exc:  # pragma: no cover - environment-dependent
        pytest.skip(f"Local embedding model unavailable: {exc}")
    return service


@pytest.mark.integration
def test_real_corpus_retrieval_covers_all_six_pdfs_and_quality_flags() -> None:
    if not REAL_DB_DIR.exists():
        pytest.skip("Real ChromaDB index is not present in this workspace.")

    service = RetrievalService(
        settings=Settings(
            chroma_db_dir=REAL_DB_DIR,
            chroma_collection_name=REAL_COLLECTION,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
            embedding_dimension=384,
            retrieval_top_k=5,
            retrieval_min_relevance=0.35,
            retrieval_candidate_pool_size=25,
            retrieval_flagged_penalty=0.02,
            retrieval_duplicate_threshold=0.92,
        ),
        embedding_service=_real_embedding_service(),
        vector_store=VectorStoreService(
            db_dir=REAL_DB_DIR,
            collection_name=REAL_COLLECTION,
            embedding_dimension=384,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        ),
    )

    cases = [
        (
            "What is the interest rate for a senior citizen on a 1-year fixed deposit and what is the premature withdrawal penalty?",
            "sample_1.pdf",
            "fixed_deposits_wealth",
            ["8.00", "1.00%"],
        ),
        (
            "If my UPI transaction fails but the amount was debited, when will I get a refund?",
            "sample_2.pdf",
            "payments_upi",
            ["refund", "reversed", "debited", "t+1", "t+2"],
        ),
        (
            "What is the foreign currency markup on the FinBase Luxe Credit Card for international transactions?",
            "sample_3.pdf",
            "credit_cards",
            ["markup", "luxe", "%"],
        ),
        (
            "What is the minimum balance required for a FinBase Digital Savings Account and what is the non-maintenance charge?",
            "sample_4.pdf",
            "savings_banking",
            ["zero-balance", "no charges"],
        ),
        (
            "What are the eligibility criteria and foreclosure charge for a FinBase personal loan?",
            "sample_5.pdf",
            "personal_loans",
            ["21 and 60", "3%"],
        ),
        (
            "What documents are required for Video KYC verification and what are the business hours?",
            "sample_6.pdf",
            "kyc_security",
            ["PAN", "10:00 AM"],
        ),
    ]

    for question, expected_source, expected_category, expected_snippets in cases:
        response = service.search(question=question, top_k=5)
        assert response.relevant_evidence_found is True, question
        assert response.results, question
        top_sources = {result.source for result in response.results[:3]}
        top_categories = {result.category for result in response.results[:3]}
        assert expected_source in top_sources, (question, top_sources)
        assert expected_category in top_categories, (question, top_categories)
        combined = "\n".join(result.text for result in response.results[:3]).lower()
        assert any(snippet.lower() in combined for snippet in expected_snippets), question
        for result in response.results:
            assert result.citation
            assert result.source
            assert result.page_number >= 1
            assert result.distance >= 0.0
            assert -1.0 <= result.relevance_score <= 1.0
            # no confidence score field exists by design
            assert not hasattr(result, "confidence")

    unsupported = service.search(
        question="What is the weather forecast in Paris tomorrow?",
        top_k=5,
    )
    assert unsupported.relevant_evidence_found is False
    assert unsupported.evidence_status == "no_relevant_evidence"
    assert unsupported.results == []

    # Explicit uncertain-evidence examples from real corpus (quality flags preserved).
    truncated = service.search(
        question="Contactless tap and cash deposit partner daily limit table",
        top_k=5,
        source="sample_4.pdf",
    )
    assert truncated.relevant_evidence_found is True
    assert any(FLAG_TRUNCATED_AMOUNT in r.data_quality_flags for r in truncated.results)
    assert any(r.is_reliable_for_exact_amount is False for r in truncated.results)

    ambiguous = service.search(
        question="SAV-OPS-501 POS e-commerce daily limit monthly cap fee beyond limit",
        top_k=5,
        source="sample_4.pdf",
    )
    assert ambiguous.relevant_evidence_found is True
    assert any(FLAG_AMBIGUOUS_TABLE in r.data_quality_flags for r in ambiguous.results)

    fx = service.search(
        question="What is the daily POS e-commerce limit and monthly cap on the savings account?",
        top_k=5,
        source="sample_4.pdf",
    )
    assert fx.relevant_evidence_found is True
    assert any(FLAG_CURRENCY_GLYPH in r.data_quality_flags for r in fx.results)
    flagged = [r for r in fx.results if FLAG_CURRENCY_GLYPH in r.data_quality_flags][0]
    assert "I" in flagged.text
    assert "\u20b9" not in flagged.text

    suspicious = service.search(
        question="Payment Gateway Mechanics and Settlement Standards NPCI switch reconciliation",
        top_k=5,
        source="sample_2.pdf",
    )
    assert suspicious.relevant_evidence_found is True
    assert any(FLAG_SUSPICIOUS_TEXT_PAGE in r.data_quality_flags for r in suspicious.results)

    # Phase A target questions against the read-only real index. These assert
    # retrieval composition and evidence assessment only (no LLM/network call).
    target_cases = [
        {
            "question": "What are the features and benefits of a fixed deposit?",
            "expected_top_ids": {
                "chk_dfde25939c52b3d0ce7a219f9236e9ee",
                "chk_fca2bae25a9ddbdb379081f60ddb3900",
            },
            "text_terms": ["senior citizen", "tds"],
        },
        {
            "question": (
                "What happens if my UPI transaction is successful but the receiver "
                "doesn't receive the money?"
            ),
            "expected_top_ids": {
                "chk_008bbe5d20f31db2b86dbebc3b52945d",
                "chk_791e71443bfa2fd120f22fb83832556f",
            },
            "text_terms": ["t+2 business days", "reversed"],
        },
        {
            "question": "What should I do if my credit card is lost or stolen?",
            "expected_top_ids": {
                "chk_1d867fb9838dd22a7380c1cfcdb2e0a2",
                "chk_47a893a34b70fb19df72970d2379b4e4",
            },
            "text_terms": ["freeze all cards", "1800-fin-base"],
        },
    ]
    for case in target_cases:
        question = case["question"]
        variants = expand_query_variants(question)
        assert variants[0] == question
        assert len(variants) > 1
        response = service.search(question=question, top_k=5)
        assert response.prepared_query == question
        assert response.expanded_queries == variants[1:]
        assert response.relevant_evidence_found is True
        assert response.results

        ids = {result.chunk_id for result in response.results}
        assert case["expected_top_ids"] <= ids, (question, ids)
        supporting = [
            result
            for result in response.results
            if classify_non_supporting(result.text, result.content_type) is None
        ]
        assert supporting
        assert any(
            result.relevance_score >= 0.45 and not result.needs_manual_review
            for result in supporting
        ), question
        combined = "\n".join(result.text for result in supporting).lower()
        assert all(term in combined for term in case["text_terms"]), (question, combined[:500])
        assessment = assess_evidence(response, question, min_relevance=0.45)
        assert assessment.status == "answered", (question, assessment)
        assert assessment.abstain is False

    upi_response = service.search(
        question=target_cases[1]["question"], top_k=5
    )
    orphan = next(
        result for result in upi_response.results
        if result.chunk_id.startswith("chk_187ebae0")
    )
    assert classify_non_supporting(orphan.text, orphan.content_type) == "orphan_lead_in"

    fd_response = service.search(question=target_cases[0]["question"], top_k=5)
    heading = next(
        result for result in fd_response.results
        if result.chunk_id.startswith("chk_fcff4fd4")
    )
    assert classify_non_supporting(heading.text, heading.content_type) == "heading_only"


# ---------------------------------------------------------------------------
# Phase A: query expansion, multi-query merge, dedupe and domain guard
# ---------------------------------------------------------------------------


def test_expand_query_variants_for_target_intents_preserves_original_question() -> None:
    cases = [
        (
            "What are the features and benefits of a fixed deposit?",
            ["fixed deposit", "benefit"],
        ),
        (
            "What happens if my UPI transaction is successful but the receiver doesn't receive the money?",
            ["upi", "auto-reversal", "t+2"],
        ),
        (
            "What should I do if my credit card is lost or stolen?",
            ["credit card", "freeze", "block", "report", "fraud", "zero liability", "helpline"],
        ),
        (
            "I lost my debit card and want to block it",
            ["freeze", "block", "report", "unauthorized transaction", "helpline"],
        ),
        (
            "There is an unauthorized transaction on my card, please report fraud",
            ["unauthorized", "fraud", "zero liability", "helpline"],
        ),
        (
            "My card was frozen and I need the freeze helpline",
            ["freeze", "helpline"],
        ),
    ]
    for question, expected_terms in cases:
        variants = expand_query_variants(question)
        assert variants[0] == question
        assert len(variants) > 1
        combined = " ".join(variants[1:]).lower()
        for term in expected_terms:
            assert term in combined, (question, term, combined)


def test_multi_query_expansion_merges_best_score_and_blocks_unrelated_domain(
    tmp_path: Path,
) -> None:
    chunks = [
        _chunk(
            chunk_id="fd_merged",
            source="sample_1.pdf",
            page_number=2,
            section="Fixed Deposits",
            policy_reference="FINBASE-WLTH-001",
            chunk_index=0,
            category="fixed_deposits_wealth",
            text="Fixed deposits offer flexible tenure and premature withdrawal benefits.",
        ),
        _chunk(
            chunk_id="fd_expansion_only",
            source="sample_1.pdf",
            page_number=3,
            section="Fixed Deposits",
            policy_reference="FINBASE-WLTH-001",
            chunk_index=1,
            category="fixed_deposits_wealth",
            text="Fixed deposit senior citizen additional interest and tax saving benefits.",
        ),
        _chunk(
            chunk_id="unrelated_savings",
            source="sample_4.pdf",
            page_number=4,
            section="Savings Account",
            policy_reference="FINBASE-SAV-001",
            chunk_index=2,
            category="savings_banking",
            text="Savings account interest rates and debit card fees are listed here.",
        ),
    ]
    embeddings = [_unit({10: 1.0}), _unit({20: 1.0}), _unit({30: 1.0})]
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=chunks, embeddings=embeddings)
    question = "What are the features and benefits of a fixed deposit?"
    variants = expand_query_variants(question)
    assert len(variants) == 3
    mapping = {
        variants[0]: _unit({10: 1.0}),
        variants[1]: _unit({10: 0.5, 20: 0.5}),
        variants[2]: _unit({20: 0.62, 30: 0.38}),
    }
    fake = FakeEmbeddingService(mapping)
    service = RetrievalService(
        settings=_settings_for_db(db_dir, retrieval_top_k=5),
        embedding_service=fake,
        vector_store=VectorStoreService(
            db_dir=db_dir,
            collection_name="retrieval_test_chunks",
            embedding_dimension=DIM,
        ),
    )

    response = service.search(question=question)

    assert fake.calls == variants
    assert response.prepared_query == question
    assert response.expanded_queries == variants[1:]
    ids = [result.chunk_id for result in response.results]
    assert ids.count("fd_merged") == 1
    assert "fd_expansion_only" in ids
    # The expansion variant's score for the original match must not replace its
    # better original-query relevance.
    merged = next(result for result in response.results if result.chunk_id == "fd_merged")
    assert merged.relevance_score > 0.999
    # The savings chunk is close to an expansion vector but lacks fixed-deposit
    # domain terms, so the expansion guard rejects it.
    assert "unrelated_savings" not in ids


def test_faq_variants_collapse_while_distinct_sections_remain(tmp_path: Path) -> None:
    chunks = [
        _chunk(
            chunk_id="faq_variant_a",
            source="sample_1.pdf",
            page_number=8,
            section="3. FAQ",
            policy_reference="FINBASE-WLTH-001",
            clause_references=["WLTH-POL-001"],
            chunk_index=0,
            category="fixed_deposits_wealth",
            text=(
                "Q001: What is the senior citizen FD rate? (Wealth product query 1) "
                "Senior citizens get 0.50% extra over 7.50% p.a. [Reference: Clause WLTH-POL-001].\n\n"
                "• Switch Route: NPCI UPI 2.0 Central Clearing Switch node 2.\n"
                "• Reconciliation code: Auto-reconciled under batch job PAY-REC-0001."
            ),
        ),
        _chunk(
            chunk_id="faq_variant_b",
            source="sample_1.pdf",
            page_number=18,
            section="3. FAQ",
            policy_reference="FINBASE-WLTH-001",
            clause_references=["WLTH-POL-011"],
            chunk_index=1,
            category="fixed_deposits_wealth",
            text=(
                "Q011: What is the senior citizen FD rate? (Wealth product query 11) "
                "Senior citizens get 0.50% extra over 7.50% p.a. [Reference: Clause WLTH-POL-011].\n\n"
                "• Switch Route: NPCI UPI 2.0 Central Clearing Switch node 3."
            ),
        ),
        _chunk(
            chunk_id="faq_distinct",
            source="sample_1.pdf",
            page_number=9,
            section="3. FAQ",
            policy_reference="FINBASE-WLTH-001",
            clause_references=["WLTH-POL-025"],
            chunk_index=2,
            category="fixed_deposits_wealth",
            text=(
                "Q025: What is the premature withdrawal penalty? (Wealth product query 25) "
                "Premature withdrawal attracts a 1.00% penalty deducted from the applicable rate."
            ),
        ),
        _chunk(
            chunk_id="section_distinct",
            source="sample_1.pdf",
            page_number=3,
            section="Premature Withdrawal & Penalties",
            policy_reference="FINBASE-WLTH-001",
            chunk_index=3,
            category="fixed_deposits_wealth",
            text=(
                "Premature withdrawal penalty is 1.00% deducted from the applicable "
                "interest rate for the period the deposit was held."
            ),
        ),
    ]
    embeddings = [
        _unit({10: 1.0}),
        _unit({10: 0.999, 11: 0.001}),
        _unit({10: 0.95, 12: 0.05}),
        _unit({10: 0.90, 13: 0.10}),
    ]
    db_dir = _seed_collection(tmp_path=tmp_path, chunks=chunks, embeddings=embeddings)
    service = RetrievalService(
        settings=_settings_for_db(db_dir, retrieval_top_k=5),
        embedding_service=FakeEmbeddingService({"fixed deposit senior citizen rate penalty": _unit({10: 1.0})}),
        vector_store=VectorStoreService(
            db_dir=db_dir,
            collection_name="retrieval_test_chunks",
            embedding_dimension=DIM,
        ),
    )

    response = service.search(question="fixed deposit senior citizen rate penalty", top_k=5)

    ids = [result.chunk_id for result in response.results]
    assert "faq_variant_a" in ids
    assert "faq_variant_b" not in ids
    assert "faq_distinct" in ids
    assert "section_distinct" in ids
    assert response.duplicates_collapsed >= 1
