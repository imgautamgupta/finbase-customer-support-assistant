"""Tests for the Phase 4 persistent ChromaDB vector store.

All tests use temporary ChromaDB directories and synthetic chunk/embedding
fixtures; no embedding model is loaded or downloaded and no Phase 3 artifact
is rewritten. One integration test indexes the real Phase 3 corpus (1,083
chunks) into a temporary database when those artifacts exist.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from app.config import DEFAULT_EMBEDDING_MODEL
from app.schemas.chunk_schema import ChunkRecord
from app.scripts import index_documents, verify_vector_db
from app.services.chunking import CHUNKS_FILENAME, write_chunks_jsonl
from app.services.embedding_service import (
    EMBEDDINGS_FILENAME,
    EMBEDDING_MANIFEST_FILENAME,
    write_embeddings,
)
from app.services.vector_store import (
    ALWAYS_PRESENT_METADATA_KEYS,
    FLAG_AMBIGUOUS_TABLE,
    FLAG_CURRENCY_GLYPH,
    FLAG_SUSPICIOUS_TEXT_PAGE,
    FLAG_TRUNCATED_AMOUNT,
    NULLABLE_METADATA_FIELDS,
    VERIFICATION_CHECK_NAMES,
    DocumentQualityFindings,
    VectorStoreInitError,
    VectorStoreInputError,
    VectorStoreService,
    build_quality_findings,
    clear_chroma_system_cache,
    compute_source_fingerprint,
    derive_data_quality_flags,
    load_index_inputs,
    validate_collection_name,
)

MODEL = DEFAULT_EMBEDDING_MODEL
DIM = 4
COLLECTION = "test_policy_chunks"
CLI_COLLECTION = "cli_policy_chunks"

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REAL_PROCESSED_DIR = _BACKEND_DIR / "data" / "processed"
_REAL_REPORT_PATH = _BACKEND_DIR / "reports" / "dataset_validation.json"
_REAL_ARTIFACTS_PRESENT = all(
    path.is_file()
    for path in (
        _REAL_PROCESSED_DIR / CHUNKS_FILENAME,
        _REAL_PROCESSED_DIR / EMBEDDINGS_FILENAME,
        _REAL_PROCESSED_DIR / EMBEDDING_MANIFEST_FILENAME,
        _REAL_REPORT_PATH,
    )
)


# ---------------------------------------------------------------------------
# Synthetic corpus fixtures
# ---------------------------------------------------------------------------


@dataclass
class SyntheticCorpus:
    processed_dir: Path
    report_path: Path
    chunks: list[ChunkRecord]
    embeddings: np.ndarray


def _chunk(
    chunk_id: str,
    source: str,
    page_number: int,
    chunk_index: int,
    text: str,
    *,
    category: str | None = None,
    section: str | None = None,
    subsection: str | None = None,
    policy_reference: str | None = None,
    clause_references: list[str] | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        text=text,
        source=source,
        category=category,
        page_number=page_number,
        section=section,
        subsection=subsection,
        policy_reference=policy_reference,
        clause_references=clause_references or [],
        chunk_index=chunk_index,
        char_count=len(text),
    )


def _make_chunks() -> list[ChunkRecord]:
    return [
        _chunk(
            "chk_a_front",
            "sample_a.pdf",
            1,
            0,
            "FinBase Master Guidelines\nDocument Code: FB-POL-A",
        ),
        _chunk(
            "chk_a_narr_trunc",
            "sample_a.pdf",
            2,
            1,
            "Section 1: Fixed Deposits\nInterest is compounded quarterly. "
            "Daily limit: I5,00,0 per account.",
            category="fixed_deposits_wealth",
            section="Section 1: Fixed Deposits",
            subsection="1.1 Rates",
            policy_reference="FB-POL-A",
            clause_references=["Section 1", "Clause 1.1"],
        ),
        _chunk(
            "chk_a_narr_trap",
            "sample_a.pdf",
            2,
            2,
            "Section 1: Fixed Deposits\nComplete amount reference: I5,00,000 per account.",
            category="fixed_deposits_wealth",
            section="Section 1: Fixed Deposits",
            policy_reference="FB-POL-A",
        ),
        _chunk(
            "chk_a_table",
            "sample_a.pdf",
            3,
            3,
            "[Table 1]\nRow 1:\nDaily Limit: I2,00,000\nMonthly Cap: I25,000",
            category="payments_upi",
            section="Section 2: Digital Payments",
            policy_reference="FB-POL-A",
            clause_references=["Section 2"],
        ),
        _chunk(
            "chk_a_p3_note",
            "sample_a.pdf",
            3,
            4,
            "Section 2: Digital Payments\nLimits apply per account and per calendar month.",
            category="payments_upi",
            section="Section 2: Digital Payments",
            policy_reference="FB-POL-A",
        ),
        _chunk(
            "chk_a_faq",
            "sample_a.pdf",
            4,
            5,
            "Q1: What is the daily transfer limit?\nThe daily limit is I1,00,000 per account.",
            category="payments_upi",
            section="Section 3: Frequently Asked Questions",
            policy_reference="FB-POL-A",
        ),
        _chunk(
            "chk_b_front",
            "sample_b.pdf",
            1,
            0,
            "FinBase Credit Cards\nDocument Code: FB-POL-B",
        ),
        _chunk(
            "chk_b_narr",
            "sample_b.pdf",
            2,
            1,
            "Section 1: Rewards\nAnnual fee is 500 for the classic card.",
            category="credit_cards",
            section="Section 1: Rewards",
            subsection="1.2 Fees",
            policy_reference="FB-POL-B",
            clause_references=["Clause 1.2"],
        ),
        _chunk(
            "chk_b_narr_plain",
            "sample_b.pdf",
            2,
            2,
            "Section 1: Rewards\nReward points never expire while the card is active.",
            category="credit_cards",
            section="Section 1: Rewards",
            policy_reference="FB-POL-B",
        ),
    ]


EXPECTED_FLAGS: dict[str, list[str]] = {
    "chk_a_front": [],
    "chk_a_narr_trunc": ["currency_glyph_encoding", "truncated_amount"],
    "chk_a_narr_trap": ["currency_glyph_encoding"],
    "chk_a_table": [
        "ambiguous_table",
        "currency_glyph_encoding",
        "suspicious_text_page",
    ],
    "chk_a_p3_note": ["suspicious_text_page"],
    "chk_a_faq": ["currency_glyph_encoding"],
    "chk_b_front": [],
    "chk_b_narr": [],
    "chk_b_narr_plain": [],
}

EXPECTED_CONTENT_TYPES: dict[str, str] = {
    "chk_a_front": "front_matter",
    "chk_a_narr_trunc": "narrative",
    "chk_a_narr_trap": "narrative",
    "chk_a_table": "table",
    "chk_a_p3_note": "narrative",
    "chk_a_faq": "faq",
    "chk_b_front": "front_matter",
    "chk_b_narr": "narrative",
    "chk_b_narr_plain": "narrative",
}


def _make_embeddings(count: int, dimension: int = DIM) -> np.ndarray:
    rows: list[np.ndarray] = []
    for index in range(count):
        vector = np.zeros(dimension, dtype=np.float64)
        vector[index % dimension] = 1.0
        if index >= dimension:
            vector[(index + 1) % dimension] = 0.25 * (index - dimension + 1)
        rows.append(vector / np.linalg.norm(vector))
    return np.asarray(rows, dtype=np.float32)


def _report_documents() -> list[dict[str, Any]]:
    return [
        {
            "source": "sample_a.pdf",
            "status": "warning",
            "suspicious_pages": [3],
            "tables": [
                {
                    "page": 3,
                    "table_index": 1,
                    "needs_manual_review": True,
                    "extraction_failed": False,
                }
            ],
            "truncated_amount_matches": [
                {
                    "page": 2,
                    "value": "I5,00,0",
                    "snippet": "Daily limit: I5,00,0 per account.",
                }
            ],
            "currency_encoding": {
                "defect_detected": True,
                "ascii_I_before_digit_count": 4,
            },
        },
        {
            "source": "sample_b.pdf",
            "status": "pass",
            "suspicious_pages": [],
            "tables": [],
            "truncated_amount_matches": [],
            "currency_encoding": {
                "defect_detected": False,
                "ascii_I_before_digit_count": 0,
            },
        },
    ]


def _validation_report() -> dict[str, Any]:
    return {
        "overall_status": "PASS WITH WARNINGS",
        "phase_3_may_proceed": True,
        "documents": _report_documents(),
    }


def _write_corpus(
    processed_dir: Path,
    report_path: Path,
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
    *,
    model: str = MODEL,
    report: dict[str, Any] | None = None,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    write_chunks_jsonl(chunks, processed_dir / CHUNKS_FILENAME)
    write_embeddings(
        chunks,
        embeddings,
        processed_dir,
        model_name=model,
        dimension=int(embeddings.shape[1]),
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            report if report is not None else _validation_report(),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


@pytest.fixture()
def corpus(tmp_path: Path) -> SyntheticCorpus:
    processed_dir = tmp_path / "processed"
    report_path = tmp_path / "reports" / "dataset_validation.json"
    chunks = _make_chunks()
    embeddings = _make_embeddings(len(chunks))
    _write_corpus(processed_dir, report_path, chunks, embeddings)
    return SyntheticCorpus(
        processed_dir=processed_dir,
        report_path=report_path,
        chunks=chunks,
        embeddings=embeddings,
    )


def _load_inputs(
    processed_dir: Path,
    report_path: Path,
    *,
    expected_dimension: int = DIM,
    expected_model: str = MODEL,
):
    return load_index_inputs(
        processed_dir,
        validation_report_path=report_path,
        expected_dimension=expected_dimension,
        expected_model=expected_model,
    )


def _read_manifest(processed_dir: Path) -> dict[str, Any]:
    return json.loads(
        (processed_dir / EMBEDDING_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )


def _write_manifest(processed_dir: Path, manifest: dict[str, Any]) -> None:
    (processed_dir / EMBEDDING_MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _rewrite_npz(
    processed_dir: Path, embeddings: np.ndarray, chunk_ids: list[str]
) -> None:
    np.savez(
        processed_dir / EMBEDDINGS_FILENAME,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        chunk_ids=np.asarray(chunk_ids, dtype=np.str_),
    )


def _make_store(
    db_dir: Path,
    *,
    collection: str = COLLECTION,
    dimension: int = DIM,
    model: str = MODEL,
) -> VectorStoreService:
    return VectorStoreService(
        db_dir=db_dir,
        collection_name=collection,
        embedding_dimension=dimension,
        embedding_model=model,
    )


def _mapping_by_id(inputs) -> dict[str, dict[str, Any]]:
    return {
        chunk.chunk_id: metadata
        for chunk, metadata in zip(inputs.chunks, inputs.metadatas)
    }


def _collection_records(store: VectorStoreService) -> dict[str, dict[str, Any]]:
    collection = store._get_existing_collection()
    raw = collection.get(include=["documents", "metadatas", "embeddings"])
    records: dict[str, dict[str, Any]] = {}
    for index, chunk_id in enumerate(raw["ids"]):
        records[str(chunk_id)] = {
            "document": raw["documents"][index],
            "metadata": raw["metadatas"][index],
            "embedding": np.asarray(raw["embeddings"][index], dtype=np.float64),
        }
    return records


def _file_hashes(directory: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def _make_v2_corpus(base: SyntheticCorpus) -> SyntheticCorpus:
    chunks: list[ChunkRecord] = []
    for chunk in base.chunks:
        if chunk.chunk_id == "chk_a_p3_note":
            continue
        if chunk.chunk_id == "chk_a_faq":
            new_text = (
                "Q1: What is the revised daily transfer limit?\n"
                "The daily limit is I1,50,000 per account."
            )
            chunk = chunk.model_copy(
                update={"text": new_text, "char_count": len(new_text)}
            )
        chunks.append(chunk)
    embeddings = _make_embeddings(len(chunks))
    processed_dir = base.processed_dir.parent / "processed_v2"
    _write_corpus(processed_dir, base.report_path, chunks, embeddings)
    return SyntheticCorpus(
        processed_dir=processed_dir,
        report_path=base.report_path,
        chunks=chunks,
        embeddings=embeddings,
    )


def _cli_args(corpus: SyntheticCorpus, db_dir: Path, *extra: str) -> list[str]:
    return [
        "--processed-dir",
        str(corpus.processed_dir),
        "--db-dir",
        str(db_dir),
        "--collection",
        CLI_COLLECTION,
        "--validation-report",
        str(corpus.report_path),
        "--model",
        MODEL,
        "--dimension",
        str(DIM),
        *extra,
    ]


# ---------------------------------------------------------------------------
# Loading, alignment and validation of existing Phase 3 artifacts
# ---------------------------------------------------------------------------


def test_load_index_inputs_preserves_artifacts_and_aligns_chunks_and_embeddings(
    corpus: SyntheticCorpus,
) -> None:
    before = _file_hashes(corpus.processed_dir)

    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    second = _load_inputs(corpus.processed_dir, corpus.report_path)

    assert _file_hashes(corpus.processed_dir) == before
    assert len(inputs.chunks) == len(corpus.chunks) == 9
    assert inputs.chunk_ids == [chunk.chunk_id for chunk in corpus.chunks]
    assert [chunk.text for chunk in inputs.chunks] == [
        chunk.text for chunk in corpus.chunks
    ]
    assert np.array_equal(inputs.embeddings, corpus.embeddings.astype(np.float32))
    assert inputs.embeddings.dtype == np.float32
    assert inputs.embedding_dimension == DIM
    assert inputs.embedding_model == MODEL
    assert inputs.validation_status == "PASS WITH WARNINGS"
    assert inputs.manifest.chunk_count == 9
    assert len(inputs.source_fingerprint) == 64
    assert second.source_fingerprint == inputs.source_fingerprint
    assert second.metadatas == inputs.metadatas
    # Original text is preserved verbatim: no currency glyph rewriting.
    assert "I5,00,0" in inputs.chunks[1].text
    assert "\u20b9" not in inputs.chunks[1].text


def test_metadata_preserves_chunk_fields_and_handles_nulls_chroma_compatibly(
    corpus: SyntheticCorpus,
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    metadatas = _mapping_by_id(inputs)
    chunks = {chunk.chunk_id: chunk for chunk in inputs.chunks}

    front = metadatas["chk_a_front"]
    assert front["source"] == "sample_a.pdf"
    assert front["page_number"] == 1
    assert front["chunk_index"] == 0
    assert front["char_count"] == len(chunks["chk_a_front"].text)
    assert front["content_type"] == "front_matter"
    for field in NULLABLE_METADATA_FIELDS:
        assert field not in front
        assert front[f"has_{field}"] is False
    assert json.loads(front["null_metadata_fields"]) == [
        "category",
        "policy_reference",
        "section",
        "subsection",
    ]
    assert json.loads(front["data_quality_flags"]) == []
    assert front["needs_manual_review"] is False
    assert front["source_validation_status"] == "warning"

    narr = metadatas["chk_a_narr_trunc"]
    assert narr["has_category"] is True
    assert narr["category"] == "fixed_deposits_wealth"
    assert narr["has_section"] is True
    assert narr["section"] == "Section 1: Fixed Deposits"
    assert narr["has_subsection"] is True
    assert narr["subsection"] == "1.1 Rates"
    assert narr["has_policy_reference"] is True
    assert narr["policy_reference"] == "FB-POL-A"
    assert narr["null_metadata_fields"] == "[]"
    assert narr["content_type"] == "narrative"
    assert json.loads(narr["clause_references"]) == ["Section 1", "Clause 1.1"]
    assert narr["clause_reference_count"] == 2
    assert json.loads(narr["data_quality_flags"]) == [
        "currency_glyph_encoding",
        "truncated_amount",
    ]
    assert narr["data_quality_flag_count"] == 2
    assert narr["needs_manual_review"] is True

    b_narr = metadatas["chk_b_narr"]
    assert b_narr["has_subsection"] is True
    assert b_narr["source_validation_status"] == "pass"
    assert json.loads(b_narr["data_quality_flags"]) == []
    assert json.loads(b_narr["clause_references"]) == ["Clause 1.2"]

    # ChromaDB metadata values must be flat scalars; no None/list/dict values.
    for chunk_id, metadata in metadatas.items():
        assert ALWAYS_PRESENT_METADATA_KEYS <= set(metadata)
        for key, value in metadata.items():
            assert value is not None, (chunk_id, key)
            assert isinstance(value, (str, int, float, bool)), (chunk_id, key)
        for field in NULLABLE_METADATA_FIELDS:
            assert bool(metadata[f"has_{field}"]) == (field in metadata)
        null_fields = json.loads(metadata["null_metadata_fields"])
        assert null_fields == sorted(null_fields)
        assert set(null_fields) == {
            field for field in NULLABLE_METADATA_FIELDS if field not in metadata
        }
        flags = json.loads(metadata["data_quality_flags"])
        assert flags == sorted(set(flags))
        assert metadata["data_quality_flag_count"] == len(flags)
        assert metadata["needs_manual_review"] is bool(flags)
        assert metadata["char_count"] == len(chunks[chunk_id].text)
        assert isinstance(metadata["page_number"], int)
        assert not isinstance(metadata["page_number"], bool)
        assert metadata["content_type"] == EXPECTED_CONTENT_TYPES[chunk_id]


def test_data_quality_flags_map_actual_validation_findings_to_chunks(
    corpus: SyntheticCorpus,
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    metadatas = _mapping_by_id(inputs)
    flags = {
        chunk.chunk_id: json.loads(metadatas[chunk.chunk_id]["data_quality_flags"])
        for chunk in inputs.chunks
    }

    assert flags == EXPECTED_FLAGS
    # "I5,00,000" contains the reported truncated value "I5,00,0" only as a
    # prefix of a complete amount, so it is not flagged as truncated.
    assert "truncated_amount" not in flags["chk_a_narr_trap"]
    assert "currency_glyph_encoding" in flags["chk_a_narr_trap"]
    # Suspicious pages are a page-level finding: every chunk on page 3 is flagged.
    assert [
        chunk.chunk_id
        for chunk in inputs.chunks
        if "suspicious_text_page" in flags[chunk.chunk_id]
    ] == ["chk_a_table", "chk_a_p3_note"]
    # sample_b has no validation findings, so none of its chunks are flagged.
    assert all(flags[chunk.chunk_id] == [] for chunk in inputs.chunks if chunk.source == "sample_b.pdf")
    assert sum(1 for metadata in inputs.metadatas if metadata["needs_manual_review"]) == 5


def test_findings_outside_indexed_chunks_do_not_create_flags(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    report = _validation_report()
    document = report["documents"][0]
    document["suspicious_pages"].append(99)
    document["tables"].append(
        {
            "page": 99,
            "table_index": 1,
            "needs_manual_review": True,
            "extraction_failed": False,
        }
    )
    document["truncated_amount_matches"].append(
        {"page": 99, "value": "I9,99,9", "snippet": "unused page"}
    )
    report_path = tmp_path / "extra_findings_report.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    inputs = _load_inputs(corpus.processed_dir, report_path)
    metadatas = _mapping_by_id(inputs)

    assert {
        chunk.chunk_id: json.loads(metadatas[chunk.chunk_id]["data_quality_flags"])
        for chunk in inputs.chunks
    } == EXPECTED_FLAGS


def test_derive_flags_uses_exact_table_markers_pages_and_amount_boundaries() -> None:
    findings = DocumentQualityFindings(
        source="sample_a.pdf",
        status="warning",
        suspicious_pages=frozenset(),
        ambiguous_tables=frozenset({(3, 2)}),
        truncated_amounts=((2, "I5,00,0"),),
        currency_glyph_defect=False,
    )
    table_1 = _chunk("t1", "sample_a.pdf", 3, 0, "[Table 1]\nRow 1: Rate 7.00%")
    table_2 = _chunk("t2", "sample_a.pdf", 3, 1, "[Table 2]\nRow 1: Rate 7.50%")
    prose_mention = _chunk(
        "n1", "sample_a.pdf", 3, 2, "See [Table 2] above for details."
    )
    truncated = _chunk("x", "sample_a.pdf", 2, 3, "Daily limit: I5,00,0 only.")
    complete = _chunk("y", "sample_a.pdf", 2, 4, "Daily limit: I5,00,000 only.")
    other_page = _chunk("z", "sample_a.pdf", 4, 5, "Daily limit: I5,00,0 only.")

    assert derive_data_quality_flags(table_1, findings) == []
    assert derive_data_quality_flags(table_2, findings) == [FLAG_AMBIGUOUS_TABLE]
    assert derive_data_quality_flags(prose_mention, findings) == []
    assert derive_data_quality_flags(truncated, findings) == [FLAG_TRUNCATED_AMOUNT]
    assert derive_data_quality_flags(complete, findings) == []
    assert derive_data_quality_flags(other_page, findings) == []

    currency_findings = dataclasses.replace(
        findings,
        truncated_amounts=(),
        ambiguous_tables=frozenset(),
        currency_glyph_defect=True,
        suspicious_pages=frozenset({4}),
    )
    assert derive_data_quality_flags(truncated, currency_findings) == [
        FLAG_CURRENCY_GLYPH
    ]
    assert derive_data_quality_flags(other_page, currency_findings) == [
        FLAG_CURRENCY_GLYPH,
        FLAG_SUSPICIOUS_TEXT_PAGE,
    ]
    assert derive_data_quality_flags(complete, currency_findings) == [FLAG_CURRENCY_GLYPH]


def test_build_quality_findings_includes_failed_table_extraction() -> None:
    report = {
        "overall_status": "PASS WITH WARNINGS",
        "documents": [
            {
                "source": "sample_a.pdf",
                "status": "warning",
                "suspicious_pages": [],
                "tables": [
                    {
                        "page": 1,
                        "table_index": 2,
                        "needs_manual_review": False,
                        "extraction_failed": True,
                    }
                ],
                "truncated_amount_matches": [],
                "currency_encoding": {"defect_detected": False},
            }
        ],
    }

    findings = build_quality_findings(report)

    assert findings["sample_a.pdf"].ambiguous_tables == frozenset({(1, 2)})
    assert findings["sample_a.pdf"].currency_glyph_defect is False


def test_source_fingerprint_changes_when_chunks_text_or_embeddings_change(
    corpus: SyntheticCorpus,
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    baseline = compute_source_fingerprint(
        inputs.chunks,
        inputs.embeddings,
        inputs.metadatas,
        embedding_model=MODEL,
        embedding_dimension=DIM,
    )
    assert baseline == inputs.source_fingerprint

    changed_text = list(inputs.chunks)
    first = changed_text[0]
    changed_text[0] = first.model_copy(
        update={"text": first.text + " ", "char_count": first.char_count + 1}
    )
    changed_text_fingerprint = compute_source_fingerprint(
        changed_text,
        inputs.embeddings,
        inputs.metadatas,
        embedding_model=MODEL,
        embedding_dimension=DIM,
    )
    assert changed_text_fingerprint != baseline

    changed_embeddings = inputs.embeddings.copy()
    changed_embeddings[0, 1] += 0.5
    changed_embeddings[0] /= np.linalg.norm(changed_embeddings[0])
    changed_embedding_fingerprint = compute_source_fingerprint(
        inputs.chunks,
        changed_embeddings,
        inputs.metadatas,
        embedding_model=MODEL,
        embedding_dimension=DIM,
    )
    assert changed_embedding_fingerprint != baseline


@pytest.mark.parametrize(
    "missing_name",
    [CHUNKS_FILENAME, EMBEDDINGS_FILENAME, EMBEDDING_MANIFEST_FILENAME],
)
def test_missing_processed_artifact_is_rejected(
    corpus: SyntheticCorpus, missing_name: str
) -> None:
    (corpus.processed_dir / missing_name).unlink()

    with pytest.raises(VectorStoreInputError, match="Missing"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_empty_chunks_file_is_rejected(corpus: SyntheticCorpus) -> None:
    (corpus.processed_dir / CHUNKS_FILENAME).write_text("", encoding="utf-8")

    with pytest.raises(VectorStoreInputError, match="No chunks found"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_invalid_chunks_json_is_rejected(corpus: SyntheticCorpus) -> None:
    (corpus.processed_dir / CHUNKS_FILENAME).write_text(
        "{not valid json}\n", encoding="utf-8"
    )

    with pytest.raises(VectorStoreInputError, match="Could not read chunks"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda manifest: manifest.update({"chunk_count": 10}), "Chunk count mismatch"),
        (lambda manifest: manifest.update({"dimension": 5}), "Embedding dimension mismatch"),
        (
            lambda manifest: manifest.update({"embedding_model": "someone/other-model"}),
            "Embedding model mismatch",
        ),
        (
            lambda manifest: manifest.update({"chunks_file": "other.jsonl"}),
            "does not describe the expected files",
        ),
        (
            lambda manifest: manifest.update({"embeddings_file": "other.npz"}),
            "does not describe the expected files",
        ),
    ],
)
def test_manifest_mismatches_are_rejected(
    corpus: SyntheticCorpus,
    mutate: Callable[[dict[str, Any]], Any],
    match: str,
) -> None:
    manifest = _read_manifest(corpus.processed_dir)
    mutate(manifest)
    _write_manifest(corpus.processed_dir, manifest)

    with pytest.raises(VectorStoreInputError, match=match):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_invalid_manifest_schema_is_rejected(corpus: SyntheticCorpus) -> None:
    manifest = _read_manifest(corpus.processed_dir)
    manifest.pop("embedding_model")
    _write_manifest(corpus.processed_dir, manifest)

    with pytest.raises(VectorStoreInputError, match="Invalid embedding manifest"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_expected_dimension_mismatch_with_manifest_is_rejected(
    corpus: SyntheticCorpus,
) -> None:
    with pytest.raises(VectorStoreInputError, match="Embedding dimension mismatch"):
        _load_inputs(corpus.processed_dir, corpus.report_path, expected_dimension=8)


def test_expected_model_mismatch_is_rejected(corpus: SyntheticCorpus) -> None:
    with pytest.raises(VectorStoreInputError, match="Embedding model mismatch"):
        _load_inputs(
            corpus.processed_dir,
            corpus.report_path,
            expected_model="sentence-transformers/other-model",
        )


def test_embedding_row_count_mismatch_is_rejected(corpus: SyntheticCorpus) -> None:
    chunk_ids = [chunk.chunk_id for chunk in corpus.chunks]
    _rewrite_npz(corpus.processed_dir, corpus.embeddings[:-1], chunk_ids)

    with pytest.raises(VectorStoreInputError, match="Chunk/embedding count mismatch"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_embedding_npz_chunk_id_order_mismatch_is_rejected(
    corpus: SyntheticCorpus,
) -> None:
    chunk_ids = [chunk.chunk_id for chunk in corpus.chunks]
    swapped = list(chunk_ids)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    _rewrite_npz(corpus.processed_dir, corpus.embeddings, swapped)

    with pytest.raises(VectorStoreInputError, match="embeddings.npz do not match"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_manifest_chunk_id_order_mismatch_is_rejected(corpus: SyntheticCorpus) -> None:
    manifest = _read_manifest(corpus.processed_dir)
    ids = list(manifest["chunk_ids"])
    ids[0], ids[1] = ids[1], ids[0]
    manifest["chunk_ids"] = ids
    _write_manifest(corpus.processed_dir, manifest)

    with pytest.raises(
        VectorStoreInputError, match="embedding_manifest.json do not match"
    ):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_embedding_matrix_dimension_mismatch_is_rejected(
    corpus: SyntheticCorpus,
) -> None:
    chunk_ids = [chunk.chunk_id for chunk in corpus.chunks]
    wrong = np.zeros((len(chunk_ids), 3), dtype=np.float32)
    wrong[:, 0] = 1.0
    _rewrite_npz(corpus.processed_dir, wrong, chunk_ids)

    with pytest.raises(
        VectorStoreInputError, match="embeddings.npz has dimension 3"
    ):
        _load_inputs(corpus.processed_dir, corpus.report_path)


@pytest.mark.parametrize("mode", ["nan", "unnormalised", "zero", "infinite"])
def test_invalid_embedding_values_are_rejected(
    corpus: SyntheticCorpus, mode: str
) -> None:
    chunk_ids = [chunk.chunk_id for chunk in corpus.chunks]
    matrix = corpus.embeddings.astype(np.float32).copy()
    if mode == "nan":
        matrix[0, 0] = np.nan
    elif mode == "infinite":
        matrix[1, 0] = np.inf
    elif mode == "unnormalised":
        matrix[1] = matrix[1] * 2.0
    else:
        matrix[2] = 0.0
    _rewrite_npz(corpus.processed_dir, matrix, chunk_ids)

    with pytest.raises(VectorStoreInputError, match="failed validation"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_duplicate_chunk_ids_in_chunks_file_are_rejected(
    corpus: SyntheticCorpus,
) -> None:
    chunks_path = corpus.processed_dir / CHUNKS_FILENAME
    lines = chunks_path.read_text(encoding="utf-8").splitlines()
    chunks_path.write_text(
        "\n".join([*lines, lines[0]]) + "\n", encoding="utf-8"
    )

    with pytest.raises(VectorStoreInputError, match="duplicate chunk IDs"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


def test_char_count_mismatch_is_rejected(corpus: SyntheticCorpus) -> None:
    chunks_path = corpus.processed_dir / CHUNKS_FILENAME
    records = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records[0]["char_count"] = records[0]["char_count"] + 1
    chunks_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    with pytest.raises(VectorStoreInputError, match="char_count"):
        _load_inputs(corpus.processed_dir, corpus.report_path)


@pytest.mark.parametrize("dimension", [0, -1, True])
def test_load_index_inputs_rejects_invalid_expected_dimension(
    corpus: SyntheticCorpus, dimension: Any
) -> None:
    with pytest.raises(VectorStoreInputError, match="positive integer"):
        _load_inputs(
            corpus.processed_dir, corpus.report_path, expected_dimension=dimension
        )


@pytest.mark.parametrize("model", ["", "   "])
def test_load_index_inputs_rejects_blank_expected_model(
    corpus: SyntheticCorpus, model: str
) -> None:
    with pytest.raises(VectorStoreInputError, match="non-empty string"):
        _load_inputs(corpus.processed_dir, corpus.report_path, expected_model=model)


# ---------------------------------------------------------------------------
# Validation report handling
# ---------------------------------------------------------------------------


def test_missing_validation_report_is_rejected(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    with pytest.raises(VectorStoreInputError, match="Validation report not found"):
        _load_inputs(corpus.processed_dir, tmp_path / "missing_report.json")


def test_fail_validation_report_refuses_indexing(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    report = _validation_report()
    report["overall_status"] = "FAIL"
    report["phase_3_may_proceed"] = False
    path = tmp_path / "fail_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(VectorStoreInputError, match="FAIL"):
        _load_inputs(corpus.processed_dir, path)


def test_validation_report_json_and_status_errors(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(VectorStoreInputError, match="Could not read validation report"):
        _load_inputs(corpus.processed_dir, invalid_json)

    top_level_list = tmp_path / "list.json"
    top_level_list.write_text("[]", encoding="utf-8")
    with pytest.raises(VectorStoreInputError, match="must contain a JSON object"):
        _load_inputs(corpus.processed_dir, top_level_list)

    no_status = tmp_path / "no_status.json"
    no_status.write_text(json.dumps({"documents": _report_documents()}), encoding="utf-8")
    with pytest.raises(VectorStoreInputError, match="overall_status"):
        _load_inputs(corpus.processed_dir, no_status)

    no_documents = tmp_path / "no_documents.json"
    no_documents.write_text(
        json.dumps({"overall_status": "PASS WITH WARNINGS", "documents": []}),
        encoding="utf-8",
    )
    with pytest.raises(VectorStoreInputError, match="no document entries"):
        _load_inputs(corpus.processed_dir, no_documents)


def test_validation_report_must_cover_every_chunk_source(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    report = _validation_report()
    report["documents"] = [report["documents"][0]]
    path = tmp_path / "partial_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(
        VectorStoreInputError, match=r"does not cover chunk source\(s\): sample_b.pdf"
    ):
        _load_inputs(corpus.processed_dir, path)


def test_duplicate_document_entries_in_report_are_rejected(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    report = _validation_report()
    report["documents"].append(copy.deepcopy(report["documents"][0]))
    path = tmp_path / "duplicate_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(VectorStoreInputError, match="duplicate document entry"):
        _load_inputs(corpus.processed_dir, path)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda docs: docs[0].pop("tables"), "missing 'tables'"),
        (lambda docs: docs[0].pop("suspicious_pages"), "missing 'suspicious_pages'"),
        (
            lambda docs: docs[0].pop("truncated_amount_matches"),
            "missing 'truncated_amount_matches'",
        ),
        (lambda docs: docs[0].pop("currency_encoding"), "missing 'currency_encoding'"),
        (lambda docs: docs[0].update({"suspicious_pages": "3"}), "must be lists"),
        (lambda docs: docs[0].update({"tables": {}}), "must be lists"),
        (
            lambda docs: docs[0]["tables"][0].update({"table_index": "oops"}),
            "must be an integer",
        ),
        (
            lambda docs: docs[0]["currency_encoding"].pop("defect_detected"),
            "defect_detected",
        ),
        (
            lambda docs: docs[0].update({"currency_encoding": []}),
            "currency_encoding an object",
        ),
        (
            lambda docs: docs[0]["truncated_amount_matches"][0].update({"value": ""}),
            "non-empty string",
        ),
        (
            lambda docs: docs[0]["truncated_amount_matches"][0].pop("value"),
            "non-empty string",
        ),
        (
            lambda docs: docs[0]["truncated_amount_matches"][0].pop("page"),
            "missing 'page'",
        ),
    ],
)
def test_malformed_validation_report_is_rejected(
    corpus: SyntheticCorpus,
    tmp_path: Path,
    mutate: Callable[[list[dict[str, Any]]], Any],
    match: str,
) -> None:
    documents = _report_documents()
    mutate(documents)
    report = {
        "overall_status": "PASS WITH WARNINGS",
        "phase_3_may_proceed": True,
        "documents": documents,
    }
    path = tmp_path / "malformed_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(VectorStoreInputError, match=match):
        _load_inputs(corpus.processed_dir, path)


# ---------------------------------------------------------------------------
# VectorStoreService: init, indexing, idempotency, persistence, rebuild
# ---------------------------------------------------------------------------


def test_read_only_probes_do_not_initialise_the_database(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    db_dir = tmp_path / "chroma_db"
    store = _make_store(db_dir)
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)

    assert not store.collection_exists()
    stats = store.stats()
    assert stats.exists is False
    assert stats.count == 0
    assert stats.collection_name == COLLECTION
    assert stats.db_dir == str(db_dir.resolve())
    consistency = store.check_consistency(inputs)
    assert consistency.consistent is False
    assert consistency.exists is False
    assert consistency.indexed_count == 0
    assert consistency.reasons and "does not exist" in consistency.reasons[0]

    report = store.verify_index(inputs)
    assert report.passed is False
    assert report.indexed_records == 0
    assert report.embedding_dimension is None
    assert report.source_distribution == {}
    assert [check.name for check in report.checks] == list(VERIFICATION_CHECK_NAMES)
    assert all(check.passed is False for check in report.checks)
    assert not db_dir.exists()
    assert not (db_dir / "chroma.sqlite3").exists()


def test_constructor_validates_collection_name_dimension_and_model(
    tmp_path: Path,
) -> None:
    assert validate_collection_name("abc") == "abc"
    assert validate_collection_name("FinBase_Chunks-v1.test") == "FinBase_Chunks-v1.test"
    for bad_name in [
        "ab",
        "bad name",
        "-leading",
        "trailing-",
        "has..dots",
        "192.168.1.10",
        "slash/name",
        "x" * 513,
    ]:
        with pytest.raises(ValueError, match="Collection name"):
            validate_collection_name(bad_name)
        with pytest.raises(VectorStoreInputError, match="Collection name"):
            _make_store(tmp_path / "unused", collection=bad_name)

    for bad_dimension in [0, -1, True]:
        with pytest.raises(VectorStoreInputError, match="positive integer"):
            _make_store(tmp_path / "unused", dimension=bad_dimension)

    for bad_model in ["", "   "]:
        with pytest.raises(VectorStoreInputError, match="non-empty string"):
            _make_store(tmp_path / "unused", model=bad_model)


def test_store_rejects_mismatched_inputs_and_bad_batch_size_without_writing(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)

    dim_store = _make_store(tmp_path / "dim_db", dimension=8)
    with pytest.raises(VectorStoreInputError, match="configured for dimension 8"):
        dim_store.index_inputs(inputs)
    assert not (tmp_path / "dim_db").exists()

    model_store = _make_store(tmp_path / "model_db", model="someone/other-model")
    with pytest.raises(VectorStoreInputError, match="store is configured for"):
        model_store.index_inputs(inputs)
    assert not (tmp_path / "model_db").exists()

    store = _make_store(tmp_path / "args_db")
    for bad_batch_size in [0, -1, True]:
        with pytest.raises(VectorStoreInputError, match="batch_size"):
            store.index_inputs(inputs, batch_size=bad_batch_size)
    with pytest.raises(VectorStoreInputError, match="IndexInputs"):
        store.index_inputs(None)  # type: ignore[arg-type]

    bad_shape = dataclasses.replace(inputs, embeddings=inputs.embeddings[:-1])
    with pytest.raises(VectorStoreInputError, match="Embedding matrix shape"):
        store.index_inputs(bad_shape)

    zero_embeddings = np.zeros_like(inputs.embeddings)
    bad_values = dataclasses.replace(inputs, embeddings=zero_embeddings)
    with pytest.raises(VectorStoreInputError, match="failed validation"):
        store.index_inputs(bad_values)

    duplicate_chunks = (inputs.chunks[0], *inputs.chunks[:-1])
    duplicate_ids = dataclasses.replace(inputs, chunks=duplicate_chunks)
    with pytest.raises(VectorStoreInputError, match="duplicate chunk IDs"):
        store.index_inputs(duplicate_ids)
    assert not (tmp_path / "args_db").exists()


def test_existing_file_as_db_path_raises_clear_init_error(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    db_file = tmp_path / "not_a_directory"
    db_file.write_text("occupied", encoding="utf-8")
    store = _make_store(db_file)
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)

    with pytest.raises(VectorStoreInitError, match="not a directory"):
        store.index_inputs(inputs)


def test_index_creates_collection_in_batches_and_persists_records(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    db_dir = tmp_path / "chroma_db"
    store = _make_store(db_dir)
    before = _file_hashes(corpus.processed_dir)

    result = store.index_inputs(inputs, batch_size=4)

    assert _file_hashes(corpus.processed_dir) == before
    assert result.status == "created"
    assert result.rebuilt is False
    assert result.upserted_count == 9
    assert result.batch_count == 3
    assert result.deleted_stale_count == 0
    assert result.total_collection_count == 9
    assert result.source_chunk_count == 9
    assert result.embedding_dimension == DIM
    assert result.embedding_model == MODEL
    assert result.source_fingerprint == inputs.source_fingerprint
    assert result.needs_manual_review_count == 5
    assert result.collection_name == COLLECTION
    assert result.db_dir == str(db_dir.resolve())
    assert store.collection_exists()
    assert (db_dir / "chroma.sqlite3").is_file()

    stats = store.stats()
    assert stats.exists is True
    assert stats.count == 9
    assert stats.unique_chunk_ids == 9
    assert stats.embedding_dimension == DIM
    assert stats.embedding_model == MODEL
    assert stats.source_fingerprint == inputs.source_fingerprint
    assert stats.validation_status == "PASS WITH WARNINGS"
    assert stats.source_distribution == {"sample_a.pdf": 6, "sample_b.pdf": 3}
    assert stats.content_type_distribution == {
        "faq": 1,
        "front_matter": 2,
        "narrative": 5,
        "table": 1,
    }
    assert stats.needs_manual_review_count == 5
    assert stats.data_quality_flag_counts == {
        "ambiguous_table": 1,
        "currency_glyph_encoding": 4,
        "suspicious_text_page": 2,
        "truncated_amount": 1,
    }
    assert stats.source_validation_status_distribution == {"pass": 3, "warning": 6}
    assert stats.total_document_chars == sum(len(chunk.text) for chunk in inputs.chunks)
    expected_absent = {
        field: sum(1 for metadata in inputs.metadatas if not metadata[f"has_{field}"])
        for field in NULLABLE_METADATA_FIELDS
    }
    assert stats.nullable_metadata_counts == expected_absent

    collection = store._get_existing_collection()
    assert collection.name == COLLECTION
    assert store._collection_space(collection) == "cosine"
    assert collection.metadata["index_schema_version"] == 1
    assert collection.metadata["embedding_model"] == MODEL
    assert collection.metadata["embedding_dimension"] == DIM
    assert collection.metadata["chunk_count"] == 9
    assert collection.metadata["source_fingerprint"] == inputs.source_fingerprint
    assert collection.metadata["validation_status"] == "PASS WITH WARNINGS"
    assert collection.metadata["distance_space"] == "cosine"

    records = _collection_records(store)
    assert set(records) == set(inputs.chunk_ids)
    for chunk, expected_metadata, expected_embedding in zip(
        inputs.chunks, inputs.metadatas, inputs.embeddings
    ):
        record = records[chunk.chunk_id]
        assert record["document"] == chunk.text
        assert record["metadata"] == expected_metadata
        assert np.allclose(
            record["embedding"],
            expected_embedding.astype(np.float64),
            atol=1e-6,
        )


def test_repeated_indexing_is_an_idempotent_no_op(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    db_dir = tmp_path / "chroma_db"
    store = _make_store(db_dir)
    first = store.index_inputs(inputs, batch_size=4)
    assert first.status == "created"

    second = store.index_inputs(inputs, batch_size=4)
    assert second.status == "unchanged"
    assert second.upserted_count == 0
    assert second.batch_count == 0
    assert second.deleted_stale_count == 0
    assert second.total_collection_count == 9
    assert second.rebuilt is False
    assert second.source_fingerprint == inputs.source_fingerprint

    stats = store.stats()
    assert stats.count == 9
    assert stats.unique_chunk_ids == 9
    assert store.check_consistency(inputs).consistent is True


def test_persistence_after_reopen_and_full_verification(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    db_dir = tmp_path / "chroma_db"
    _make_store(db_dir).index_inputs(inputs, batch_size=4)

    clear_chroma_system_cache()
    reopened = _make_store(db_dir)

    assert reopened.collection_exists()
    stats = reopened.stats()
    assert stats.count == 9
    assert stats.unique_chunk_ids == 9
    assert stats.embedding_dimension == DIM
    assert stats.embedding_model == MODEL
    assert stats.source_fingerprint == inputs.source_fingerprint
    assert stats.source_distribution == {"sample_a.pdf": 6, "sample_b.pdf": 3}
    records = _collection_records(reopened)
    for chunk, expected_metadata, expected_embedding in zip(
        inputs.chunks, inputs.metadatas, inputs.embeddings
    ):
        assert records[chunk.chunk_id]["document"] == chunk.text
        assert records[chunk.chunk_id]["metadata"] == expected_metadata
        assert np.allclose(
            records[chunk.chunk_id]["embedding"],
            expected_embedding.astype(np.float64),
            atol=1e-6,
        )

    report = reopened.verify_index(inputs, reopen=True)
    assert report.passed is True
    assert report.collection_name == COLLECTION
    assert report.db_dir == str(db_dir.resolve())
    assert report.indexed_records == 9
    assert report.embedding_dimension == DIM
    assert report.source_distribution == {"sample_a.pdf": 6, "sample_b.pdf": 3}
    assert [check.name for check in report.checks] == list(VERIFICATION_CHECK_NAMES)
    assert all(check.passed for check in report.checks), [
        (check.name, check.detail) for check in report.checks if not check.passed
    ]

    consistency = reopened.check_consistency(inputs)
    assert consistency.consistent is True
    assert consistency.exists is True
    assert consistency.reasons == []
    assert consistency.indexed_count == 9
    assert consistency.indexed_fingerprint == inputs.source_fingerprint
    assert consistency.stored_embedding_model == MODEL
    assert consistency.stored_embedding_dimension == DIM

    # Idempotent even after reopening from disk.
    again = reopened.index_inputs(inputs)
    assert again.status == "unchanged"
    assert again.upserted_count == 0


def test_stale_records_are_detected_and_removed_on_resync(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    store = _make_store(tmp_path / "chroma_db")
    store.index_inputs(inputs)
    collection = store._get_existing_collection()
    collection.upsert(
        ids=["chk_stale"],
        embeddings=np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        documents=["stale record that is no longer in the source"],
        metadatas=[
            {
                "chunk_id": "chk_stale",
                "source": "old.pdf",
                "page_number": 7,
                "chunk_index": 0,
                "char_count": 48,
            }
        ],
    )
    assert collection.count() == 10

    consistency = store.check_consistency(inputs)
    assert consistency.consistent is False
    assert consistency.indexed_count == 10
    joined = " | ".join(consistency.reasons)
    assert "indexed ID(s) not in the current source chunk set" in joined
    assert "chk_stale" in joined

    result = store.index_inputs(inputs, batch_size=5)
    assert result.status == "updated"
    assert result.rebuilt is False
    assert result.upserted_count == 9
    assert result.batch_count == 2
    assert result.deleted_stale_count == 1
    assert result.total_collection_count == 9
    assert store.stats().count == 9
    assert "chk_stale" not in _collection_records(store)
    assert store.check_consistency(inputs).consistent is True
    assert store.verify_index(inputs).passed is True


def test_changed_source_set_updates_changed_records_and_removes_stale_ids(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    old_inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    store = _make_store(tmp_path / "chroma_db")
    store.index_inputs(old_inputs, batch_size=4)

    v2 = _make_v2_corpus(corpus)
    new_inputs = _load_inputs(v2.processed_dir, v2.report_path)
    assert len(new_inputs.chunks) == 8
    assert new_inputs.source_fingerprint != old_inputs.source_fingerprint

    consistency = store.check_consistency(new_inputs)
    assert consistency.consistent is False
    assert consistency.indexed_count == 9
    joined = " | ".join(consistency.reasons)
    assert "chk_a_p3_note" in joined
    assert "fingerprint" in joined

    result = store.index_inputs(new_inputs, batch_size=3)
    assert result.status == "updated"
    assert result.rebuilt is False
    assert result.source_chunk_count == 8
    assert result.upserted_count == 8
    assert result.batch_count == 3
    assert result.deleted_stale_count == 1
    assert result.total_collection_count == 8
    assert result.source_fingerprint == new_inputs.source_fingerprint

    records = _collection_records(store)
    assert set(records) == set(new_inputs.chunk_ids)
    assert "chk_a_p3_note" not in records
    changed_chunk = next(c for c in new_inputs.chunks if c.chunk_id == "chk_a_faq")
    changed_index = new_inputs.chunk_ids.index("chk_a_faq")
    assert records["chk_a_faq"]["document"] == changed_chunk.text
    assert records["chk_a_faq"]["metadata"] == new_inputs.metadatas[changed_index]
    assert np.allclose(
        records["chk_a_faq"]["embedding"],
        new_inputs.embeddings[changed_index].astype(np.float64),
        atol=1e-6,
    )

    stats = store.stats()
    assert stats.count == 8
    assert stats.unique_chunk_ids == 8
    assert stats.source_distribution == {"sample_a.pdf": 5, "sample_b.pdf": 3}
    assert stats.source_fingerprint == new_inputs.source_fingerprint
    assert store.check_consistency(new_inputs).consistent is True
    assert store.verify_index(new_inputs).passed is True


def test_rebuild_recreates_only_the_configured_collection(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    store = _make_store(tmp_path / "chroma_db")
    store.index_inputs(inputs)
    client = store._get_client()
    other = client.create_collection("other_collection_keep")
    other.upsert(
        ids=["other_1"],
        embeddings=np.asarray([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32),
        documents=["keep me untouched"],
        metadatas=[{"note": "untouched"}],
    )

    result = store.index_inputs(inputs, rebuild=True, batch_size=2)

    assert result.status == "rebuilt"
    assert result.rebuilt is True
    assert result.upserted_count == 9
    assert result.batch_count == 5
    assert result.deleted_stale_count == 0
    assert result.total_collection_count == 9
    names = sorted(
        item if isinstance(item, str) else str(getattr(item, "name", item))
        for item in client.list_collections()
    )
    assert names == sorted([COLLECTION, "other_collection_keep"])
    kept = client.get_collection("other_collection_keep")
    assert kept.count() == 1
    kept_data = kept.get(ids=["other_1"], include=["documents", "metadatas"])
    assert kept_data["documents"] == ["keep me untouched"]
    assert kept_data["metadatas"][0] == {"note": "untouched"}
    assert store.stats().count == 9
    assert store.check_consistency(inputs).consistent is True
    assert store.verify_index(inputs).passed is True


def test_rebuild_on_missing_collection_creates_it(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    store = _make_store(tmp_path / "chroma_db")

    result = store.index_inputs(inputs, rebuild=True)

    assert result.status == "created"
    assert result.rebuilt is False
    assert result.upserted_count == 9
    assert result.total_collection_count == 9
    assert store.verify_index(inputs).passed is True


def test_rebuild_is_the_explicit_escape_hatch_for_incompatible_existing_collection(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    db_dir = tmp_path / "chroma_db"
    store = _make_store(db_dir)
    client = store._get_client()
    legacy = client.create_collection(
        name=COLLECTION,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": MODEL,
            "embedding_dimension": 3,
        },
    )
    legacy.upsert(
        ids=["legacy_1"],
        embeddings=np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
        documents=["legacy vector"],
        metadatas=[{"chunk_id": "legacy_1"}],
    )

    with pytest.raises(VectorStoreInitError, match="stores dimension 3"):
        store.index_inputs(inputs)
    assert store.stats().count == 1

    result = store.index_inputs(inputs, rebuild=True, batch_size=4)
    assert result.status == "rebuilt"
    assert result.rebuilt is True
    assert result.total_collection_count == 9
    assert store.stats().count == 9
    assert store.verify_index(inputs).passed is True


def test_consistency_and_verification_detect_tampered_record(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    store = _make_store(tmp_path / "chroma_db")
    store.index_inputs(inputs)
    target = "chk_b_narr"
    position = inputs.chunk_ids.index(target)
    tampered_metadata = dict(inputs.metadatas[position])
    tampered_metadata["data_quality_flags"] = json.dumps(["currency_glyph_encoding"])
    tampered_metadata["data_quality_flag_count"] = 1
    tampered_metadata["needs_manual_review"] = True
    collection = store._get_existing_collection()
    collection.upsert(
        ids=[target],
        embeddings=(-inputs.embeddings[position : position + 1]).astype(np.float32),
        documents=[inputs.chunks[position].text + " tampered"],
        metadatas=[tampered_metadata],
    )

    consistency = store.check_consistency(inputs)
    assert consistency.consistent is False
    joined = " | ".join(consistency.reasons)
    assert "indexed document(s) differ" in joined
    assert "metadata record(s) differ" in joined
    assert "embedding vector(s) differ" in joined

    report = store.verify_index(inputs)
    assert report.passed is False
    failed = {check.name for check in report.checks if not check.passed}
    passed = {check.name for check in report.checks if check.passed}
    assert {
        "documents_match_source",
        "metadata_completeness",
        "embeddings_match_source",
        "data_quality_flags",
    } <= failed
    assert {
        "record_count",
        "unique_chunk_ids",
        "chunk_id_agreement",
        "embedding_dimension",
        "index_fingerprint",
    } <= passed

    repaired = store.index_inputs(inputs)
    assert repaired.status == "updated"
    assert repaired.upserted_count == 9
    assert store.verify_index(inputs).passed is True


def test_verification_detects_missing_indexed_record_and_sync_repairs_it(
    corpus: SyntheticCorpus, tmp_path: Path
) -> None:
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)
    store = _make_store(tmp_path / "chroma_db")
    store.index_inputs(inputs)
    store._get_existing_collection().delete(ids=["chk_a_faq"])

    consistency = store.check_consistency(inputs)
    assert consistency.consistent is False
    assert consistency.indexed_count == 8
    joined = " | ".join(consistency.reasons)
    assert "missing from the index" in joined
    assert "chk_a_faq" in joined

    report = store.verify_index(inputs)
    assert report.passed is False
    failed = {check.name for check in report.checks if not check.passed}
    assert {
        "record_count",
        "chunk_id_agreement",
        "metadata_completeness",
        "embeddings_match_source",
        "documents_match_source",
        "source_distribution",
        "data_quality_flags",
    } <= failed

    repaired = store.index_inputs(inputs)
    assert repaired.status == "updated"
    assert repaired.total_collection_count == 9
    assert repaired.deleted_stale_count == 0
    assert store.verify_index(inputs).passed is True


# ---------------------------------------------------------------------------
# CLI scripts
# ---------------------------------------------------------------------------


def test_index_documents_cli_creates_reports_stats_checks_and_rebuilds(
    corpus: SyntheticCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_dir = tmp_path / "cli_chroma_db"

    assert index_documents.main(_cli_args(corpus, db_dir, "--batch-size", "4")) == 0
    output = capsys.readouterr().out
    assert "status=created" in output
    assert "upserted=9" in output
    assert "batches=3" in output
    assert "collection_total=9" in output
    assert "Records (unique IDs):  9 (9)" in output
    assert "Needs manual review:   5 chunk(s)" in output
    assert "ambiguous_table=1" in output
    assert "truncated_amount=1" in output
    assert (db_dir / "chroma.sqlite3").is_file()

    assert index_documents.main(_cli_args(corpus, db_dir, "--batch-size", "4")) == 0
    output = capsys.readouterr().out
    assert "status=unchanged" in output
    assert "upserted=0" in output
    assert "batches=0" in output
    assert "No writes were needed" in output

    assert index_documents.main(_cli_args(corpus, db_dir, "--stats")) == 0
    output = capsys.readouterr().out
    assert "FinBase Phase 4 persistent ChromaDB vector store - statistics" in output
    assert "Records (unique IDs):  9 (9)" in output
    assert "sample_a.pdf=6, sample_b.pdf=3" in output
    assert "Embedding dimension:   4 (fixed once the collection is created)" in output

    assert index_documents.main(_cli_args(corpus, db_dir, "--check")) == 0
    output = capsys.readouterr().out
    assert "CONSISTENT" in output
    assert "Indexed records:   9" in output
    assert "Source chunks:     9" in output

    assert (
        index_documents.main(_cli_args(corpus, db_dir, "--rebuild", "--batch-size", "4"))
        == 0
    )
    output = capsys.readouterr().out
    assert "REBUILD" in output
    assert "status=rebuilt" in output
    assert "rebuilt=True" in output
    assert "collection_total=9" in output


def test_index_documents_cli_missing_index_and_mismatch_return_nonzero(
    corpus: SyntheticCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_db = tmp_path / "missing_db"

    assert index_documents.main(_cli_args(corpus, missing_db, "--stats")) == 1
    output = capsys.readouterr().out
    assert "NOT INDEXED" in output
    assert not missing_db.exists()

    assert index_documents.main(_cli_args(corpus, missing_db, "--check")) == 1
    captured = capsys.readouterr()
    assert "Index exists:      no" in captured.out
    assert "MISMATCH" in captured.err
    assert "does not exist" in captured.err
    assert not missing_db.exists()

    db_dir = tmp_path / "cli_chroma_db"
    assert index_documents.main(_cli_args(corpus, db_dir)) == 0
    capsys.readouterr()

    v2 = _make_v2_corpus(corpus)
    assert index_documents.main(_cli_args(v2, db_dir, "--check")) == 1
    captured = capsys.readouterr()
    assert "MISMATCH" in captured.err
    assert "chk_a_p3_note" in captured.err or "8 record(s)" in captured.err
    assert "fingerprint" in captured.err


def test_index_documents_cli_invalid_options_and_inputs_return_clear_codes(
    corpus: SyntheticCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_dir = tmp_path / "cli_chroma_db"

    with pytest.raises(SystemExit) as exc_info:
        index_documents.main(_cli_args(corpus, db_dir, "--rebuild", "--check"))
    assert exc_info.value.code == 2
    assert "--rebuild cannot be combined" in capsys.readouterr().err

    assert index_documents.main(_cli_args(corpus, db_dir, "--batch-size", "0")) == 2
    assert "--batch-size" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        index_documents.main(_cli_args(corpus, db_dir, "--rebuild", "--stats"))
    assert exc_info.value.code == 2
    assert "--rebuild cannot be combined" in capsys.readouterr().err

    invalid_collection = [
        "--processed-dir",
        str(corpus.processed_dir),
        "--db-dir",
        str(db_dir),
        "--collection",
        "bad name",
        "--validation-report",
        str(corpus.report_path),
    ]
    assert index_documents.main(invalid_collection) == 2
    assert "Invalid vector store configuration" in capsys.readouterr().err

    missing_inputs = _cli_args(corpus, db_dir)
    missing_inputs[1] = str(tmp_path / "does_not_exist")
    assert index_documents.main(missing_inputs) == 1
    assert "Cannot index" in capsys.readouterr().err

    wrong_dimension = _cli_args(corpus, db_dir, "--dimension", "8")
    assert index_documents.main(wrong_dimension) == 1
    assert "Cannot index" in capsys.readouterr().err
    assert not db_dir.exists()


def test_verify_vector_db_cli_checks_persistence_json_and_failure_cases(
    corpus: SyntheticCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_dir = tmp_path / "verify_db"
    inputs = _load_inputs(corpus.processed_dir, corpus.report_path)

    # Missing store: verification fails clearly and does not create the DB.
    assert (
        verify_vector_db.main(_cli_args(corpus, db_dir, "--expected-count", "9"))
        == 1
    )
    output = capsys.readouterr().out
    assert "Result: FAIL" in output
    assert "[FAIL] collection_exists" in output
    assert not db_dir.exists()

    assert index_documents.main(_cli_args(corpus, db_dir)) == 0
    capsys.readouterr()

    assert (
        verify_vector_db.main(_cli_args(corpus, db_dir, "--expected-count", "9"))
        == 0
    )
    output = capsys.readouterr().out
    assert "Result: PASS" in output
    assert "sample_a.pdf=6, sample_b.pdf=3" in output
    expected_checks = [
        *VERIFICATION_CHECK_NAMES,
        "expected_record_count",
    ]
    for name in expected_checks:
        assert f"[PASS] {name}:" in output

    report_path = tmp_path / "verification_report.json"
    assert (
        verify_vector_db.main(
            _cli_args(
                corpus,
                db_dir,
                "--expected-count",
                "9",
                "--json",
                "--output",
                str(report_path),
            )
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["collection_name"] == CLI_COLLECTION
    assert payload["indexed_records"] == 9
    assert payload["embedding_dimension"] == DIM
    assert payload["source_distribution"] == {
        "sample_a.pdf": 6,
        "sample_b.pdf": 3,
    }
    assert [check["name"] for check in payload["checks"]] == expected_checks
    assert json.loads(report_path.read_text(encoding="utf-8")) == payload

    assert (
        verify_vector_db.main(_cli_args(corpus, db_dir, "--expected-count", "10"))
        == 1
    )
    output = capsys.readouterr().out
    assert "Result: FAIL" in output
    assert "[FAIL] expected_record_count" in output

    store = _make_store(db_dir, collection=CLI_COLLECTION)
    target = "chk_b_narr"
    position = inputs.chunk_ids.index(target)
    store._get_existing_collection().upsert(
        ids=[target],
        embeddings=inputs.embeddings[position : position + 1],
        documents=[inputs.chunks[position].text + " tampered"],
        metadatas=[inputs.metadatas[position]],
    )
    assert verify_vector_db.main(_cli_args(corpus, db_dir)) == 1
    output = capsys.readouterr().out
    assert "Result: FAIL" in output
    assert "[FAIL] documents_match_source" in output


def test_verify_vector_db_cli_rejects_bad_expected_count_and_missing_inputs(
    corpus: SyntheticCorpus, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_dir = tmp_path / "verify_db"

    assert (
        verify_vector_db.main(_cli_args(corpus, db_dir, "--expected-count", "-1"))
        == 2
    )
    assert "--expected-count" in capsys.readouterr().err

    missing_inputs = _cli_args(corpus, db_dir)
    missing_inputs[1] = str(tmp_path / "missing_processed")
    assert verify_vector_db.main(missing_inputs) == 1
    assert "Verification could not start" in capsys.readouterr().err
    assert not db_dir.exists()


# ---------------------------------------------------------------------------
# Real Phase 3 corpus integration (temporary database only)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _REAL_ARTIFACTS_PRESENT,
    reason="Real Phase 3 processed artifacts / validation report are not present",
)
def test_real_phase3_corpus_indexes_1083_chunks_and_verifies(
    tmp_path: Path,
) -> None:
    inputs = load_index_inputs(
        _REAL_PROCESSED_DIR,
        validation_report_path=_REAL_REPORT_PATH,
        expected_dimension=384,
    )
    assert len(inputs.chunks) == 1083
    assert len(set(inputs.chunk_ids)) == 1083
    assert inputs.embedding_dimension == 384
    assert inputs.embeddings.shape == (1083, 384)
    assert inputs.validation_status == "PASS WITH WARNINGS"

    db_dir = tmp_path / "real_corpus_chroma_db"
    store = VectorStoreService(
        db_dir=db_dir,
        collection_name="real_corpus_verify",
        embedding_dimension=384,
        embedding_model=inputs.embedding_model,
    )
    result = store.index_inputs(inputs, batch_size=250)
    assert result.status == "created"
    assert result.upserted_count == 1083
    assert result.batch_count == 5
    assert result.total_collection_count == 1083
    assert result.needs_manual_review_count == 413

    stats = store.stats()
    assert stats.count == 1083
    assert stats.unique_chunk_ids == 1083
    assert stats.embedding_dimension == 384
    assert stats.source_distribution == {
        "sample_1.pdf": 180,
        "sample_2.pdf": 182,
        "sample_3.pdf": 187,
        "sample_4.pdf": 180,
        "sample_5.pdf": 178,
        "sample_6.pdf": 176,
    }
    assert stats.content_type_distribution == {
        "faq": 600,
        "front_matter": 18,
        "narrative": 348,
        "table": 117,
    }
    assert stats.needs_manual_review_count == 413
    assert stats.data_quality_flag_counts == {
        "ambiguous_table": 11,
        "currency_glyph_encoding": 365,
        "suspicious_text_page": 82,
        "truncated_amount": 18,
    }
    assert stats.validation_status == "PASS WITH WARNINGS"

    report = store.verify_index(inputs, reopen=True)
    assert report.passed is True, [
        (check.name, check.detail) for check in report.checks if not check.passed
    ]
    assert report.indexed_records == 1083
    assert report.embedding_dimension == 384
    assert len(report.checks) == len(VERIFICATION_CHECK_NAMES)

    clear_chroma_system_cache()
    reopened = VectorStoreService(
        db_dir=db_dir,
        collection_name="real_corpus_verify",
        embedding_dimension=384,
        embedding_model=inputs.embedding_model,
    )
    again = reopened.index_inputs(inputs)
    assert again.status == "unchanged"
    assert again.upserted_count == 0
    assert again.deleted_stale_count == 0
