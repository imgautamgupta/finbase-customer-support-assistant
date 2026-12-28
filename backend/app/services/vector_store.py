"""ChromaDB-backed persistent vector store for Phase 4.

Phase 4 indexes the **existing** Phase 3 artifacts only:

* ``chunks.jsonl``            - deterministic chunk records + metadata
* ``embeddings.npz``          - pre-computed 384-dim local embeddings
* ``embedding_manifest.json`` - model identity, dimension, ordered chunk IDs
* ``dataset_validation.json`` - Part A findings used for data-quality metadata

Embeddings are loaded and verified, never regenerated here. No retrieval,
LLM or chat logic lives in this module; it exposes a clean indexing, statistics,
consistency-check and verification interface for future phases.

Persistence is a local ChromaDB ``PersistentClient`` under ``CHROMA_DB_DIR``
(default ``backend/data/chroma_db``, gitignored). The configured collection is
stored with cosine distance; chunk IDs are the ChromaDB record IDs, so repeated
indexing is an idempotent, batched upsert with deterministic fingerprints.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.config import DEFAULT_EMBEDDING_MODEL, Settings, get_settings
from app.schemas.chunk_schema import ChunkRecord, EmbeddingManifest
from app.schemas.vector_store_schema import (
    CollectionStats,
    IndexConsistency,
    IndexResult,
    VerificationCheck,
    VerificationReport,
)
from app.services.chunking import CHUNKS_FILENAME, read_chunks_jsonl
from app.services.dataset_validator import FAIL, VALIDATION_JSON_NAME
from app.services.embedding_service import (
    EMBEDDINGS_FILENAME,
    EMBEDDING_MANIFEST_FILENAME,
    EmbeddingError,
    read_embeddings,
    validate_embeddings,
)

INDEX_SCHEMA_VERSION = 1
DEFAULT_INDEX_BATCH_SIZE = 100
READ_PAGE_SIZE = 500
COSINE_SPACE = "cosine"
EMBEDDING_VERBATIM_TOLERANCE = 1e-6

# ChromaDB rejects ``None`` metadata values and nested lists, so nullable chunk
# fields are omitted when absent and presence is recorded with booleans.
NULLABLE_METADATA_FIELDS: tuple[str, ...] = (
    "category",
    "section",
    "subsection",
    "policy_reference",
)
ALWAYS_PRESENT_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "chunk_id",
        "source",
        "page_number",
        "chunk_index",
        "char_count",
        "content_type",
        "clause_references",
        "clause_reference_count",
        "data_quality_flags",
        "data_quality_flag_count",
        "needs_manual_review",
        "source_validation_status",
        "null_metadata_fields",
        "has_category",
        "has_section",
        "has_subsection",
        "has_policy_reference",
    }
)
VERIFICATION_CHECK_NAMES: tuple[str, ...] = (
    "database_initialized",
    "collection_exists",
    "collection_name",
    "record_count",
    "unique_chunk_ids",
    "chunk_id_agreement",
    "embedding_dimension",
    "embedding_values",
    "embeddings_match_source",
    "documents_match_source",
    "metadata_completeness",
    "source_distribution",
    "data_quality_flags",
    "index_fingerprint",
    "persistence_after_reopen",
)

_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$")
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_I_AMOUNT = re.compile(r"(?<![A-Za-z0-9])I(?=\d)")
_TABLE_MARKER = re.compile(r"^\[Table (\d+)\]")
_FAQ_MARKER = re.compile(r"^Q\d+:")

# Data-quality flag names (stored as a JSON array in ``data_quality_flags``).
FLAG_AMBIGUOUS_TABLE = "ambiguous_table"
FLAG_TRUNCATED_AMOUNT = "truncated_amount"
FLAG_CURRENCY_GLYPH = "currency_glyph_encoding"
FLAG_SUSPICIOUS_TEXT_PAGE = "suspicious_text_page"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class VectorStoreError(RuntimeError):
    """Base error for Phase 4 vector-store operations."""


class VectorStoreInputError(VectorStoreError):
    """Missing/invalid Phase 3 inputs or validation report; indexing must stop."""


class VectorStoreInitError(VectorStoreError):
    """ChromaDB could not be imported, initialized or opened."""


class VectorStoreWriteError(VectorStoreError):
    """ChromaDB failed while upserting, deleting or updating metadata."""


# ---------------------------------------------------------------------------
# Validation report -> data-quality findings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DocumentQualityFindings:
    """Quality findings for one source PDF, taken from the Part A report."""

    source: str
    status: str
    suspicious_pages: frozenset[int]
    ambiguous_tables: frozenset[tuple[int, int]]  # (page, 1-based table index)
    truncated_amounts: tuple[tuple[int, str], ...]  # (page, exact extracted value)
    currency_glyph_defect: bool


@dataclass(frozen=True)
class IndexInputs:
    """Validated Phase 3 inputs + derived ChromaDB payloads for one index run."""

    chunks: tuple[ChunkRecord, ...]
    embeddings: np.ndarray
    manifest: EmbeddingManifest
    metadatas: tuple[dict[str, str | int | float | bool], ...]
    quality: dict[str, DocumentQualityFindings]
    validation_status: str
    embedding_model: str
    embedding_dimension: int
    source_fingerprint: str

    @property
    def chunk_ids(self) -> list[str]:
        return [chunk.chunk_id for chunk in self.chunks]


@dataclass(frozen=True)
class VectorQueryMatch:
    """One read-only ChromaDB similarity match for a query vector.

    ``distance`` is ChromaDB's cosine distance (0.0 = identical direction,
    2.0 = opposite). It is a distance, not a relevance or correctness score;
    the retrieval layer derives ``relevance_score = 1 - distance``.
    """

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float


def validate_collection_name(name: str) -> str:
    """Validate a ChromaDB-compatible collection name and return it unchanged."""

    if (
        not isinstance(name, str)
        or not _COLLECTION_NAME_RE.fullmatch(name)
        or ".." in name
        or _IPV4_RE.fullmatch(name)
    ):
        raise ValueError(
            "Collection name must be 3-512 characters from [a-zA-Z0-9._-], start "
            "and end with an alphanumeric character, contain no '..', and not be "
            f"an IP address, got {name!r}."
        )
    return name


def load_validation_report(path: str | Path) -> dict[str, Any]:
    """Read the Part A validation report; refuse to index on FAIL or bad data."""

    report_path = Path(path)
    if not report_path.is_file():
        raise VectorStoreInputError(
            f"Validation report not found: {report_path}. Run "
            "`python -m app.scripts.validate_dataset --data-dir ..\\pdfs` first so "
            "data-quality warnings can be attached to indexed chunks."
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VectorStoreInputError(
            f"Could not read validation report {report_path}: {exc}"
        ) from exc
    if not isinstance(report, dict):
        raise VectorStoreInputError(
            f"Validation report {report_path} must contain a JSON object."
        )
    overall = report.get("overall_status")
    if not isinstance(overall, str) or not overall.strip():
        raise VectorStoreInputError(
            f"Validation report {report_path} is missing 'overall_status'."
        )
    if overall.strip().upper() == FAIL or report.get("phase_3_may_proceed") is False:
        raise VectorStoreInputError(
            f"Dataset validation status is {overall!r}; refusing to index until the "
            "reported failures are fixed and validate_dataset passes. "
            f"See {report_path}."
        )
    if not isinstance(report.get("documents"), list) or not report["documents"]:
        raise VectorStoreInputError(
            f"Validation report {report_path} contains no document entries."
        )
    return report


def _require_mapping(entry: Any, *, context: str) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise VectorStoreInputError(
            f"Malformed validation report: {context} must be an object."
        )
    return entry


def _require_int(entry: dict[str, Any], key: str, *, context: str) -> int:
    if key not in entry:
        raise VectorStoreInputError(
            f"Malformed validation report: {context} is missing {key!r}."
        )
    value = entry[key]
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise VectorStoreInputError(
            f"Malformed validation report: {context}.{key} must be an integer."
        )
    try:
        return int(value)
    except ValueError as exc:
        raise VectorStoreInputError(
            f"Malformed validation report: {context}.{key} must be an integer, got {value!r}."
        ) from exc


def build_quality_findings(report: dict[str, Any]) -> dict[str, DocumentQualityFindings]:
    """Parse actual validation findings per source document.

    Only findings present in the report are used; missing keys raise instead of
    silently assuming a document has no warnings.
    """

    findings: dict[str, DocumentQualityFindings] = {}
    documents = report.get("documents")
    if not isinstance(documents, list) or not documents:
        raise VectorStoreInputError("Validation report contains no document entries.")
    for index, raw_document in enumerate(documents):
        context = f"documents[{index}]"
        document = _require_mapping(raw_document, context=context)
        source = document.get("source")
        if not isinstance(source, str) or not source.strip():
            raise VectorStoreInputError(
                f"Malformed validation report: {context}.source must be a non-empty string."
            )
        if source in findings:
            raise VectorStoreInputError(
                f"Malformed validation report: duplicate document entry for {source!r}."
            )
        status = document.get("status")
        if not isinstance(status, str) or not status.strip():
            raise VectorStoreInputError(
                f"Malformed validation report: {context}.status must be a non-empty string."
            )
        for required_key in (
            "suspicious_pages",
            "tables",
            "truncated_amount_matches",
            "currency_encoding",
        ):
            if required_key not in document:
                raise VectorStoreInputError(
                    f"Malformed validation report: {context} ({source}) is missing "
                    f"{required_key!r}."
                )
        suspicious_raw = document["suspicious_pages"]
        tables_raw = document["tables"]
        truncated_raw = document["truncated_amount_matches"]
        currency_raw = document["currency_encoding"]
        if not isinstance(suspicious_raw, list) or not isinstance(tables_raw, list):
            raise VectorStoreInputError(
                f"Malformed validation report: {context} ({source}) suspicious_pages "
                "and tables must be lists."
            )
        if not isinstance(truncated_raw, list) or not isinstance(currency_raw, dict):
            raise VectorStoreInputError(
                f"Malformed validation report: {context} ({source}) "
                "truncated_amount_matches must be a list and currency_encoding an object."
            )
        suspicious_pages = frozenset(
            _require_int({"page": page}, "page", context=f"{context}.suspicious_pages")
            for page in suspicious_raw
        )
        ambiguous_tables: set[tuple[int, int]] = set()
        for table_index, raw_table in enumerate(tables_raw):
            table_context = f"{context}.tables[{table_index}]"
            table = _require_mapping(raw_table, context=table_context)
            page = _require_int(table, "page", context=table_context)
            number = _require_int(table, "table_index", context=table_context)
            needs_review = bool(table.get("needs_manual_review")) or bool(
                table.get("extraction_failed")
            )
            if needs_review:
                ambiguous_tables.add((page, number))
        truncated: list[tuple[int, str]] = []
        for match_index, raw_match in enumerate(truncated_raw):
            match_context = f"{context}.truncated_amount_matches[{match_index}]"
            match = _require_mapping(raw_match, context=match_context)
            page = _require_int(match, "page", context=match_context)
            value = match.get("value")
            if not isinstance(value, str) or not value:
                raise VectorStoreInputError(
                    f"Malformed validation report: {match_context}.value must be a "
                    "non-empty string."
                )
            truncated.append((page, value))
        if "defect_detected" not in currency_raw:
            raise VectorStoreInputError(
                f"Malformed validation report: {context} ({source}) "
                "currency_encoding is missing 'defect_detected'."
            )
        findings[source] = DocumentQualityFindings(
            source=source,
            status=status.strip(),
            suspicious_pages=suspicious_pages,
            ambiguous_tables=frozenset(ambiguous_tables),
            truncated_amounts=tuple(truncated),
            currency_glyph_defect=bool(currency_raw["defect_detected"]),
        )
    return findings


# ---------------------------------------------------------------------------
# Derived metadata / quality flags
# ---------------------------------------------------------------------------


def chunk_content_type(chunk: ChunkRecord) -> str:
    """Classify a chunk for metadata/filtering without interpreting its values."""

    stripped = chunk.text.lstrip()
    if _TABLE_MARKER.match(stripped):
        return "table"
    if _FAQ_MARKER.match(stripped):
        return "faq"
    if chunk.section is None:
        return "front_matter"
    return "narrative"


def _contains_reported_truncated_amount(
    text: str, page: int, findings: DocumentQualityFindings
) -> bool:
    for match_page, value in findings.truncated_amounts:
        if match_page != page:
            continue
        # The lookahead avoids treating a complete amount such as "I5,00,000"
        # as containing the truncated value "I5,00,0".
        pattern = r"(?<![A-Za-z0-9])" + re.escape(value) + r"(?!\d)"
        if re.search(pattern, text):
            return True
    return False


def derive_data_quality_flags(
    chunk: ChunkRecord, findings: DocumentQualityFindings
) -> list[str]:
    """Map actual validation findings to one chunk; sorted, deterministic."""

    flags: set[str] = set()
    table_match = _TABLE_MARKER.match(chunk.text.lstrip())
    if table_match and (chunk.page_number, int(table_match.group(1))) in findings.ambiguous_tables:
        flags.add(FLAG_AMBIGUOUS_TABLE)
    if _contains_reported_truncated_amount(chunk.text, chunk.page_number, findings):
        flags.add(FLAG_TRUNCATED_AMOUNT)
    if findings.currency_glyph_defect and _I_AMOUNT.search(chunk.text):
        flags.add(FLAG_CURRENCY_GLYPH)
    if chunk.page_number in findings.suspicious_pages:
        flags.add(FLAG_SUSPICIOUS_TEXT_PAGE)
    return sorted(flags)


def build_chunk_metadata(
    chunk: ChunkRecord, findings: DocumentQualityFindings
) -> dict[str, str | int | float | bool]:
    """Build flat, ChromaDB-compatible metadata for one chunk.

    * Nullable fields (``category``, ``section``, ``subsection``,
      ``policy_reference``) are omitted when ``None`` and recorded via
      ``has_<field>`` / ``null_metadata_fields`` instead of inventing values.
    * ``clause_references`` and ``data_quality_flags`` are JSON array strings.
    * The chunk text is not part of metadata; Chroma stores it as the document.
    """

    flags = derive_data_quality_flags(chunk, findings)
    nullable_values: dict[str, str | None] = {
        "category": chunk.category,
        "section": chunk.section,
        "subsection": chunk.subsection,
        "policy_reference": chunk.policy_reference,
    }
    null_fields = sorted(
        name for name in NULLABLE_METADATA_FIELDS if nullable_values[name] is None
    )
    metadata: dict[str, str | int | float | bool] = {
        "chunk_id": chunk.chunk_id,
        "source": chunk.source,
        "page_number": int(chunk.page_number),
        "chunk_index": int(chunk.chunk_index),
        "char_count": int(chunk.char_count),
        "content_type": chunk_content_type(chunk),
        "clause_references": json.dumps(chunk.clause_references, ensure_ascii=False),
        "clause_reference_count": len(chunk.clause_references),
        "data_quality_flags": json.dumps(flags, ensure_ascii=False),
        "data_quality_flag_count": len(flags),
        "needs_manual_review": bool(flags),
        "source_validation_status": findings.status,
        "null_metadata_fields": json.dumps(null_fields, ensure_ascii=False),
        "has_category": chunk.category is not None,
        "has_section": chunk.section is not None,
        "has_subsection": chunk.subsection is not None,
        "has_policy_reference": chunk.policy_reference is not None,
    }
    for name in NULLABLE_METADATA_FIELDS:
        value = nullable_values[name]
        if value is not None:
            metadata[name] = value
    return metadata


def compute_source_fingerprint(
    chunks: Sequence[ChunkRecord],
    embeddings: np.ndarray,
    metadatas: Sequence[dict[str, Any]],
    *,
    embedding_model: str,
    embedding_dimension: int,
) -> str:
    """SHA-256 over chunk IDs, texts, metadata and float32 embedding rows."""

    matrix = np.ascontiguousarray(embeddings, dtype="<f4")
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        raise VectorStoreInputError(
            "Cannot fingerprint source: embedding matrix shape "
            f"{tuple(matrix.shape)} does not match {len(chunks)} chunk(s)."
        )
    digest = hashlib.sha256()
    digest.update(f"finbase-index-v{INDEX_SCHEMA_VERSION}\0".encode("ascii"))
    digest.update(embedding_model.encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(int(embedding_dimension)).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(len(chunks)).encode("ascii"))
    digest.update(b"\0")
    for index, (chunk, metadata) in enumerate(zip(chunks, metadatas)):
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(chunk.text.encode("utf-8"))
        digest.update(b"\0")
        canonical = json.dumps(metadata, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest.update(canonical.encode("utf-8"))
        digest.update(b"\0")
        digest.update(matrix[index].tobytes(order="C"))
        digest.update(b"\0")
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Loading and validating existing Phase 3 artifacts
# ---------------------------------------------------------------------------


def _first_sequence_difference(left: Sequence[str], right: Sequence[str]) -> str:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return f"first difference at position {index}: {a!r} vs {b!r}"
    if len(left) != len(right):
        return f"different lengths ({len(left)} vs {len(right)})"
    return "sequences are identical"


def load_index_inputs(
    processed_dir: str | Path,
    *,
    validation_report_path: str | Path,
    expected_dimension: int,
    expected_model: str = DEFAULT_EMBEDDING_MODEL,
) -> IndexInputs:
    """Load and validate existing chunks/embeddings/manifest/validation report.

    Raises :class:`VectorStoreInputError` with a clear message if any check
    fails. Nothing is regenerated, rewritten or silently skipped.
    """

    if isinstance(expected_dimension, bool) or not isinstance(expected_dimension, int) or expected_dimension < 1:
        raise VectorStoreInputError("expected_dimension must be a positive integer.")
    if not isinstance(expected_model, str) or not expected_model.strip():
        raise VectorStoreInputError("expected_model must be a non-empty string.")
    expected_model = expected_model.strip()

    processed_path = Path(processed_dir)
    chunks_path = processed_path / CHUNKS_FILENAME
    embeddings_path = processed_path / EMBEDDINGS_FILENAME
    manifest_path = processed_path / EMBEDDING_MANIFEST_FILENAME
    for label, path in (
        ("chunks file", chunks_path),
        ("embeddings file", embeddings_path),
        ("embedding manifest", manifest_path),
    ):
        if not path.is_file():
            raise VectorStoreInputError(
                f"Missing {label}: {path}. Run "
                "`python -m app.scripts.build_chunks --data-dir ..\\pdfs` first."
            )

    try:
        chunks = read_chunks_jsonl(chunks_path)
    except Exception as exc:
        raise VectorStoreInputError(
            f"Could not read chunks from {chunks_path}: {exc}"
        ) from exc
    if not chunks:
        raise VectorStoreInputError(
            f"No chunks found in {chunks_path}; refusing to index an empty corpus."
        )
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    try:
        embeddings, embedding_ids, raw_manifest = read_embeddings(processed_path)
    except EmbeddingError as exc:
        raise VectorStoreInputError(f"Could not load persisted embeddings: {exc}") from exc
    except Exception as exc:
        raise VectorStoreInputError(
            f"Could not read persisted embeddings under {processed_path}: {exc}"
        ) from exc
    try:
        manifest = EmbeddingManifest.model_validate(raw_manifest)
    except Exception as exc:
        raise VectorStoreInputError(
            f"Invalid embedding manifest {manifest_path}: {exc}"
        ) from exc

    duplicate_ids = sorted(cid for cid, count in Counter(chunk_ids).items() if count > 1)
    if duplicate_ids:
        raise VectorStoreInputError(
            "chunks.jsonl contains duplicate chunk IDs: " + ", ".join(duplicate_ids[:5])
        )
    for chunk in chunks:
        if chunk.char_count != len(chunk.text):
            raise VectorStoreInputError(
                f"Chunk {chunk.chunk_id} has char_count={chunk.char_count} but its text "
                f"is {len(chunk.text)} character(s) long; rebuild chunks.jsonl."
            )

    if manifest.chunks_file != CHUNKS_FILENAME or manifest.embeddings_file != EMBEDDINGS_FILENAME:
        raise VectorStoreInputError(
            "embedding_manifest.json does not describe the expected files "
            f"({manifest.chunks_file!r}, {manifest.embeddings_file!r}); expected "
            f"({CHUNKS_FILENAME!r}, {EMBEDDINGS_FILENAME!r})."
        )
    if manifest.embedding_model != expected_model:
        raise VectorStoreInputError(
            "Embedding model mismatch: embedding_manifest.json records "
            f"{manifest.embedding_model!r}, but the configured model is {expected_model!r}. "
            "Refusing to index vectors under a different model identity; set "
            "EMBEDDING_MODEL to match or rebuild embeddings with the configured model."
        )
    if embeddings.ndim != 2:
        raise VectorStoreInputError(
            f"embeddings.npz must contain a 2-D matrix, got shape {tuple(embeddings.shape)}."
        )
    if manifest.dimension != expected_dimension:
        raise VectorStoreInputError(
            "Embedding dimension mismatch: embedding_manifest.json records "
            f"dimension {manifest.dimension}, but EMBEDDING_DIMENSION is "
            f"{expected_dimension}."
        )
    if embeddings.shape[1] != expected_dimension:
        raise VectorStoreInputError(
            f"embeddings.npz has dimension {embeddings.shape[1]}, but "
            f"EMBEDDING_DIMENSION is {expected_dimension}."
        )
    if manifest.chunk_count != len(chunks):
        raise VectorStoreInputError(
            "Chunk count mismatch: embedding_manifest.json records "
            f"{manifest.chunk_count} chunk(s), but chunks.jsonl contains {len(chunks)}."
        )
    if embeddings.shape[0] != len(chunks):
        raise VectorStoreInputError(
            "Chunk/embedding count mismatch: chunks.jsonl contains "
            f"{len(chunks)} chunk(s) but embeddings.npz has {embeddings.shape[0]} row(s)."
        )
    if embedding_ids != chunk_ids:
        raise VectorStoreInputError(
            "Chunk-to-embedding alignment failed: chunk_ids in embeddings.npz do not "
            f"match chunks.jsonl order ({_first_sequence_difference(embedding_ids, chunk_ids)})."
        )
    if manifest.chunk_ids != chunk_ids:
        raise VectorStoreInputError(
            "Chunk-to-embedding alignment failed: chunk_ids in embedding_manifest.json "
            f"do not match chunks.jsonl order ({_first_sequence_difference(manifest.chunk_ids, chunk_ids)})."
        )
    try:
        matrix = validate_embeddings(
            embeddings,
            chunk_ids=chunk_ids,
            expected_dimension=expected_dimension,
            normalized=manifest.normalized,
        )
    except EmbeddingError as exc:
        raise VectorStoreInputError(
            f"Persisted embeddings failed validation: {exc}"
        ) from exc

    report = load_validation_report(validation_report_path)
    findings = build_quality_findings(report)
    missing_sources = sorted({chunk.source for chunk in chunks} - set(findings))
    if missing_sources:
        raise VectorStoreInputError(
            "Validation report does not cover chunk source(s): "
            + ", ".join(missing_sources)
            + ". Rerun validate_dataset on the current PDFs."
        )
    validation_status = str(report["overall_status"]).strip()
    metadatas = tuple(
        build_chunk_metadata(chunk, findings[chunk.source]) for chunk in chunks
    )
    fingerprint = compute_source_fingerprint(
        chunks,
        matrix,
        metadatas,
        embedding_model=manifest.embedding_model,
        embedding_dimension=manifest.dimension,
    )
    return IndexInputs(
        chunks=tuple(chunks),
        embeddings=matrix,
        manifest=manifest,
        metadatas=metadatas,
        quality=findings,
        validation_status=validation_status,
        embedding_model=manifest.embedding_model,
        embedding_dimension=manifest.dimension,
        source_fingerprint=fingerprint,
    )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _decode_json_list(value: Any) -> list[str] | None:
    if not isinstance(value, str):
        return None
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded, list) or not all(isinstance(item, str) for item in decoded):
        return None
    return decoded


def clear_chroma_system_cache() -> None:
    """Drop ChromaDB's in-process client cache so the store is reopened from disk."""

    from chromadb.api.shared_system_client import SharedSystemClient

    SharedSystemClient.clear_system_cache()
    clear_vector_store_service_cache()


# ---------------------------------------------------------------------------
# Vector store service
# ---------------------------------------------------------------------------


class VectorStoreService:
    """Persistent local ChromaDB collection containing Phase 3 chunks/vectors."""

    def __init__(
        self,
        *,
        db_dir: str | Path,
        collection_name: str,
        embedding_dimension: int = 384,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    ) -> None:
        try:
            validated_name = validate_collection_name(collection_name)
        except ValueError as exc:
            raise VectorStoreInputError(str(exc)) from exc
        if (
            isinstance(embedding_dimension, bool)
            or not isinstance(embedding_dimension, int)
            or embedding_dimension < 1
        ):
            raise VectorStoreInputError("embedding_dimension must be a positive integer.")
        if not isinstance(embedding_model, str) or not embedding_model.strip():
            raise VectorStoreInputError("embedding_model must be a non-empty string.")
        self.db_dir = Path(db_dir).expanduser().resolve()
        self.collection_name = validated_name
        self.embedding_dimension = embedding_dimension
        self.embedding_model = embedding_model.strip()
        self._client: Any | None = None
        self._query_collection: Any | None = None
        self._collection_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "VectorStoreService":
        """Return the process-level store for these settings (shared client)."""

        return get_vector_store_service_from_settings(settings or get_settings())

    # -- ChromaDB lifecycle -------------------------------------------------

    @staticmethod
    def _chromadb_modules() -> tuple[Any, Any]:
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
        except Exception as exc:
            raise VectorStoreInitError(
                "ChromaDB could not be imported. Install the Phase 4 dependencies "
                f"with `pip install -r requirements.txt`: {exc}"
            ) from exc
        return chromadb, ChromaSettings

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self.db_dir.exists() and not self.db_dir.is_dir():
            raise VectorStoreInitError(
                f"ChromaDB path exists but is not a directory: {self.db_dir}"
            )
        chromadb, chroma_settings = self._chromadb_modules()
        try:
            self.db_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(self.db_dir),
                settings=chroma_settings(
                    anonymized_telemetry=False,
                    allow_reset=False,
                ),
            )
        except VectorStoreInitError:
            raise
        except Exception as exc:
            raise VectorStoreInitError(
                f"Could not initialize persistent ChromaDB at {self.db_dir}: {exc}"
            ) from exc
        self._client = client
        return client

    def _list_collection_names(self, client: Any) -> list[str]:
        try:
            collections = client.list_collections()
        except Exception as exc:
            raise VectorStoreInitError(
                f"Could not list ChromaDB collections in {self.db_dir}: {exc}"
            ) from exc
        return [
            item if isinstance(item, str) else str(getattr(item, "name", item))
            for item in collections
        ]

    def collection_exists(self) -> bool:
        """Check for the configured collection without creating a database."""

        if self._client is None and not (self.db_dir / "chroma.sqlite3").is_file():
            return False
        client = self._get_client()
        return self.collection_name in self._list_collection_names(client)

    def _get_existing_collection(self) -> Any | None:
        if not self.collection_exists():
            return None
        client = self._get_client()
        try:
            return client.get_collection(self.collection_name)
        except Exception as exc:
            raise VectorStoreInitError(
                f"Could not open ChromaDB collection {self.collection_name!r} in "
                f"{self.db_dir}: {exc}"
            ) from exc

    def _invalidate_query_collection(self) -> None:
        with self._collection_lock:
            self._query_collection = None

    def _get_query_collection(self) -> Any:
        """Resolve and validate the collection once, then reuse the handle."""

        cached = self._query_collection
        if cached is not None:
            return cached
        with self._collection_lock:
            if self._query_collection is not None:
                return self._query_collection
            if not self.collection_exists():
                raise VectorStoreInitError(
                    f"ChromaDB collection {self.collection_name!r} is not available in "
                    f"{self.db_dir}. Build the persistent index first with "
                    "`python -m app.scripts.index_documents`."
                )
            collection = self._get_existing_collection()
            if collection is None:
                raise VectorStoreInitError(
                    f"ChromaDB collection {self.collection_name!r} could not be opened in "
                    f"{self.db_dir}."
                )
            self._guard_existing_collection(collection)
            self._query_collection = collection
            return collection

    def warm_up(self) -> bool:
        """Open and validate the existing read-only collection without writing.

        Returns ``False`` when the database or collection is missing; the
        directory is never created by this method.
        """

        if not self.collection_exists():
            return False
        self._get_query_collection()
        return True

    @staticmethod
    def _collection_space(collection: Any) -> str | None:
        try:
            configuration = collection.configuration or {}
            hnsw = configuration.get("hnsw") or {}
            space = hnsw.get("space")
            if space:
                return str(space)
        except Exception:
            pass
        metadata = collection.metadata or {}
        space = metadata.get("hnsw:space") or metadata.get("distance_space")
        return str(space) if space else None

    def _base_collection_metadata(
        self,
        *,
        fingerprint: str,
        chunk_count: int,
        validation_status: str,
    ) -> dict[str, str | int]:
        return {
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "chunk_count": int(chunk_count),
            "source_fingerprint": fingerprint,
            "validation_status": validation_status,
            "distance_space": COSINE_SPACE,
        }

    def _create_collection(
        self,
        *,
        fingerprint: str,
        chunk_count: int,
        validation_status: str,
    ) -> Any:
        client = self._get_client()
        metadata = self._base_collection_metadata(
            fingerprint=fingerprint,
            chunk_count=chunk_count,
            validation_status=validation_status,
        )
        try:
            collection = client.create_collection(
                name=self.collection_name,
                metadata={**metadata, "hnsw:space": COSINE_SPACE},
            )
            # ChromaDB only accepts ``hnsw:space`` at creation time; re-applying
            # the uniform metadata afterwards keeps the schema identical to an
            # incrementally updated collection while retaining cosine distance.
            collection.modify(metadata=metadata)
        except Exception as exc:
            raise VectorStoreInitError(
                f"Could not create ChromaDB collection {self.collection_name!r} in "
                f"{self.db_dir}: {exc}"
            ) from exc
        self._invalidate_query_collection()
        return collection

    # -- Input validation ---------------------------------------------------

    def _validate_inputs_for_service(self, inputs: IndexInputs) -> None:
        if not isinstance(inputs, IndexInputs):
            raise VectorStoreInputError("inputs must be an IndexInputs instance from load_index_inputs().")
        if not inputs.chunks:
            raise VectorStoreInputError("No chunks were supplied for indexing.")
        if len(inputs.chunks) != len(inputs.metadatas):
            raise VectorStoreInputError(
                f"{len(inputs.chunks)} chunk(s) but {len(inputs.metadatas)} metadata record(s)."
            )
        if inputs.embedding_model != self.embedding_model:
            raise VectorStoreInputError(
                f"Inputs were built for model {inputs.embedding_model!r}, but this store "
                f"is configured for {self.embedding_model!r}."
            )
        if inputs.embedding_dimension != self.embedding_dimension:
            raise VectorStoreInputError(
                f"Inputs have dimension {inputs.embedding_dimension}, but this store is "
                f"configured for dimension {self.embedding_dimension}."
            )
        if inputs.embeddings.ndim != 2 or inputs.embeddings.shape != (
            len(inputs.chunks),
            self.embedding_dimension,
        ):
            raise VectorStoreInputError(
                f"Embedding matrix shape {tuple(inputs.embeddings.shape)} does not match "
                f"({len(inputs.chunks)}, {self.embedding_dimension})."
            )
        chunk_ids = inputs.chunk_ids
        if len(set(chunk_ids)) != len(chunk_ids):
            raise VectorStoreInputError("Inputs contain duplicate chunk IDs.")
        try:
            validate_embeddings(
                inputs.embeddings,
                chunk_ids=chunk_ids,
                expected_dimension=self.embedding_dimension,
                normalized=inputs.manifest.normalized,
            )
        except EmbeddingError as exc:
            raise VectorStoreInputError(f"Input embeddings failed validation: {exc}") from exc

    def _guard_existing_collection(self, collection: Any) -> None:
        space = self._collection_space(collection)
        if space != COSINE_SPACE:
            raise VectorStoreInitError(
                f"Collection {self.collection_name!r} uses distance space {space!r}, but "
                f"this store requires {COSINE_SPACE!r}. Re-run with --rebuild to recreate "
                "the configured collection from the validated source chunks."
            )
        metadata = collection.metadata or {}
        stored_model = metadata.get("embedding_model")
        if stored_model is not None and stored_model != self.embedding_model:
            raise VectorStoreInitError(
                f"Collection {self.collection_name!r} was built with embedding model "
                f"{stored_model!r}, but the configured/source model is "
                f"{self.embedding_model!r}. Use --rebuild after confirming the embedding "
                "configuration, or restore the matching EMBEDDING_MODEL."
            )
        stored_dim = _as_int(metadata.get("embedding_dimension"))
        if metadata.get("embedding_dimension") is not None and stored_dim != self.embedding_dimension:
            raise VectorStoreInitError(
                f"Collection {self.collection_name!r} stores dimension "
                f"{metadata.get('embedding_dimension')!r}, but the configured/source "
                f"dimension is {self.embedding_dimension}. Use --rebuild after confirming "
                "the embedding configuration."
            )
        if int(collection.count()) > 0:
            try:
                sample = collection.get(limit=1, include=["embeddings"])
                raw = np.asarray(sample.get("embeddings"), dtype=np.float64)
                actual_dim = int(raw.shape[1]) if raw.ndim == 2 and raw.shape[0] > 0 else None
            except Exception as exc:
                raise VectorStoreInitError(
                    f"Could not inspect existing collection {self.collection_name!r}: {exc}"
                ) from exc
            if actual_dim is not None and actual_dim != self.embedding_dimension:
                raise VectorStoreInitError(
                    f"Collection {self.collection_name!r} stores {actual_dim}-dimensional "
                    f"vectors, but the configured/source dimension is "
                    f"{self.embedding_dimension}. Use --rebuild after confirming the "
                    "embedding configuration."
                )

    # -- Read-only similarity search (Phase 5) ------------------------------

    def query_similarity(
        self,
        query_embedding: Sequence[float] | np.ndarray,
        *,
        n_results: int,
        where: dict[str, Any] | None = None,
    ) -> list[VectorQueryMatch]:
        """Query the persisted collection by cosine distance without writing.

        This method does not load an embedding model and never creates or
        modifies the database. A missing database/collection raises
        :class:`VectorStoreInitError` (with guidance to build the index first);
        an incompatible collection layout raises the same error; invalid query
        arguments raise :class:`VectorStoreInputError`; ChromaDB failures raise
        :class:`VectorStoreError`.

        Returns at most ``n_results`` matches ordered by ChromaDB cosine
        distance ascending. The collection's cosine distance convention is
        ``distance = 1 - cosine_similarity`` (0 = identical, 2 = opposite).
        """

        if isinstance(n_results, bool) or not isinstance(n_results, int) or n_results < 1:
            raise VectorStoreInputError("n_results must be a positive integer.")
        if where is not None and not isinstance(where, dict):
            raise VectorStoreInputError("where must be a mapping or None.")
        try:
            vector = np.asarray(query_embedding, dtype=np.float32)
        except Exception as exc:
            raise VectorStoreInputError(f"query_embedding must be numeric: {exc}") from exc
        if vector.ndim == 2 and vector.shape[0] == 1:
            vector = vector[0]
        if vector.ndim != 1:
            raise VectorStoreInputError(
                f"query_embedding must be a 1-D vector, got shape {tuple(vector.shape)}."
            )
        if vector.shape[0] != self.embedding_dimension:
            raise VectorStoreInputError(
                f"query_embedding has dimension {vector.shape[0]}, but this store "
                f"requires {self.embedding_dimension}."
            )
        if not np.all(np.isfinite(vector)):
            raise VectorStoreInputError("query_embedding contains non-finite values.")

        collection = self._get_query_collection()
        try:
            total = int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Could not count records in collection {self.collection_name!r}: {exc}"
            ) from exc
        if total == 0:
            return []

        limit = min(n_results, total)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [vector.tolist()],
            "n_results": limit,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where
        try:
            raw = collection.query(**query_kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"Could not query ChromaDB collection {self.collection_name!r}: {exc}"
            ) from exc

        raw_ids = raw.get("ids")
        raw_documents = raw.get("documents")
        raw_metadatas = raw.get("metadatas")
        raw_distances = raw.get("distances")
        ids = list(raw_ids[0] or []) if raw_ids else []
        documents = list(raw_documents[0] or []) if raw_documents else []
        metadatas = list(raw_metadatas[0] or []) if raw_metadatas else []
        distances = list(raw_distances[0] or []) if raw_distances else []
        if not (len(ids) == len(documents) == len(metadatas) == len(distances)):
            raise VectorStoreError(
                f"ChromaDB returned an inconsistent query result for collection "
                f"{self.collection_name!r}: "
                f"ids={len(ids)}, documents={len(documents)}, "
                f"metadatas={len(metadatas)}, distances={len(distances)}."
            )

        matches: list[VectorQueryMatch] = []
        for chunk_id, document, metadata, distance in zip(
            ids, documents, metadatas, distances
        ):
            if not isinstance(document, str):
                raise VectorStoreError(
                    f"ChromaDB record {chunk_id!r} has no stored document text."
                )
            if metadata is not None and not isinstance(metadata, dict):
                raise VectorStoreError(
                    f"ChromaDB record {chunk_id!r} has invalid metadata."
                )
            try:
                numeric_distance = float(distance)
            except (TypeError, ValueError) as exc:
                raise VectorStoreError(
                    f"ChromaDB record {chunk_id!r} has an invalid distance {distance!r}."
                ) from exc
            if not np.isfinite(numeric_distance):
                raise VectorStoreError(
                    f"ChromaDB record {chunk_id!r} has a non-finite distance."
                )
            matches.append(
                VectorQueryMatch(
                    chunk_id=str(chunk_id),
                    text=document,
                    metadata=dict(metadata or {}),
                    distance=numeric_distance,
                )
            )
        return matches

    # -- Reading ------------------------------------------------------------

    @staticmethod
    def _read_collection_records(
        collection: Any, *, page_size: int = READ_PAGE_SIZE
    ) -> dict[str, Any]:
        """Read all records (IDs, documents, metadata, embeddings) in pages."""

        try:
            total = int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Could not count records in collection {collection.name!r}: {exc}"
            ) from exc
        ids: list[str] = []
        documents: list[str | None] = []
        metadatas: list[dict[str, Any]] = []
        embedding_blocks: list[np.ndarray] = []
        offset = 0
        while offset < total:
            try:
                batch = collection.get(
                    limit=page_size,
                    offset=offset,
                    include=["metadatas", "documents", "embeddings"],
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"Could not read records from collection {collection.name!r}: {exc}"
                ) from exc
            batch_ids = list(batch.get("ids") or [])
            if not batch_ids:
                break
            batch_documents = list(batch.get("documents") or [])
            batch_metadatas = list(batch.get("metadatas") or [])
            if len(batch_documents) != len(batch_ids) or len(batch_metadatas) != len(batch_ids):
                raise VectorStoreError(
                    f"ChromaDB returned an inconsistent batch for collection "
                    f"{collection.name!r} at offset {offset}."
                )
            ids.extend(str(item) for item in batch_ids)
            documents.extend(batch_documents)
            metadatas.extend(dict(item or {}) for item in batch_metadatas)
            raw_embeddings = batch.get("embeddings")
            if raw_embeddings is not None and len(raw_embeddings):
                block = np.asarray(raw_embeddings, dtype=np.float64)
                if block.ndim != 2 or block.shape[0] != len(batch_ids):
                    raise VectorStoreError(
                        f"ChromaDB returned an inconsistent embedding batch for collection "
                        f"{collection.name!r} at offset {offset}."
                    )
                embedding_blocks.append(block)
            offset += len(batch_ids)
        matrix = (
            np.vstack(embedding_blocks)
            if embedding_blocks
            else np.empty((0, 0), dtype=np.float64)
        )
        if matrix.shape[0] != len(ids):
            raise VectorStoreError(
                f"ChromaDB returned {len(ids)} record(s) but {matrix.shape[0]} embedding row(s)."
            )
        return {
            "ids": ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": matrix,
        }

    # -- Comparison ---------------------------------------------------------

    def _diff_records_with_inputs(
        self, records: dict[str, Any], inputs: IndexInputs
    ) -> list[str]:
        """Return human-readable differences; empty list means exact match."""

        stored_ids: list[str] = list(records["ids"])
        source_ids = inputs.chunk_ids
        source_set = set(source_ids)
        stored_set = set(stored_ids)
        issues: list[str] = []
        missing = [cid for cid in source_ids if cid not in stored_set]
        extra = [cid for cid in stored_ids if cid not in source_set]
        if missing:
            issues.append(
                f"{len(missing)} source chunk ID(s) missing from the index "
                f"(e.g. {', '.join(missing[:3])})"
            )
        if extra:
            issues.append(
                f"{len(extra)} indexed ID(s) not in the current source chunk set "
                f"(e.g. {', '.join(extra[:3])})"
            )
        if len(stored_set) != len(stored_ids):
            issues.append("Index contains duplicate chunk IDs.")
        if len(stored_ids) != len(source_ids):
            issues.append(
                f"Index contains {len(stored_ids)} record(s) but source has "
                f"{len(source_ids)} chunk(s)."
            )
        index_by_id = {cid: idx for idx, cid in enumerate(stored_ids)}
        stored_embeddings = records["embeddings"]
        shape_ok = (
            stored_embeddings.ndim == 2
            and stored_embeddings.shape[1] == inputs.embeddings.shape[1]
            and stored_embeddings.shape[0] == len(stored_ids)
        )
        if not shape_ok:
            issues.append(
                f"Indexed embedding matrix shape {tuple(stored_embeddings.shape)} does not "
                f"match the source matrix shape {tuple(inputs.embeddings.shape)}."
            )
        text_mismatch = 0
        metadata_mismatch = 0
        embedding_mismatch = 0
        max_abs_diff = 0.0
        for position, chunk_id in enumerate(source_ids):
            idx = index_by_id.get(chunk_id)
            if idx is None:
                continue
            if records["documents"][idx] != inputs.chunks[position].text:
                text_mismatch += 1
            if (records["metadatas"][idx] or {}) != inputs.metadatas[position]:
                metadata_mismatch += 1
            if shape_ok:
                difference = float(
                    np.max(
                        np.abs(
                            stored_embeddings[idx].astype(np.float64)
                            - inputs.embeddings[position].astype(np.float64)
                        )
                    )
                )
                max_abs_diff = max(max_abs_diff, difference)
                if difference > EMBEDDING_VERBATIM_TOLERANCE:
                    embedding_mismatch += 1
        if text_mismatch:
            issues.append(
                f"{text_mismatch} indexed document(s) differ from the source chunk text"
            )
        if metadata_mismatch:
            issues.append(
                f"{metadata_mismatch} indexed metadata record(s) differ from the derived "
                "chunk/data-quality metadata"
            )
        if embedding_mismatch:
            issues.append(
                f"{embedding_mismatch} indexed embedding vector(s) differ from the persisted "
                f"source embeddings (max abs diff {max_abs_diff:.2e})"
            )
        return issues

    def _metadata_matches_index(self, metadata: dict[str, Any], inputs: IndexInputs) -> bool:
        return (
            _as_int(metadata.get("index_schema_version")) == INDEX_SCHEMA_VERSION
            and metadata.get("embedding_model") == inputs.embedding_model
            and _as_int(metadata.get("embedding_dimension")) == inputs.embedding_dimension
            and _as_int(metadata.get("chunk_count")) == len(inputs.chunks)
            and metadata.get("source_fingerprint") == inputs.source_fingerprint
            and metadata.get("validation_status") == inputs.validation_status
            and metadata.get("distance_space") == COSINE_SPACE
        )

    # -- Indexing / synchronisation ----------------------------------------

    def index_inputs(
        self,
        inputs: IndexInputs,
        *,
        rebuild: bool = False,
        batch_size: int = DEFAULT_INDEX_BATCH_SIZE,
    ) -> IndexResult:
        """Create or idempotently synchronise the configured collection.

        * Unchanged inputs are a no-op (``status='unchanged'``, zero writes).
        * Changed inputs are batched-upserted by deterministic chunk ID and stale
          IDs are removed, so the collection matches the latest source set.
        * ``rebuild=True`` deletes and recreates **only the configured
          collection** before indexing; no other collection is touched.
        """

        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise VectorStoreInputError("batch_size must be a positive integer.")
        self._validate_inputs_for_service(inputs)
        self._invalidate_query_collection()
        chunk_ids = inputs.chunk_ids
        texts = [chunk.text for chunk in inputs.chunks]
        embeddings32 = np.ascontiguousarray(inputs.embeddings, dtype=np.float32)
        metadatas = [dict(metadata) for metadata in inputs.metadatas]
        needs_review = sum(1 for metadata in metadatas if metadata["needs_manual_review"])
        expected_metadata = self._base_collection_metadata(
            fingerprint=inputs.source_fingerprint,
            chunk_count=len(chunk_ids),
            validation_status=inputs.validation_status,
        )

        client = self._get_client()
        existed = self.collection_exists()
        stale_ids: list[str] = []
        if rebuild:
            if existed:
                try:
                    client.delete_collection(self.collection_name)
                except Exception as exc:
                    raise VectorStoreInitError(
                        f"Could not delete collection {self.collection_name!r} for a rebuild: "
                        f"{exc}"
                    ) from exc
            collection = self._create_collection(
                fingerprint=inputs.source_fingerprint,
                chunk_count=len(chunk_ids),
                validation_status=inputs.validation_status,
            )
            status = "rebuilt" if existed else "created"
        elif not existed:
            collection = self._create_collection(
                fingerprint=inputs.source_fingerprint,
                chunk_count=len(chunk_ids),
                validation_status=inputs.validation_status,
            )
            status = "created"
        else:
            collection = self._get_existing_collection()
            self._guard_existing_collection(collection)
            existing_records = self._read_collection_records(collection)
            existing_ids = list(existing_records["ids"])
            existing_set = set(existing_ids)
            stale_ids = sorted(existing_set - set(chunk_ids))
            metadata = collection.metadata or {}
            unchanged = (
                len(existing_ids) == len(existing_set) == len(chunk_ids)
                and existing_set == set(chunk_ids)
                and not stale_ids
                and not self._diff_records_with_inputs(existing_records, inputs)
                and self._metadata_matches_index(metadata, inputs)
            )
            if unchanged:
                return IndexResult(
                    status="unchanged",
                    collection_name=self.collection_name,
                    db_dir=str(self.db_dir),
                    source_chunk_count=len(chunk_ids),
                    total_collection_count=len(existing_ids),
                    upserted_count=0,
                    deleted_stale_count=0,
                    batch_count=0,
                    embedding_model=self.embedding_model,
                    embedding_dimension=self.embedding_dimension,
                    source_fingerprint=inputs.source_fingerprint,
                    validation_status=inputs.validation_status,
                    needs_manual_review_count=needs_review,
                    rebuilt=False,
                )
            status = "updated"

        batch_count = 0
        for start in range(0, len(chunk_ids), batch_size):
            end = min(start + batch_size, len(chunk_ids))
            try:
                collection.upsert(
                    ids=chunk_ids[start:end],
                    embeddings=embeddings32[start:end],
                    documents=texts[start:end],
                    metadatas=metadatas[start:end],
                )
            except Exception as exc:
                raise VectorStoreWriteError(
                    f"Failed to upsert chunks {start}-{end - 1} into collection "
                    f"{self.collection_name!r}: {exc}. Deterministic chunk IDs make a "
                    "re-run safe: rerun the same command to finish indexing."
                ) from exc
            batch_count += 1

        deleted_stale = 0
        for start in range(0, len(stale_ids), batch_size):
            batch = stale_ids[start : start + batch_size]
            try:
                collection.delete(ids=batch)
            except Exception as exc:
                raise VectorStoreWriteError(
                    f"Failed to remove {len(batch)} stale record(s) from collection "
                    f"{self.collection_name!r}: {exc}. Re-run the command to synchronise."
                ) from exc
            deleted_stale += len(batch)

        try:
            collection.modify(metadata=expected_metadata)
        except Exception as exc:
            raise VectorStoreWriteError(
                f"Records were written but collection metadata could not be updated for "
                f"{self.collection_name!r}: {exc}. Re-run the command to finish."
            ) from exc

        try:
            total = int(collection.count())
        except Exception as exc:
            raise VectorStoreWriteError(
                f"Could not read the final record count for collection "
                f"{self.collection_name!r}: {exc}"
            ) from exc
        if total != len(chunk_ids):
            raise VectorStoreWriteError(
                f"Indexing finished but collection {self.collection_name!r} contains "
                f"{total} record(s); expected {len(chunk_ids)}. Run --check and then "
                "--rebuild if the store is inconsistent."
            )
        return IndexResult(
            status=status,
            collection_name=self.collection_name,
            db_dir=str(self.db_dir),
            source_chunk_count=len(chunk_ids),
            total_collection_count=total,
            upserted_count=len(chunk_ids),
            deleted_stale_count=deleted_stale,
            batch_count=batch_count,
            embedding_model=self.embedding_model,
            embedding_dimension=self.embedding_dimension,
            source_fingerprint=inputs.source_fingerprint,
            validation_status=inputs.validation_status,
            needs_manual_review_count=needs_review,
            rebuilt=bool(rebuild and existed),
        )

    # -- Consistency check --------------------------------------------------

    def check_consistency(self, inputs: IndexInputs) -> IndexConsistency:
        """Read-only check: does the existing index match the current source?"""

        self._validate_inputs_for_service(inputs)
        if not self.collection_exists():
            return IndexConsistency(
                consistent=False,
                collection_name=self.collection_name,
                db_dir=str(self.db_dir),
                exists=False,
                source_chunk_count=len(inputs.chunks),
                indexed_count=0,
                source_fingerprint=inputs.source_fingerprint,
                indexed_fingerprint=None,
                stored_embedding_model=None,
                stored_embedding_dimension=None,
                reasons=[
                    f"Collection {self.collection_name!r} does not exist in {self.db_dir}."
                ],
            )
        collection = self._get_existing_collection()
        metadata = collection.metadata or {}
        try:
            indexed_count = int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Could not count records in collection {self.collection_name!r}: {exc}"
            ) from exc
        reasons: list[str] = []
        if indexed_count != len(inputs.chunks):
            reasons.append(
                f"Index has {indexed_count} record(s) but source has "
                f"{len(inputs.chunks)} chunk(s)."
            )
        if metadata.get("source_fingerprint") != inputs.source_fingerprint:
            reasons.append(
                "Stored source fingerprint does not match the current validated "
                "chunk/embedding set."
            )
        stored_model = metadata.get("embedding_model")
        if stored_model != self.embedding_model or stored_model != inputs.embedding_model:
            reasons.append(
                f"Stored embedding model {stored_model!r} does not match the configured/"
                f"source model {inputs.embedding_model!r}."
            )
        stored_dim = _as_int(metadata.get("embedding_dimension"))
        if stored_dim != self.embedding_dimension:
            reasons.append(
                f"Stored embedding dimension {metadata.get('embedding_dimension')!r} does "
                f"not match the configured/source dimension {self.embedding_dimension}."
            )
        if _as_int(metadata.get("chunk_count")) != len(inputs.chunks):
            reasons.append(
                f"Stored metadata chunk_count {metadata.get('chunk_count')!r} does not "
                f"match {len(inputs.chunks)} source chunk(s)."
            )
        if not self._metadata_matches_index(metadata, inputs):
            reasons.append(
                "Stored collection metadata (schema version, distance space or "
                "validation status) does not match the current index specification."
            )
        records = self._read_collection_records(collection)
        for issue in self._diff_records_with_inputs(records, inputs):
            if issue not in reasons:
                reasons.append(issue)
        # Deduplicate while preserving order.
        deduped = list(dict.fromkeys(reasons))
        return IndexConsistency(
            consistent=not deduped,
            collection_name=self.collection_name,
            db_dir=str(self.db_dir),
            exists=True,
            source_chunk_count=len(inputs.chunks),
            indexed_count=indexed_count,
            source_fingerprint=inputs.source_fingerprint,
            indexed_fingerprint=(
                str(metadata.get("source_fingerprint"))
                if metadata.get("source_fingerprint") is not None
                else None
            ),
            stored_embedding_model=(
                str(stored_model) if stored_model is not None else None
            ),
            stored_embedding_dimension=stored_dim,
            reasons=deduped,
        )

    # -- Statistics ---------------------------------------------------------

    def stats(self) -> CollectionStats:
        """Aggregate statistics for the configured collection without writing."""

        if not self.collection_exists():
            return CollectionStats(
                exists=False,
                collection_name=self.collection_name,
                db_dir=str(self.db_dir),
            )
        collection = self._get_existing_collection()
        metadata = collection.metadata or {}
        records = self._read_collection_records(collection)
        try:
            count = int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Could not count records in collection {self.collection_name!r}: {exc}"
            ) from exc
        ids = records["ids"]
        sources: Counter[str] = Counter()
        content_types: Counter[str] = Counter()
        flag_counts: Counter[str] = Counter()
        source_status: Counter[str] = Counter()
        nullable_counts = {field: 0 for field in NULLABLE_METADATA_FIELDS}
        needs_review = 0
        total_chars = 0
        for meta, document in zip(records["metadatas"], records["documents"]):
            meta = meta or {}
            sources[str(meta.get("source", "<missing>"))] += 1
            content_types[str(meta.get("content_type", "<missing>"))] += 1
            source_status[str(meta.get("source_validation_status", "<missing>"))] += 1
            if meta.get("needs_manual_review") is True:
                needs_review += 1
            for flag in _decode_json_list(meta.get("data_quality_flags")) or []:
                flag_counts[flag] += 1
            for field in NULLABLE_METADATA_FIELDS:
                if not bool(meta.get(f"has_{field}", False)):
                    nullable_counts[field] += 1
            if isinstance(document, str):
                total_chars += len(document)
        stored_dim = _as_int(metadata.get("embedding_dimension"))
        if stored_dim is None and records["embeddings"].ndim == 2 and records["embeddings"].shape[0] > 0:
            stored_dim = int(records["embeddings"].shape[1])
        return CollectionStats(
            exists=True,
            collection_name=self.collection_name,
            db_dir=str(self.db_dir),
            count=count,
            unique_chunk_ids=len(set(ids)),
            embedding_dimension=stored_dim,
            embedding_model=(
                str(metadata["embedding_model"])
                if metadata.get("embedding_model") is not None
                else None
            ),
            source_fingerprint=(
                str(metadata["source_fingerprint"])
                if metadata.get("source_fingerprint") is not None
                else None
            ),
            validation_status=(
                str(metadata["validation_status"])
                if metadata.get("validation_status") is not None
                else None
            ),
            source_distribution=dict(sorted(sources.items())),
            content_type_distribution=dict(sorted(content_types.items())),
            needs_manual_review_count=needs_review,
            data_quality_flag_counts=dict(sorted(flag_counts.items())),
            nullable_metadata_counts=nullable_counts,
            source_validation_status_distribution=dict(sorted(source_status.items())),
            total_document_chars=total_chars,
        )

    # -- Full verification --------------------------------------------------

    def verify_index(self, inputs: IndexInputs, *, reopen: bool = True) -> VerificationReport:
        """Run all Phase 4 verification checks and return a structured report.

        When ``reopen`` is true, ChromaDB's in-process client cache is cleared
        and the persistent database is reopened from disk to prove the index
        survives a restart.
        """

        self._validate_inputs_for_service(inputs)
        source_ids = inputs.chunk_ids

        if not self.collection_exists():
            checks: list[VerificationCheck] = []
            for name in VERIFICATION_CHECK_NAMES:
                if name == "database_initialized":
                    checks.append(
                        VerificationCheck(
                            name=name,
                            passed=False,
                            detail=(
                                f"No ChromaDB store found at {self.db_dir / 'chroma.sqlite3'} "
                                "(the database file does not exist)."
                            ),
                        )
                    )
                elif name == "collection_exists":
                    checks.append(
                        VerificationCheck(
                            name=name,
                            passed=False,
                            detail=f"Collection {self.collection_name!r} does not exist in {self.db_dir}.",
                        )
                    )
                else:
                    checks.append(
                        VerificationCheck(
                            name=name,
                            passed=False,
                            detail=f"Not evaluated: collection {self.collection_name!r} does not exist.",
                        )
                    )
            return VerificationReport(
                passed=False,
                collection_name=self.collection_name,
                db_dir=str(self.db_dir),
                indexed_records=0,
                embedding_dimension=None,
                source_distribution={},
                checks=checks,
            )

        collection = self._get_existing_collection()
        metadata = collection.metadata or {}
        records = self._read_collection_records(collection)
        try:
            count = int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Could not count records in collection {self.collection_name!r}: {exc}"
            ) from exc
        stored_ids: list[str] = list(records["ids"])
        stored_id_set = set(stored_ids)
        source_id_set = set(source_ids)
        stored_metadatas: list[dict[str, Any]] = records["metadatas"]
        stored_documents: list[str | None] = records["documents"]
        stored_embeddings: np.ndarray = records["embeddings"]
        index_by_id = {cid: idx for idx, cid in enumerate(stored_ids)}
        checks = []

        def add(name: str, passed: bool, detail: str) -> None:
            checks.append(VerificationCheck(name=name, passed=bool(passed), detail=detail))

        sqlite_path = self.db_dir / "chroma.sqlite3"
        add(
            "database_initialized",
            sqlite_path.is_file(),
            f"persistent SQLite store {'present' if sqlite_path.is_file() else 'missing'} at {sqlite_path}",
        )
        add(
            "collection_exists",
            True,
            f"collection {self.collection_name!r} exists in {self.db_dir}",
        )
        add(
            "collection_name",
            collection.name == self.collection_name,
            f"collection name={collection.name!r}, configured={self.collection_name!r}",
        )
        add(
            "record_count",
            count == len(source_ids) == len(stored_ids),
            f"indexed={count}, stored rows read={len(stored_ids)}, source chunks={len(source_ids)}",
        )
        add(
            "unique_chunk_ids",
            len(stored_id_set) == len(stored_ids) == count,
            f"{len(stored_id_set)} unique chunk ID(s) across {len(stored_ids)} indexed record(s)",
        )
        missing = [cid for cid in source_ids if cid not in stored_id_set]
        extra = [cid for cid in stored_ids if cid not in source_id_set]
        add(
            "chunk_id_agreement",
            not missing and not extra and len(stored_id_set) == len(source_id_set),
            (
                f"{len(source_id_set - stored_id_set)} source ID(s) missing from the index, "
                f"{len(stored_id_set - source_id_set)} indexed ID(s) not in source"
                + (f"; missing example(s): {', '.join(missing[:3])}" if missing else "")
                + (f"; extra example(s): {', '.join(extra[:3])}" if extra else "")
            ),
        )

        actual_dims: list[int] = []
        if stored_embeddings.ndim == 2 and stored_embeddings.shape[0] > 0:
            actual_dims = [int(stored_embeddings.shape[1])]
        metadata_dim = _as_int(metadata.get("embedding_dimension"))
        dim_ok = (
            len(actual_dims) == 1
            and actual_dims[0] == self.embedding_dimension
            and metadata_dim == self.embedding_dimension
            and stored_embeddings.shape[0] == len(stored_ids)
        )
        add(
            "embedding_dimension",
            dim_ok,
            (
                f"stored matrix shape={tuple(stored_embeddings.shape)}, "
                f"actual dimension={actual_dims[0] if actual_dims else 'n/a'}, "
                f"collection metadata dimension={metadata_dim!r}, "
                f"expected={self.embedding_dimension}"
            ),
        )

        finite = bool(stored_embeddings.size) and bool(np.all(np.isfinite(stored_embeddings)))
        norms = (
            np.linalg.norm(stored_embeddings.astype(np.float64), axis=1)
            if stored_embeddings.ndim == 2 and stored_embeddings.shape[0] > 0
            else np.asarray([], dtype=np.float64)
        )
        unit_ok = (
            not inputs.manifest.normalized
            or (norms.size == len(stored_ids) and bool(np.all(norms > 0)) and bool(np.all(np.abs(norms - 1.0) <= 1e-2)))
        )
        norm_range = (
            f"({float(norms.min()):.4f}, {float(norms.max()):.4f})" if norms.size else "n/a"
        )
        add(
            "embedding_values",
            finite and unit_ok and norms.size == len(stored_ids),
            f"finite={finite}, unit-normalised={unit_ok}, norm_range={norm_range}",
        )

        shape_ok = (
            stored_embeddings.ndim == 2
            and stored_embeddings.shape[1] == inputs.embeddings.shape[1]
        )
        embedding_mismatch = 0
        max_abs_diff = 0.0
        compared_vectors = 0
        if shape_ok:
            for position, chunk_id in enumerate(source_ids):
                idx = index_by_id.get(chunk_id)
                if idx is None:
                    continue
                difference = float(
                    np.max(
                        np.abs(
                            stored_embeddings[idx].astype(np.float64)
                            - inputs.embeddings[position].astype(np.float64)
                        )
                    )
                )
                max_abs_diff = max(max_abs_diff, difference)
                compared_vectors += 1
                if difference > EMBEDDING_VERBATIM_TOLERANCE:
                    embedding_mismatch += 1
        add(
            "embeddings_match_source",
            shape_ok
            and compared_vectors == len(source_ids) == len(stored_ids)
            and embedding_mismatch == 0,
            (
                f"{compared_vectors}/{len(source_ids)} vectors compared in order; "
                f"mismatches={embedding_mismatch}, max_abs_diff={max_abs_diff:.2e} "
                f"(tolerance {EMBEDDING_VERBATIM_TOLERANCE:.0e})"
            ),
        )

        text_mismatch = 0
        compared_documents = 0
        for position, chunk_id in enumerate(source_ids):
            idx = index_by_id.get(chunk_id)
            if idx is None:
                continue
            compared_documents += 1
            if stored_documents[idx] != inputs.chunks[position].text:
                text_mismatch += 1
        add(
            "documents_match_source",
            compared_documents == len(source_ids) == len(stored_documents) and text_mismatch == 0,
            (
                f"{compared_documents}/{len(source_ids)} documents compared verbatim; "
                f"mismatches={text_mismatch}"
            ),
        )

        required_missing = 0
        malformed_metadata = 0
        for stored_meta in stored_metadatas:
            stored_meta = stored_meta or {}
            if any(key not in stored_meta for key in ALWAYS_PRESENT_METADATA_KEYS):
                required_missing += 1
            for key in ("clause_references", "data_quality_flags", "null_metadata_fields"):
                if key in stored_meta and _decode_json_list(stored_meta.get(key)) is None:
                    malformed_metadata += 1
            for field in NULLABLE_METADATA_FIELDS:
                if bool(stored_meta.get(f"has_{field}")) != (field in stored_meta):
                    malformed_metadata += 1
        metadata_mismatch = 0
        compared_metadata = 0
        for position, chunk_id in enumerate(source_ids):
            idx = index_by_id.get(chunk_id)
            if idx is None:
                continue
            compared_metadata += 1
            if (stored_metadatas[idx] or {}) != inputs.metadatas[position]:
                metadata_mismatch += 1
        add(
            "metadata_completeness",
            required_missing == 0
            and malformed_metadata == 0
            and metadata_mismatch == 0
            and compared_metadata == len(source_ids)
            and len(stored_metadatas) == len(stored_ids),
            (
                f"{compared_metadata}/{len(source_ids)} metadata records match derived values; "
                f"records missing required keys={required_missing}, malformed flag/nullable "
                f"fields={malformed_metadata}, mismatches={metadata_mismatch}"
            ),
        )

        stored_sources = Counter(
            str((meta or {}).get("source")) for meta in stored_metadatas
        )
        expected_sources = Counter(chunk.source for chunk in inputs.chunks)
        stored_distribution = dict(sorted(stored_sources.items()))
        add(
            "source_distribution",
            stored_sources == expected_sources,
            "stored="
            + ", ".join(f"{name}={value}" for name, value in stored_distribution.items())
            + (
                ""
                if stored_sources == expected_sources
                else "; source="
                + ", ".join(f"{name}={value}" for name, value in sorted(expected_sources.items()))
            ),
        )

        stored_flags: Counter[str] = Counter()
        expected_flags: Counter[str] = Counter()
        stored_review = 0
        expected_review = 0
        bad_flag_records = 0
        for stored_meta in stored_metadatas:
            stored_meta = stored_meta or {}
            decoded = _decode_json_list(stored_meta.get("data_quality_flags"))
            if (
                decoded is None
                or decoded != sorted(set(decoded))
                or _as_int(stored_meta.get("data_quality_flag_count")) != len(decoded)
                or stored_meta.get("needs_manual_review") is not bool(decoded)
            ):
                bad_flag_records += 1
            if decoded:
                for flag in decoded:
                    stored_flags[flag] += 1
            if stored_meta.get("needs_manual_review") is True:
                stored_review += 1
        for meta in inputs.metadatas:
            decoded_expected = _decode_json_list(meta.get("data_quality_flags")) or []
            for flag in decoded_expected:
                expected_flags[flag] += 1
            if meta.get("needs_manual_review"):
                expected_review += 1
        add(
            "data_quality_flags",
            bad_flag_records == 0
            and stored_flags == expected_flags
            and stored_review == expected_review,
            (
                "flagged chunks="
                f"{stored_review} (expected {expected_review}); flags="
                + ", ".join(f"{flag}={stored_flags.get(flag, 0)}" for flag in sorted(expected_flags))
                + (f"; inconsistent flag records={bad_flag_records}" if bad_flag_records else "")
            ),
        )

        metadata_ok = self._metadata_matches_index(metadata, inputs)
        add(
            "index_fingerprint",
            metadata_ok,
            (
                f"source_fingerprint={metadata.get('source_fingerprint')!r} "
                f"({'matches' if metadata.get('source_fingerprint') == inputs.source_fingerprint else 'differs from'} "
                f"source {inputs.source_fingerprint!r}); model="
                f"{metadata.get('embedding_model')!r}, dimension="
                f"{metadata.get('embedding_dimension')!r}, chunks="
                f"{metadata.get('chunk_count')!r}, space="
                f"{self._collection_space(collection)!r}"
            ),
        )

        if reopen:
            persistence_passed = False
            persistence_detail = ""
            try:
                clear_chroma_system_cache()
                reopened = VectorStoreService(
                    db_dir=self.db_dir,
                    collection_name=self.collection_name,
                    embedding_dimension=self.embedding_dimension,
                    embedding_model=self.embedding_model,
                )
                if not reopened.collection_exists():
                    persistence_detail = (
                        f"Collection {self.collection_name!r} was not found after "
                        f"reopening {self.db_dir} from disk."
                    )
                else:
                    reopened_collection = reopened._get_existing_collection()
                    reopened_records = reopened._read_collection_records(reopened_collection)
                    reopened_metadata = reopened_collection.metadata or {}
                    reopened_count = int(reopened_collection.count())
                    reopened_diffs = reopened._diff_records_with_inputs(reopened_records, inputs)
                    persistence_passed = (
                        reopened_count == count == len(source_ids)
                        and sorted(reopened_records["ids"]) == sorted(stored_ids)
                        and reopened_metadata.get("source_fingerprint")
                        == metadata.get("source_fingerprint")
                        == inputs.source_fingerprint
                        and reopened_metadata.get("embedding_model")
                        == metadata.get("embedding_model")
                        == self.embedding_model
                        and not reopened_diffs
                    )
                    persistence_detail = (
                        f"reopened {self.db_dir} from disk: {reopened_count} record(s); "
                        + (
                            "IDs, fingerprint, model and stored content match the pre-reopen index"
                            if persistence_passed
                            else "reopened index differs from the pre-reopen index"
                            + (
                                f" ({'; '.join(reopened_diffs)})"
                                if reopened_diffs
                                else " (IDs/fingerprint/model mismatch)"
                            )
                        )
                    )
            except Exception as exc:
                persistence_passed = False
                persistence_detail = (
                    f"Could not reopen persistent database at {self.db_dir}: {exc}"
                )
            add("persistence_after_reopen", persistence_passed, persistence_detail)

        return VerificationReport(
            passed=all(check.passed for check in checks),
            collection_name=self.collection_name,
            db_dir=str(self.db_dir),
            indexed_records=count,
            embedding_dimension=actual_dims[0] if len(actual_dims) == 1 else None,
            source_distribution=stored_distribution,
            checks=checks,
        )


# ---------------------------------------------------------------------------
# Process-level store/client reuse
# ---------------------------------------------------------------------------

_VECTOR_STORE_FACTORY_LOCK = threading.Lock()


@lru_cache(maxsize=8)
def _cached_vector_store_service(
    db_dir: str,
    collection_name: str,
    embedding_dimension: int,
    embedding_model: str,
) -> VectorStoreService:
    return VectorStoreService(
        db_dir=db_dir,
        collection_name=collection_name,
        embedding_dimension=embedding_dimension,
        embedding_model=embedding_model,
    )


def get_vector_store_service_from_settings(
    settings: Settings | None = None,
) -> VectorStoreService:
    """Return one cached VectorStoreService (and Chroma client) per configuration."""

    resolved = settings or get_settings()
    db_dir = str(Path(resolved.chroma_db_dir).expanduser().resolve())
    with _VECTOR_STORE_FACTORY_LOCK:
        return _cached_vector_store_service(
            db_dir,
            resolved.chroma_collection_name,
            resolved.embedding_dimension,
            resolved.embedding_model,
        )


def clear_vector_store_service_cache() -> None:
    """Drop cached stores so the next request reopens ChromaDB from disk."""

    with _VECTOR_STORE_FACTORY_LOCK:
        _cached_vector_store_service.cache_clear()


__all__ = [
    "ALWAYS_PRESENT_METADATA_KEYS",
    "COSINE_SPACE",
    "DEFAULT_INDEX_BATCH_SIZE",
    "DocumentQualityFindings",
    "EMBEDDINGS_FILENAME",
    "EMBEDDING_MANIFEST_FILENAME",
    "FLAG_AMBIGUOUS_TABLE",
    "FLAG_CURRENCY_GLYPH",
    "FLAG_SUSPICIOUS_TEXT_PAGE",
    "FLAG_TRUNCATED_AMOUNT",
    "INDEX_SCHEMA_VERSION",
    "IndexInputs",
    "NULLABLE_METADATA_FIELDS",
    "VERIFICATION_CHECK_NAMES",
    "VectorQueryMatch",
    "VectorStoreError",
    "VectorStoreInitError",
    "VectorStoreInputError",
    "VectorStoreService",
    "VectorStoreWriteError",
    "build_chunk_metadata",
    "build_quality_findings",
    "chunk_content_type",
    "clear_chroma_system_cache",
    "clear_vector_store_service_cache",
    "compute_source_fingerprint",
    "derive_data_quality_flags",
    "get_vector_store_service_from_settings",
    "load_index_inputs",
    "load_validation_report",
    "validate_collection_name",
]
