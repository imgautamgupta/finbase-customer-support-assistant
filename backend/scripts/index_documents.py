"""Index existing Phase 3 chunks and embeddings into persistent ChromaDB.

Usage (from ``backend/``)::

    python -m app.scripts.index_documents
    python -m app.scripts.index_documents --stats
    python -m app.scripts.index_documents --check
    python -m app.scripts.index_documents --rebuild

What this command does:
    * Loads the persisted Phase 3 artifacts (``chunks.jsonl``, ``embeddings.npz``,
      ``embedding_manifest.json``) and the Part A validation report
      (``reports/dataset_validation.json``). Embeddings are **never regenerated**
      and the source artifacts are only read.
    * Validates counts, chunk-ID order, embedding dimension (384 by default),
      finite unit-normalised vectors, model identity and validation coverage.
    * Idempotently creates or synchronises only the configured collection in a
      local persistent ChromaDB database (default ``backend/data/chroma_db``,
      gitignored): deterministic chunk IDs, batched upserts, removal of stale
      IDs when the source set changes, collection-metadata fingerprint.
    * ``--stats`` prints persisted collection statistics without writing.
    * ``--check`` is a read-only comparison of the index against the current
      source inputs; exit code 0 means the index matches the source exactly.
    * ``--rebuild`` is the explicit, intentional escape hatch: it deletes and
      recreates **only the configured collection** before indexing. It is never
      triggered implicitly; run ``verify_vector_db`` afterwards.

Exit codes:
    0 - success (or consistent for ``--check``)
    1 - validation error, persistence/consistency failure or missing index
    2 - invalid command-line combination or configuration
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import load_settings  # noqa: E402
from app.schemas.vector_store_schema import CollectionStats  # noqa: E402
from app.services.dataset_validator import VALIDATION_JSON_NAME  # noqa: E402
from app.services.vector_store import (  # noqa: E402
    DEFAULT_INDEX_BATCH_SIZE,
    VectorStoreError,
    VectorStoreService,
    load_index_inputs,
)

DEFAULT_REPORTS_DIR = _BACKEND_DIR / "reports"
DEFAULT_VALIDATION_REPORT = DEFAULT_REPORTS_DIR / VALIDATION_JSON_NAME


def build_parser() -> argparse.ArgumentParser:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        prog="python -m app.scripts.index_documents",
        description=(
            "Index persisted Phase 3 chunks + existing 384-dim local embeddings into "
            "a persistent local ChromaDB collection (no embedding regeneration, no "
            "retrieval/LLM). Re-running on unchanged inputs is an idempotent no-op."
        ),
        epilog=(
            "Modes: default = create/sync index; --stats = print persisted statistics; "
            "--check = read-only match check against current source inputs; "
            "--rebuild = delete and recreate ONLY the configured collection first."
        ),
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help=(
            "Directory containing Phase 3 chunks.jsonl, embeddings.npz and "
            f"embedding_manifest.json (default from settings: {settings.processed_data_dir})."
        ),
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help=(
            "Persistent ChromaDB directory "
            f"(default from settings: {settings.chroma_db_dir})."
        ),
    )
    parser.add_argument(
        "--collection",
        default=None,
        help=(
            "ChromaDB collection name "
            f"(default from settings: {settings.chroma_collection_name})."
        ),
    )
    parser.add_argument(
        "--validation-report",
        default=str(DEFAULT_VALIDATION_REPORT),
        help=(
            "Part A dataset validation JSON report used to attach data-quality flags "
            f"(default: {DEFAULT_VALIDATION_REPORT})."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Expected embedding model identity; must match embedding_manifest.json "
            f"(default from settings: {settings.embedding_model})."
        ),
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=None,
        help=(
            "Expected embedding dimension; must match embeddings/manifest "
            f"(default from settings: {settings.embedding_dimension})."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_INDEX_BATCH_SIZE,
        help=(
            "Number of records per ChromaDB upsert batch "
            f"(default: {DEFAULT_INDEX_BATCH_SIZE})."
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stats",
        action="store_true",
        help="Print persisted collection statistics and exit; performs no indexing.",
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help=(
            "Read-only check that the indexed collection matches the current "
            "Phase 3 source inputs; exits 1 on any mismatch."
        ),
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "Explicitly delete and recreate ONLY the configured collection before "
            "indexing. Other collections, PDFs and processed artifacts are untouched. "
            "Cannot be combined with --stats or --check."
        ),
    )
    return parser


def _print_stats(stats: CollectionStats) -> None:
    print(f"Collection:            {stats.collection_name}")
    print(f"Database:              {stats.db_dir}")
    print(f"Collection exists:     {'yes' if stats.exists else 'no'}")
    if not stats.exists:
        print("Status:                NOT INDEXED - run index_documents first.")
        return
    print(f"Records (unique IDs):  {stats.count} ({stats.unique_chunk_ids})")
    print(f"Embedding model:       {stats.embedding_model}")
    print(f"Embedding dimension:   {stats.embedding_dimension} (fixed once the collection is created)")
    print("Embedding space:       cosine")
    print(f"Validation status:     {stats.validation_status}")
    print(f"Source fingerprint:    {stats.source_fingerprint}")
    print(f"Total document chars:  {stats.total_document_chars}")
    print(
        "Source distribution:   "
        + ", ".join(f"{name}={count}" for name, count in stats.source_distribution.items())
    )
    print(
        "Content types:         "
        + ", ".join(
            f"{name}={count}" for name, count in stats.content_type_distribution.items()
        )
    )
    print(f"Needs manual review:   {stats.needs_manual_review_count} chunk(s)")
    print(
        "Data-quality flags:    "
        + (
            ", ".join(
                f"{flag}={count}"
                for flag, count in stats.data_quality_flag_counts.items()
            )
            or "none"
        )
    )
    print(
        "Null/absent metadata:  "
        + ", ".join(
            f"{field}={count}"
            for field, count in stats.nullable_metadata_counts.items()
        )
    )
    print(
        "Source validation:     "
        + ", ".join(
            f"{name}={count}"
            for name, count in stats.source_validation_status_distribution.items()
        )
    )


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        # Collection metadata may contain non-ASCII source text; never crash the
        # CLI while printing on a legacy Windows console.
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.rebuild and (args.stats or args.check):
        parser.error("--rebuild cannot be combined with --stats or --check.")

    settings = load_settings()
    processed_dir = (
        Path(args.processed_dir).expanduser().resolve()
        if args.processed_dir
        else settings.processed_data_dir
    )
    db_dir = (
        Path(args.db_dir).expanduser().resolve()
        if args.db_dir
        else settings.chroma_db_dir
    )
    collection_name = args.collection or settings.chroma_collection_name
    validation_report = Path(args.validation_report).expanduser().resolve()
    model_name = args.model or settings.embedding_model
    dimension = args.dimension if args.dimension is not None else settings.embedding_dimension

    if args.batch_size < 1:
        print("--batch-size must be a positive integer.", file=sys.stderr)
        return 2

    try:
        store = VectorStoreService(
            db_dir=db_dir,
            collection_name=collection_name,
            embedding_dimension=dimension,
            embedding_model=model_name,
        )
    except VectorStoreError as exc:
        print(f"Invalid vector store configuration: {exc}", file=sys.stderr)
        return 2

    if args.stats:
        print("FinBase Phase 4 persistent ChromaDB vector store - statistics")
        try:
            stats = store.stats()
        except VectorStoreError as exc:
            print(f"Statistics failed: {exc}", file=sys.stderr)
            return 1
        _print_stats(stats)
        return 0 if stats.exists else 1

    print("FinBase Phase 4 persistent ChromaDB indexing")
    print(f"Processed inputs:  {processed_dir}")
    print(f"Validation report: {validation_report}")
    print(f"Database:          {store.db_dir}")
    print(f"Collection:        {store.collection_name}")
    print(
        f"Embedding config:  model={store.embedding_model} "
        f"dimension={store.embedding_dimension} (existing embeddings reused)"
    )
    if args.rebuild:
        print(
            "Mode:              REBUILD - the configured collection will be deleted "
            "and recreated; other collections and source artifacts are untouched."
        )
    elif args.check:
        print("Mode:              CHECK - read-only consistency check against source.")
    else:
        print("Mode:              INDEX - idempotent create/synchronise.")

    try:
        inputs = load_index_inputs(
            processed_dir,
            validation_report_path=validation_report,
            expected_dimension=dimension,
            expected_model=model_name,
        )
    except VectorStoreError as exc:
        print(f"Cannot index: {exc}", file=sys.stderr)
        return 1

    print(
        f"Validated source:  chunks={len(inputs.chunks)} "
        f"unique_ids={len(set(inputs.chunk_ids))} "
        f"embedding_shape={tuple(inputs.embeddings.shape)} "
        f"validation_status={inputs.validation_status}"
    )
    print(
        f"Source fingerprint: {inputs.source_fingerprint} | "
        f"needs_manual_review={sum(1 for meta in inputs.metadatas if meta['needs_manual_review'])}"
    )

    if args.check:
        try:
            consistency = store.check_consistency(inputs)
        except VectorStoreError as exc:
            print(f"Consistency check failed: {exc}", file=sys.stderr)
            return 1
        print(f"Index exists:      {'yes' if consistency.exists else 'no'}")
        print(f"Source chunks:     {consistency.source_chunk_count}")
        print(f"Indexed records:   {consistency.indexed_count}")
        print(f"Source fingerprint:  {consistency.source_fingerprint}")
        print(f"Indexed fingerprint: {consistency.indexed_fingerprint}")
        print(
            f"Stored model/dim:  {consistency.stored_embedding_model} / "
            f"{consistency.stored_embedding_dimension}"
        )
        if consistency.consistent:
            print("Consistency check: CONSISTENT - index matches the current source inputs.")
            return 0
        print("Consistency check: MISMATCH", file=sys.stderr)
        for reason in consistency.reasons:
            print(f"  - {reason}", file=sys.stderr)
        print(
            "Run index_documents to synchronise, or index_documents --rebuild after "
            "confirming the source inputs and configuration.",
            file=sys.stderr,
        )
        return 1

    try:
        result = store.index_inputs(
            inputs,
            rebuild=args.rebuild,
            batch_size=args.batch_size,
        )
    except VectorStoreError as exc:
        print(f"Indexing failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Index result:      status={result.status} "
        f"upserted={result.upserted_count} "
        f"stale_removed={result.deleted_stale_count} "
        f"batches={result.batch_count} "
        f"collection_total={result.total_collection_count} "
        f"rebuilt={result.rebuilt}"
    )
    if result.status == "unchanged":
        print("No writes were needed: the persisted collection already matches the source.")
    try:
        stats = store.stats()
    except VectorStoreError as exc:
        print(f"Indexed, but statistics could not be read: {exc}", file=sys.stderr)
        return 1
    print("")
    _print_stats(stats)
    print("")
    print(
        "Next: run `python -m app.scripts.verify_vector_db` for the full persistent "
        "verification (includes reopen-from-disk check)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
