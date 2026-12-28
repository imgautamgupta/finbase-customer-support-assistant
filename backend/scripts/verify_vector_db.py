"""Verify the persisted Phase 4 ChromaDB vector index end to end.

Usage (from ``backend/``)::

    python -m app.scripts.verify_vector_db
    python -m app.scripts.verify_vector_db --expected-count 1083
    python -m app.scripts.verify_vector_db --json

The verifier reuses the same validated source inputs as ``index_documents``
(persisted Phase 3 chunks, existing embeddings, manifest and Part A validation
report) and checks the **persisted** ChromaDB collection against them:

    * database initialized + collection exists and has the configured name
    * total record count, unique chunk IDs and exact ID agreement with source
    * embedding dimension (and cosine space), finite / unit-normalised values
    * stored vectors equal the persisted source embeddings (no regeneration)
    * stored documents equal the original chunk text verbatim
    * metadata completeness, nullable-field handling and quality-flag consistency
    * source distribution per PDF
    * index fingerprint, model identity and validation status
    * persistence after clearing ChromaDB's client cache and reopening from disk

Exit codes:
    0 - every check passed
    1 - any check failed, or the source inputs/store could not be loaded
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import load_settings  # noqa: E402
from app.schemas.vector_store_schema import VerificationCheck  # noqa: E402
from app.services.dataset_validator import VALIDATION_JSON_NAME  # noqa: E402
from app.services.vector_store import (  # noqa: E402
    VectorStoreError,
    VectorStoreService,
    load_index_inputs,
)

DEFAULT_REPORTS_DIR = _BACKEND_DIR / "reports"
DEFAULT_VALIDATION_REPORT = DEFAULT_REPORTS_DIR / VALIDATION_JSON_NAME


def build_parser() -> argparse.ArgumentParser:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        prog="python -m app.scripts.verify_vector_db",
        description=(
            "Verify the persistent Phase 4 ChromaDB collection against the persisted "
            "Phase 3 chunks/embeddings, including persistence after reopening the "
            "database from disk."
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
            "Persistent ChromaDB directory to verify "
            f"(default from settings: {settings.chroma_db_dir})."
        ),
    )
    parser.add_argument(
        "--collection",
        default=None,
        help=(
            "ChromaDB collection name to verify "
            f"(default from settings: {settings.chroma_collection_name})."
        ),
    )
    parser.add_argument(
        "--validation-report",
        default=str(DEFAULT_VALIDATION_REPORT),
        help=(
            "Part A dataset validation JSON report used to derive expected "
            f"data-quality metadata (default: {DEFAULT_VALIDATION_REPORT})."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Expected embedding model identity "
            f"(default from settings: {settings.embedding_model})."
        ),
    )
    parser.add_argument(
        "--dimension",
        type=int,
        default=None,
        help=(
            "Expected embedding dimension "
            f"(default from settings: {settings.embedding_dimension})."
        ),
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help=(
            "Optional explicit expected record count. The current FinBase corpus "
            "expects 1083; when omitted the validated source chunk count is the "
            "expectation."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full verification report as JSON instead of text.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the JSON verification report (UTF-8).",
    )
    return parser


def _render_text(
    report_passed: bool,
    checks: Sequence[VerificationCheck],
    collection_name: str,
    db_dir: str,
    indexed_records: int,
    embedding_dimension: int | None,
    source_distribution: dict[str, int],
    source_dir: str,
    validation_status: str,
) -> str:
    lines = [
        "FinBase Phase 4 vector database verification",
        f"Source inputs:   {source_dir}",
        f"Validation:      {validation_status}",
        f"Database:        {db_dir}",
        f"Collection:      {collection_name}",
        "Checks:",
    ]
    for check in checks:
        lines.append(
            f"  [{'PASS' if check.passed else 'FAIL'}] {check.name}: {check.detail}"
        )
    passed_count = sum(1 for check in checks if check.passed)
    lines.append(
        f"Result: {'PASS' if report_passed else 'FAIL'} "
        f"({passed_count}/{len(checks)} checks passed; "
        f"indexed_records={indexed_records}, "
        f"embedding_dimension={embedding_dimension})"
    )
    lines.append(
        "Source distribution: "
        + (
            ", ".join(f"{name}={count}" for name, count in source_distribution.items())
            if source_distribution
            else "n/a"
        )
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.expected_count is not None and args.expected_count < 0:
        print("--expected-count must be zero or greater.", file=sys.stderr)
        return 2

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

    try:
        store = VectorStoreService(
            db_dir=db_dir,
            collection_name=collection_name,
            embedding_dimension=dimension,
            embedding_model=model_name,
        )
        inputs = load_index_inputs(
            processed_dir,
            validation_report_path=validation_report,
            expected_dimension=dimension,
            expected_model=model_name,
        )
    except VectorStoreError as exc:
        print(f"Verification could not start: {exc}", file=sys.stderr)
        return 1

    try:
        report = store.verify_index(inputs, reopen=True)
    except VectorStoreError as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1

    if args.expected_count is not None:
        count_ok = report.indexed_records == args.expected_count
        report.checks.append(
            VerificationCheck(
                name="expected_record_count",
                passed=count_ok,
                detail=(
                    f"indexed={report.indexed_records}, "
                    f"expected={args.expected_count}"
                ),
            )
        )
        report.passed = all(check.passed for check in report.checks)

    if args.output:
        output_path = Path(args.output).expanduser()
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
                newline="\n",
            )
        except OSError as exc:
            print(f"Could not write verification report {output_path}: {exc}", file=sys.stderr)
            return 1

    if args.json:
        print(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
    else:
        print(
            _render_text(
                report.passed,
                report.checks,
                report.collection_name,
                report.db_dir,
                report.indexed_records,
                report.embedding_dimension,
                report.source_distribution,
                str(processed_dir),
                inputs.validation_status,
            )
        )
        if args.output:
            print(f"JSON report: {Path(args.output).expanduser()}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
