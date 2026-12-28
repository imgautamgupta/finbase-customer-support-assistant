"""Build section-aware chunks and local Sentence Transformer embeddings.

Usage (from ``backend/``)::

    python -m app.scripts.build_chunks --data-dir ..\\pdfs
    python -m app.scripts.build_chunks --data-dir ..\\pdfs --chunk-size 700 --chunk-overlap 100
    python -m app.scripts.build_chunks --data-dir ..\\pdfs --skip-embeddings

Outputs under ``--output-dir`` (default: ``PROCESSED_DATA_DIR`` or
``backend/data/processed``; gitignored):
    chunks.jsonl
    embeddings.npz
    embedding_manifest.json

The PDFs in ``--data-dir`` are opened read-only by the Phase 2 loader and never
modified or copied. Run ``validate_dataset`` first; this command refuses to
build chunks unless all six expected PDFs load cleanly. Re-running on unchanged
inputs overwrites the same deterministic files (no duplicate chunk records).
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
from app.schemas.chunk_schema import ChunkConfig  # noqa: E402
from app.services.chunking import (  # noqa: E402
    CHUNKS_FILENAME,
    chunk_records,
    chunk_statistics,
    write_chunks_jsonl,
)
from app.services.document_inspector import inspect_documents  # noqa: E402
from app.services.embedding_service import (  # noqa: E402
    EmbeddingError,
    EmbeddingService,
    get_embedding_service,
    write_embeddings,
)
from app.services.metadata import EXPECTED_DOCUMENTS  # noqa: E402

DEFAULT_DATA_DIR = _BACKEND_DIR / "data"


def build_parser() -> argparse.ArgumentParser:
    settings = load_settings()
    parser = argparse.ArgumentParser(
        prog="python -m app.scripts.build_chunks",
        description=(
            "Chunk the six validated FinBase PDFs and compute local embeddings with "
            "sentence-transformers/all-MiniLM-L6-v2. Persists chunks.jsonl, "
            "embeddings.npz and embedding_manifest.json."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=str(DEFAULT_DATA_DIR),
        help=(
            "Directory containing the six expected PDFs "
            f"(default: {DEFAULT_DATA_DIR}; supplied PDFs live in ../pdfs)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory for chunks/embeddings output "
            f"(default from settings: {settings.processed_data_dir})."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=f"Maximum characters per chunk (default from settings: {settings.chunk_size}).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help=f"Overlap characters within a section (default: {settings.chunk_overlap}).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Local Sentence Transformer model (default: {settings.embedding_model}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=f"Embedding batch size (default: {settings.embedding_batch_size}).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help=f"Torch device (default: {settings.embedding_device}).",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Only build/persist chunks; do not load the embedding model or write embeddings.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    settings = load_settings()
    args = build_parser().parse_args(argv)

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else settings.processed_data_dir
    chunk_size = args.chunk_size if args.chunk_size is not None else settings.chunk_size
    chunk_overlap = (
        args.chunk_overlap if args.chunk_overlap is not None else settings.chunk_overlap
    )
    model_name = args.model or settings.embedding_model
    batch_size = args.batch_size if args.batch_size is not None else settings.embedding_batch_size
    device = args.device or settings.embedding_device

    try:
        config = ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    except Exception as exc:
        print(f"Invalid chunk configuration: {exc}", file=sys.stderr)
        return 2

    print("FinBase Phase 3 chunking + local embeddings")
    print(f"Data directory:   {data_dir}")
    print(f"Output directory: {output_dir}")
    print(
        f"Chunk config:     chunk_size={config.chunk_size} "
        f"chunk_overlap={config.chunk_overlap}"
    )

    inspections = inspect_documents(data_dir)
    by_source = {inspection.source: inspection for inspection in inspections}
    unavailable: list[str] = []
    failed: list[str] = []
    for expected in EXPECTED_DOCUMENTS:
        inspection = by_source.get(expected.filename)
        if inspection is None or not inspection.found:
            unavailable.append(expected.filename)
        elif not inspection.processed_ok:
            failed.append(f"{expected.filename} ({inspection.result.status})")
    if unavailable or failed:
        print(
            "Refusing to build chunks: expected PDFs are missing/unusable. "
            f"missing={unavailable} failed={failed}. "
            "Run validate_dataset and fix failures first.",
            file=sys.stderr,
        )
        return 1

    all_chunks = []
    for expected in EXPECTED_DOCUMENTS:
        inspection = by_source[expected.filename]
        document_chunks = chunk_records(inspection.records, config)
        all_chunks.extend(document_chunks)
        lengths = [chunk.char_count for chunk in document_chunks]
        print(
            f"  {expected.filename}: chunks={len(document_chunks)} "
            f"pages={len({chunk.page_number for chunk in document_chunks})} "
            f"max_chars={max(lengths) if lengths else 0} "
            f"min_chars={min(lengths) if lengths else 0}"
        )

    stats = chunk_statistics(all_chunks, config.chunk_size)
    if stats.chunks_truncated:
        print(
            f"Internal error: {stats.chunks_truncated} chunk(s) exceed chunk_size "
            f"{config.chunk_size}; nothing was written.",
            file=sys.stderr,
        )
        return 1
    written = write_chunks_jsonl(all_chunks, output_dir / CHUNKS_FILENAME)
    if written != len(all_chunks):
        print(
            f"Internal error: deterministic chunk IDs collided ({written} written vs "
            f"{len(all_chunks)} built); nothing else was written.",
            file=sys.stderr,
        )
        return 1
    print(
        f"Chunks persisted: {written} across {stats.document_count} documents | "
        f"chars total={stats.total_chars} min={stats.min_chunk_chars} "
        f"max={stats.max_chunk_chars} truncated={stats.chunks_truncated}"
    )
    print(f"Chunks file:      {output_dir / CHUNKS_FILENAME}")

    if args.skip_embeddings:
        print("Embeddings skipped (--skip-embeddings).")
        return 0

    print(
        f"Embedding model:  {model_name} (local, device={device}, "
        f"batch_size={batch_size}, expected_dimension={settings.embedding_dimension})"
    )
    try:
        service: EmbeddingService = get_embedding_service(
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            expected_dimension=settings.embedding_dimension,
        )
        embeddings = service.embed_chunks(all_chunks)
        manifest = write_embeddings(
            all_chunks,
            embeddings,
            output_dir,
            model_name=model_name,
            dimension=service.dimension,
        )
    except EmbeddingError as exc:
        print(f"Embedding error: {exc}", file=sys.stderr)
        print(
            "Chunks were written, but embeddings were not. Fix the local model "
            "installation/cache and rerun the same command (idempotent).",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        print(f"Embedding error: {exc}", file=sys.stderr)
        return 1

    norms = (embeddings**2).sum(axis=1) ** 0.5
    print(
        f"Embeddings:       shape={tuple(embeddings.shape)} dtype={embeddings.dtype} "
        f"norm_range=({float(norms.min()):.4f}, {float(norms.max()):.4f})"
    )
    print(
        f"Manifest:         {output_dir / 'embedding_manifest.json'} "
        f"(model={manifest.embedding_model}, dimension={manifest.dimension}, "
        f"chunks={manifest.chunk_count})"
    )
    print(f"Vectors file:     {output_dir / manifest.embeddings_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
