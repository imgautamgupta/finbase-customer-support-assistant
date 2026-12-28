"""Local Sentence Transformer embedding service for Phase 3.

The default model is ``sentence-transformers/all-MiniLM-L6-v2`` (384-dim,
free, runs locally on CPU). It is loaded lazily, reused as a process-level
singleton and never calls a paid API. Inputs are validated before inference and
outputs are checked for count, dimension, finite values and normalisation.

If the optional model/runtime is unavailable or the model cannot be loaded, a
clear :class:`EmbeddingError` is raised instead of silently returning fake or
zero vectors.
"""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.config import Settings, get_settings
from app.schemas.chunk_schema import ChunkRecord, EmbeddingManifest
from app.schemas.document_schema import DocumentCategory

EMBEDDINGS_FILENAME = "embeddings.npz"
EMBEDDING_MANIFEST_FILENAME = "embedding_manifest.json"
DEFAULT_LOCAL_FILES_ONLY = False
DEFAULT_CPU_THREADS = 1
_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
_OFFLINE_ENV_VARS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _configure_model_runtime(cpu_threads: int, *, local_files_only: bool) -> None:
    """Bound CPU thread pools before the model runtime is imported.

    The default torch/OpenMP thread pool sizes itself to the host core count,
    which on small containers adds per-thread memory arenas and contention for
    a tiny MiniLM model. Limiting threads keeps inference deterministic and
    lowers peak RSS. Environment defaults respect explicit operator overrides;
    torch is also configured directly when it is available.
    """

    threads = max(1, int(cpu_threads))
    thread_value = str(threads)
    for name in _THREAD_ENV_VARS:
        os.environ.setdefault(name, thread_value)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if local_files_only:
        # The model must already be in the local cache; avoid hub network calls.
        for name in _OFFLINE_ENV_VARS:
            os.environ.setdefault(name, "1")
    try:
        import torch
    except Exception:
        return
    for setter_name in ("set_num_threads", "set_num_interop_threads"):
        setter = getattr(torch, setter_name, None)
        if not callable(setter):
            continue
        try:
            setter(threads)
        except Exception:
            # Inter-op threads can only be configured once per process.
            pass


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot load or returns invalid output."""


class EmbeddingInputError(ValueError):
    """Raised when embedding input is empty, blank or not a sequence of strings."""


class EmbeddingService:
    """Reusable local embedding wrapper around a SentenceTransformer model."""

    def __init__(
        self,
        *,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
        expected_dimension: int = 384,
        normalize_embeddings: bool = True,
        local_files_only: bool = DEFAULT_LOCAL_FILES_ONLY,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        model: Any | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise EmbeddingInputError("model_name must be a non-empty string.")
        if not isinstance(device, str) or not device.strip():
            raise EmbeddingInputError("device must be a non-empty string.")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise EmbeddingInputError("batch_size must be a positive integer.")
        if not isinstance(expected_dimension, int) or expected_dimension < 1:
            raise EmbeddingInputError("expected_dimension must be a positive integer.")
        if (
            isinstance(cpu_threads, bool)
            or not isinstance(cpu_threads, int)
            or cpu_threads < 1
        ):
            raise EmbeddingInputError("cpu_threads must be a positive integer.")
        self.model_name = model_name.strip()
        self.device = device.strip()
        self.batch_size = batch_size
        self.expected_dimension = expected_dimension
        self.normalize_embeddings = bool(normalize_embeddings)
        self.local_files_only = bool(local_files_only)
        self.cpu_threads = cpu_threads
        self._model = model
        self._model_lock = threading.Lock()
        self._load_count = 0

    @property
    def dimension(self) -> int:
        if self._model is not None:
            actual = self._model_dimension(self._model)
            if actual is not None:
                return int(actual)
        return self.expected_dimension

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_count(self) -> int:
        return self._load_count

    @staticmethod
    def _model_dimension(model: Any) -> int | None:
        # sentence-transformers 6.x renamed the dimension getter; support both.
        for attribute in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            getter = getattr(model, attribute, None)
            if not callable(getter):
                continue
            try:
                value = getter()
            except Exception:
                continue
            if isinstance(value, int) and value > 0:
                return value
        return None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            _configure_model_runtime(
                self.cpu_threads, local_files_only=self.local_files_only
            )
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise EmbeddingError(
                    "sentence-transformers is not installed. Install the Phase 3 "
                    "dependencies (torch CPU + sentence-transformers) before embedding."
                ) from exc
            try:
                model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=self.local_files_only,
                )
            except Exception as exc:  # pragma: no cover - depends on environment
                raise EmbeddingError(
                    f"Could not load local embedding model {self.model_name!r} on "
                    f"device {self.device!r}: {exc}. Check the model cache/network "
                    "access or set EMBEDDING_MODEL to a downloaded local model."
                ) from exc
            actual_dimension = self._model_dimension(model)
            if actual_dimension is not None and actual_dimension != self.expected_dimension:
                raise EmbeddingError(
                    f"Model {self.model_name!r} produces dimension {actual_dimension}, "
                    f"but EMBEDDING_DIMENSION is {self.expected_dimension}."
                )
            eval_method = getattr(model, "eval", None)
            if callable(eval_method):
                eval_method()
            self._model = model
            self._load_count += 1
            return model

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        if isinstance(texts, (str, bytes)):
            raise EmbeddingInputError(
                "texts must be a sequence of strings, not a single string."
            )
        try:
            items = list(texts)
        except TypeError as exc:
            raise EmbeddingInputError("texts must be a sequence of strings.") from exc
        if not items:
            raise EmbeddingInputError("At least one non-empty text is required for embedding.")
        cleaned: list[str] = []
        for index, item in enumerate(items):
            if not isinstance(item, str):
                raise EmbeddingInputError(
                    f"Embedding input at index {index} must be a string, "
                    f"got {type(item).__name__}."
                )
            if not item.strip():
                raise EmbeddingInputError(
                    f"Embedding input at index {index} is empty or whitespace-only."
                )
            cleaned.append(item)
        return cleaned

    def _encode_batch(self, model: Any, batch: list[str]) -> np.ndarray:
        try:
            raw = model.encode(
                batch,
                batch_size=min(self.batch_size, len(batch)),
                convert_to_numpy=True,
                normalize_embeddings=self.normalize_embeddings,
                show_progress_bar=False,
            )
        except Exception as exc:  # pragma: no cover - model/runtime specific
            raise EmbeddingError(f"Embedding inference failed: {exc}") from exc
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(batch):
            raise EmbeddingError(
                "Embedding model returned an unexpected shape "
                f"{vectors.shape}; expected ({len(batch)}, {self.expected_dimension})."
            )
        if vectors.shape[1] != self.expected_dimension:
            raise EmbeddingError(
                f"Embedding model returned dimension {vectors.shape[1]}, "
                f"expected {self.expected_dimension}."
            )
        if not np.all(np.isfinite(vectors)):
            raise EmbeddingError("Embedding model returned non-finite values.")
        if self.normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1)
            if np.any(norms <= 0) or np.any(np.abs(norms - 1.0) > 1e-2):
                raise EmbeddingError(
                    "Embedding model returned vectors that are not unit-normalised."
                )
        return vectors

    def _ensure_model_dimension(self, model: Any) -> None:
        actual_dimension = self._model_dimension(model)
        if actual_dimension is not None and actual_dimension != self.expected_dimension:
            raise EmbeddingError(
                f"Model dimension {actual_dimension} does not match expected "
                f"dimension {self.expected_dimension}."
            )

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed a sequence of non-empty strings in batches.

        Returns a ``float32`` array of shape ``(len(texts), expected_dimension)``.
        """

        items = self._validate_texts(texts)
        model = self._load_model()
        self._ensure_model_dimension(model)
        batches: list[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            batches.append(self._encode_batch(model, batch))
        result = np.vstack(batches).astype(np.float32, copy=False)
        if result.shape != (len(items), self.expected_dimension):
            raise EmbeddingError(
                f"Embedding output shape {result.shape} does not match "
                f"({len(items)}, {self.expected_dimension})."
            )
        return result

    def embed_chunks(self, chunks: Sequence[ChunkRecord]) -> np.ndarray:
        """Embed persisted chunks in their given order."""

        if isinstance(chunks, (str, bytes)) or not hasattr(chunks, "__iter__"):
            raise EmbeddingInputError("chunks must be a sequence of ChunkRecord objects.")
        chunk_list = list(chunks)
        if not chunk_list:
            raise EmbeddingInputError("At least one chunk is required for embedding.")
        texts: list[str] = []
        for index, chunk in enumerate(chunk_list):
            try:
                validated = (
                    chunk if isinstance(chunk, ChunkRecord) else ChunkRecord.model_validate(chunk)
                )
            except Exception as exc:
                raise EmbeddingInputError(
                    f"Chunk at index {index} is not a valid ChunkRecord: {exc}"
                ) from exc
            texts.append(validated.text)
        return self.embed_texts(texts)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one query string for retrieval without batching intermediates."""

        if not isinstance(query, str) or not query.strip():
            raise EmbeddingInputError("query must be a non-empty string.")
        model = self._load_model()
        self._ensure_model_dimension(model)
        return self._encode_batch(model, [query])[0]

    def preload(self) -> "EmbeddingService":
        """Load the model once and return this reusable service instance."""

        model = self._load_model()
        self._ensure_model_dimension(model)
        return self


# ---------------------------------------------------------------------------
# Process-level singleton / settings factory
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _cached_embedding_service(
    model_name: str,
    device: str,
    batch_size: int,
    expected_dimension: int,
    normalize_embeddings: bool,
    local_files_only: bool,
    cpu_threads: int,
) -> EmbeddingService:
    return EmbeddingService(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        expected_dimension=expected_dimension,
        normalize_embeddings=normalize_embeddings,
        local_files_only=local_files_only,
        cpu_threads=cpu_threads,
    )


_EMBEDDING_SERVICE_FACTORY_LOCK = threading.Lock()


def get_embedding_service(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
    batch_size: int = 32,
    expected_dimension: int = 384,
    normalize_embeddings: bool = True,
    local_files_only: bool = DEFAULT_LOCAL_FILES_ONLY,
    cpu_threads: int = DEFAULT_CPU_THREADS,
) -> EmbeddingService:
    """Return a cached, reusable :class:`EmbeddingService` per configuration.

    The factory lock prevents two concurrent first requests from constructing
    two separate services (and therefore loading two copies of the model).
    """

    with _EMBEDDING_SERVICE_FACTORY_LOCK:
        return _cached_embedding_service(
            model_name,
            device,
            batch_size,
            expected_dimension,
            normalize_embeddings,
            local_files_only,
            cpu_threads,
        )


def get_embedding_service_from_settings(settings: Settings | None = None) -> EmbeddingService:
    """Build/reuse the embedding service using the application's Settings."""

    settings = settings or get_settings()
    return get_embedding_service(
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
        expected_dimension=settings.embedding_dimension,
        local_files_only=settings.embedding_local_files_only,
        cpu_threads=getattr(settings, "embedding_cpu_threads", DEFAULT_CPU_THREADS),
    )


def clear_embedding_service_cache() -> None:
    """Clear cached services (useful for tests and deliberate model reloads)."""

    with _EMBEDDING_SERVICE_FACTORY_LOCK:
        _cached_embedding_service.cache_clear()


# ---------------------------------------------------------------------------
# Embedding validation / persistence
# ---------------------------------------------------------------------------


def validate_embeddings(
    embeddings: np.ndarray,
    *,
    chunk_ids: Sequence[str] | None = None,
    expected_dimension: int | None = None,
    normalized: bool = True,
) -> np.ndarray:
    """Validate an embedding matrix; return it as ``float32`` or raise clearly."""

    try:
        matrix = np.asarray(embeddings, dtype=np.float32)
    except Exception as exc:
        raise EmbeddingError(f"Embeddings are not a numeric array: {exc}") from exc
    if matrix.ndim != 2:
        raise EmbeddingError(
            f"Embeddings must be a 2-D array, got shape {matrix.shape}."
        )
    if chunk_ids is not None:
        ids = list(chunk_ids)
        if not ids:
            raise EmbeddingError("No chunk IDs were supplied for the embedding matrix.")
        if matrix.shape[0] != len(ids):
            raise EmbeddingError(
                f"Embedding matrix has {matrix.shape[0]} rows but {len(ids)} chunk IDs."
            )
        if len(set(ids)) != len(ids):
            raise EmbeddingError("Chunk IDs must be unique before persisting embeddings.")
    if expected_dimension is not None and matrix.shape[1] != expected_dimension:
        raise EmbeddingError(
            f"Embedding dimension {matrix.shape[1]} does not match expected "
            f"dimension {expected_dimension}."
        )
    if matrix.shape[0] == 0:
        raise EmbeddingError("Embedding matrix must contain at least one row.")
    if not np.all(np.isfinite(matrix)):
        raise EmbeddingError("Embedding matrix contains non-finite values.")
    if normalized:
        norms = np.linalg.norm(matrix, axis=1)
        if np.any(norms <= 0) or np.any(np.abs(norms - 1.0) > 1e-2):
            raise EmbeddingError("Embedding vectors must be unit-normalised.")
    return matrix


def load_chunk_corpus_stats(path: str | Path) -> list[ChunkRecord]:
    """Read chunks from a JSONL path without importing the chunking service."""

    source = Path(path)
    if not source.is_file():
        return []
    return [
        ChunkRecord.model_validate(json.loads(line))
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_embeddings(
    chunks: Sequence[ChunkRecord],
    embeddings: np.ndarray,
    output_dir: str | Path,
    *,
    model_name: str,
    dimension: int,
    normalized: bool = True,
) -> EmbeddingManifest:
    """Atomically persist ``embeddings.npz`` + manifest for ordered chunks."""

    chunks = list(chunks)
    if not chunks:
        raise EmbeddingError("At least one chunk is required to persist embeddings.")
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    matrix = validate_embeddings(
        embeddings,
        chunk_ids=chunk_ids,
        expected_dimension=dimension,
        normalized=normalized,
    )
    if len(set(chunk_ids)) != len(chunk_ids):
        raise EmbeddingError("Duplicate chunk IDs detected before persisting embeddings.")
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = EmbeddingManifest(
        embedding_model=model_name,
        dimension=dimension,
        chunk_count=len(chunks),
        normalized=normalized,
        chunks_file="chunks.jsonl",
        embeddings_file=EMBEDDINGS_FILENAME,
        chunk_ids=chunk_ids,
    )

    embeddings_path = target_dir / EMBEDDINGS_FILENAME
    temporary_npz = embeddings_path.with_name(embeddings_path.name + ".tmp.npz")
    np.savez(
        temporary_npz,
        embeddings=matrix.astype(np.float32, copy=False),
        chunk_ids=np.asarray(chunk_ids, dtype=np.str_),
    )
    os.replace(temporary_npz, embeddings_path)

    manifest_path = target_dir / EMBEDDING_MANIFEST_FILENAME
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary_manifest, manifest_path)
    return manifest


def read_embeddings(output_dir: str | Path) -> tuple[np.ndarray, list[str], dict[str, Any]]:
    """Read persisted embeddings, chunk IDs and manifest (for tests/verification)."""

    target_dir = Path(output_dir)
    embeddings_path = target_dir / EMBEDDINGS_FILENAME
    manifest_path = target_dir / EMBEDDING_MANIFEST_FILENAME
    if not embeddings_path.is_file() or not manifest_path.is_file():
        raise EmbeddingError(
            f"Persisted embeddings/manifest not found under {target_dir}."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(embeddings_path, allow_pickle=False) as archive:
        embeddings = np.asarray(archive["embeddings"], dtype=np.float32)
        chunk_ids = [str(item) for item in archive["chunk_ids"].tolist()]
    return embeddings, chunk_ids, manifest


__all__ = [
    "DEFAULT_LOCAL_FILES_ONLY",
    "EMBEDDINGS_FILENAME",
    "EMBEDDING_MANIFEST_FILENAME",
    "EmbeddingError",
    "EmbeddingInputError",
    "EmbeddingService",
    "clear_embedding_service_cache",
    "get_embedding_service",
    "get_embedding_service_from_settings",
    "read_embeddings",
    "validate_embeddings",
    "write_embeddings",
]
