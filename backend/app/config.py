"""Application configuration loaded from environment variables.

Configuration is kept separate from application logic: ``load_settings`` reads
environment variables (hydrated from an optional local ``.env`` file via
python-dotenv) and returns an immutable ``Settings`` instance that the FastAPI
application consumes.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = BACKEND_DIR / ".env"

DEFAULT_APP_NAME = "FinBase AI Customer Support Assistant API"
DEFAULT_APP_DESCRIPTION = (
    "Backend API for the FinBase AI Customer Support Assistant. "
    "Phases 1-5 provide health/configuration, ingestion, validation, chunking, "
    "embeddings, persistent ChromaDB indexing, and semantic retrieval. "
    "Phase 6 adds grounded answer generation over retrieved evidence with "
    "citation validation and safe abstention; chat memory/UI remain later phases."
)
DEFAULT_CORS_ORIGINS = ("http://localhost:5555", "http://127.0.0.1:5555")

# Phase 3 (chunking + local embeddings) configuration.
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION = 384
DEFAULT_EMBEDDING_BATCH_SIZE = 32
DEFAULT_EMBEDDING_LOCAL_FILES_ONLY = False
DEFAULT_EMBEDDING_CPU_THREADS = 1
MAX_EMBEDDING_CPU_THREADS = 64
DEFAULT_EMBEDDING_PRELOAD = False
DEFAULT_PROCESSED_DATA_DIR = BACKEND_DIR / "data" / "processed"

# Phase 4 (persistent ChromaDB vector store) configuration.
DEFAULT_CHROMA_DB_DIR = BACKEND_DIR / "data" / "chroma_db"
DEFAULT_CHROMA_COLLECTION_NAME = "finbase_policy_chunks"
_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$")
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")

# Phase 5 (semantic retrieval) configuration. ChromaDB returns cosine distance
# (0 = identical direction, 2 = opposite); relevance_score = 1 - distance.
MAX_RETRIEVAL_TOP_K = 20
MAX_RETRIEVAL_CANDIDATE_POOL_SIZE = 100
MAX_RETRIEVAL_QUERY_CHARS = 2000
DEFAULT_RETRIEVAL_TOP_K = 5
DEFAULT_RETRIEVAL_MIN_RELEVANCE = 0.35
DEFAULT_RETRIEVAL_MAX_DISTANCE: float | None = None
DEFAULT_RETRIEVAL_CANDIDATE_POOL_SIZE = 20
DEFAULT_RETRIEVAL_FLAGGED_PENALTY = 0.02
DEFAULT_RETRIEVAL_DUPLICATE_THRESHOLD = 0.92

# Phase 6 (grounded LLM answer generation). No provider calls by default.
LLM_PROVIDERS = ("none", "openai_compatible", "ollama")
DEFAULT_LLM_PROVIDER = "none"
DEFAULT_LLM_MODEL = ""
DEFAULT_LLM_BASE_URL = ""
DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_MAX_TOKENS = 700
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0

# Phase A answerability threshold. Retrieval keeps candidates at or above
# RETRIEVAL_MIN_RELEVANCE; answer generation additionally requires the primary
# supporting evidence to meet ANSWER_MIN_RELEVANCE. The answer threshold must be
# at least as strict as the retrieval floor so the two layers share one explicit
# policy instead of a hidden constant.
DEFAULT_ANSWER_MIN_RELEVANCE = 0.45


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable runtime settings for the FastAPI application."""

    app_name: str = DEFAULT_APP_NAME
    app_description: str = DEFAULT_APP_DESCRIPTION
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    # Phase 3: section-aware chunking and local Sentence Transformer embeddings.
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE
    embedding_device: str = "cpu"
    embedding_local_files_only: bool = DEFAULT_EMBEDDING_LOCAL_FILES_ONLY
    embedding_cpu_threads: int = DEFAULT_EMBEDDING_CPU_THREADS
    embedding_preload: bool = DEFAULT_EMBEDDING_PRELOAD
    processed_data_dir: Path = DEFAULT_PROCESSED_DATA_DIR
    # Phase 4: persistent ChromaDB vector store (indexing only in this phase).
    chroma_db_dir: Path = DEFAULT_CHROMA_DB_DIR
    chroma_collection_name: str = DEFAULT_CHROMA_COLLECTION_NAME
    # Phase 5: semantic retrieval over the indexed collection (no LLM/chat).
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    retrieval_min_relevance: float = DEFAULT_RETRIEVAL_MIN_RELEVANCE
    retrieval_max_distance: float | None = DEFAULT_RETRIEVAL_MAX_DISTANCE
    retrieval_candidate_pool_size: int = DEFAULT_RETRIEVAL_CANDIDATE_POOL_SIZE
    retrieval_flagged_penalty: float = DEFAULT_RETRIEVAL_FLAGGED_PENALTY
    retrieval_duplicate_threshold: float = DEFAULT_RETRIEVAL_DUPLICATE_THRESHOLD
    # Phase 6: grounded answer generation (provider disabled by default).
    answer_min_relevance: float = DEFAULT_ANSWER_MIN_RELEVANCE
    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_model: str = DEFAULT_LLM_MODEL
    llm_api_key: str = ""
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_temperature: float = DEFAULT_LLM_TEMPERATURE
    llm_max_tokens: int = DEFAULT_LLM_MAX_TOKENS
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not 100 <= self.chunk_size <= 8000:
            raise ValueError(
                f"CHUNK_SIZE must be between 100 and 8000, got {self.chunk_size}."
            )
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP must be between 0 and CHUNK_SIZE - 1, "
                f"got {self.chunk_overlap} for chunk size {self.chunk_size}."
            )
        if not self.embedding_model.strip():
            raise ValueError("EMBEDDING_MODEL must not be blank.")
        if self.embedding_dimension <= 0:
            raise ValueError(
                f"EMBEDDING_DIMENSION must be positive, got {self.embedding_dimension}."
            )
        if not 1 <= self.embedding_batch_size <= 1024:
            raise ValueError(
                "EMBEDDING_BATCH_SIZE must be between 1 and 1024, "
                f"got {self.embedding_batch_size}."
            )
        if not self.embedding_device.strip():
            raise ValueError("EMBEDDING_DEVICE must not be blank.")
        if (
            isinstance(self.embedding_cpu_threads, bool)
            or not isinstance(self.embedding_cpu_threads, int)
            or not 1 <= self.embedding_cpu_threads <= MAX_EMBEDDING_CPU_THREADS
        ):
            raise ValueError(
                "EMBEDDING_CPU_THREADS must be between 1 and "
                f"{MAX_EMBEDDING_CPU_THREADS}, got {self.embedding_cpu_threads}."
            )
        name = self.chroma_collection_name
        if (
            not isinstance(name, str)
            or not _COLLECTION_NAME_RE.fullmatch(name)
            or ".." in name
            or _IPV4_RE.fullmatch(name)
        ):
            raise ValueError(
                "CHROMA_COLLECTION_NAME must be 3-512 characters from [a-zA-Z0-9._-], "
                "start and end with an alphanumeric character, contain no '..', and not "
                f"be an IP address, got {name!r}."
            )
        if (
            isinstance(self.retrieval_top_k, bool)
            or not isinstance(self.retrieval_top_k, int)
            or not 1 <= self.retrieval_top_k <= MAX_RETRIEVAL_TOP_K
        ):
            raise ValueError(
                f"RETRIEVAL_TOP_K must be between 1 and {MAX_RETRIEVAL_TOP_K}, "
                f"got {self.retrieval_top_k}."
            )
        if not 0.0 <= self.retrieval_min_relevance <= 1.0:
            raise ValueError(
                "RETRIEVAL_MIN_RELEVANCE must be between 0.0 and 1.0, "
                f"got {self.retrieval_min_relevance}."
            )
        if self.retrieval_max_distance is not None and not (
            0.0 <= self.retrieval_max_distance <= 2.0
        ):
            raise ValueError(
                "RETRIEVAL_MAX_DISTANCE must be between 0.0 and 2.0 when set, "
                f"got {self.retrieval_max_distance}."
            )
        if (
            isinstance(self.retrieval_candidate_pool_size, bool)
            or not isinstance(self.retrieval_candidate_pool_size, int)
            or not 1 <= self.retrieval_candidate_pool_size <= MAX_RETRIEVAL_CANDIDATE_POOL_SIZE
        ):
            raise ValueError(
                "RETRIEVAL_CANDIDATE_POOL_SIZE must be between 1 and "
                f"{MAX_RETRIEVAL_CANDIDATE_POOL_SIZE}, got {self.retrieval_candidate_pool_size}."
            )
        if self.retrieval_candidate_pool_size < self.retrieval_top_k:
            raise ValueError(
                "RETRIEVAL_CANDIDATE_POOL_SIZE must be greater than or equal to "
                f"RETRIEVAL_TOP_K ({self.retrieval_top_k}), got "
                f"{self.retrieval_candidate_pool_size}."
            )
        if not 0.0 <= self.retrieval_flagged_penalty <= 1.0:
            raise ValueError(
                "RETRIEVAL_FLAGGED_PENALTY must be between 0.0 and 1.0, "
                f"got {self.retrieval_flagged_penalty}."
            )
        if not 0.5 <= self.retrieval_duplicate_threshold <= 1.0:
            raise ValueError(
                "RETRIEVAL_DUPLICATE_THRESHOLD must be between 0.5 and 1.0, "
                f"got {self.retrieval_duplicate_threshold}."
            )
        if (
            isinstance(self.answer_min_relevance, bool)
            or not isinstance(self.answer_min_relevance, (int, float))
            or math.isnan(float(self.answer_min_relevance))
            or not 0.0 <= float(self.answer_min_relevance) <= 1.0
        ):
            raise ValueError(
                "ANSWER_MIN_RELEVANCE must be between 0.0 and 1.0, "
                f"got {self.answer_min_relevance}."
            )
        if self.answer_min_relevance < self.retrieval_min_relevance:
            raise ValueError(
                "ANSWER_MIN_RELEVANCE must be greater than or equal to "
                f"RETRIEVAL_MIN_RELEVANCE ({self.retrieval_min_relevance}), "
                f"got {self.answer_min_relevance}."
            )
        provider = (self.llm_provider or "").strip().lower()
        if provider not in LLM_PROVIDERS:
            raise ValueError(
                f"LLM_PROVIDER must be one of {', '.join(LLM_PROVIDERS)}, got {self.llm_provider!r}."
            )
        if self.llm_temperature < 0.0 or self.llm_temperature > 2.0:
            raise ValueError(
                f"LLM_TEMPERATURE must be between 0.0 and 2.0, got {self.llm_temperature}."
            )
        if isinstance(self.llm_max_tokens, bool) or not isinstance(self.llm_max_tokens, int) or not 1 <= self.llm_max_tokens <= 4096:
            raise ValueError(
                f"LLM_MAX_TOKENS must be between 1 and 4096, got {self.llm_max_tokens}."
            )
        if not 1.0 <= float(self.llm_timeout_seconds) <= 120.0:
            raise ValueError(
                f"LLM_TIMEOUT_SECONDS must be between 1 and 120 seconds, got {self.llm_timeout_seconds}."
            )
        if provider != "none" and not self.llm_model.strip():
            raise ValueError("LLM_MODEL must be set when LLM_PROVIDER is enabled.")
        if provider == "openai_compatible" and not self.llm_api_key.strip():
            raise ValueError("LLM_API_KEY must be set when LLM_PROVIDER=openai_compatible.")
        if provider == "openai_compatible" and not self.llm_base_url.strip():
            raise ValueError("LLM_BASE_URL must be set when LLM_PROVIDER=openai_compatible.")
        if self.environment.lower() in {"production", "prod"}:
            if self.debug:
                raise ValueError("APP_DEBUG must be false in production.")
            if self.cors_origins == DEFAULT_CORS_ORIGINS:
                raise ValueError("CORS_ORIGINS must be explicitly configured for production (do not use localhost defaults).")
            if any(o.strip() == "*" for o in self.cors_origins):
                raise ValueError("CORS_ORIGINS must not use wildcard '*' in production.")
            if any("localhost" in o or "127.0.0.1" in o for o in self.cors_origins):
                raise ValueError("CORS_ORIGINS must not include localhost/127.0.0.1 in production.")
            if self.llm_api_key.strip().lower() in {"changeme", "replace-me", "your-api-key", "your_api_key", "placeholder"}:
                raise ValueError("LLM_API_KEY must not be a placeholder value in production.")


def _parse_bool(raw: str, *, name: str, default: bool) -> bool:
    normalized = raw.strip().lower()
    if not normalized:
        return default
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value (true/false), got {raw!r}.")


def _parse_port(raw: str, *, default: int) -> int:
    normalized = raw.strip()
    if not normalized:
        return default
    try:
        port = int(normalized)
    except ValueError as exc:
        raise ValueError(f"APP_PORT must be an integer, got {raw!r}.") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"APP_PORT must be between 1 and 65535, got {port}.")
    return port


def _parse_cors_origins(raw: str) -> tuple[str, ...]:
    return tuple(
        origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()
    )


def _parse_int(
    raw: str,
    *,
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    normalized = raw.strip()
    if not normalized:
        return default
    try:
        value = int(normalized)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}.")
    return value


def _parse_float(
    raw: str,
    *,
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    normalized = raw.strip()
    if not normalized:
        return default
    try:
        value = float(normalized)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {raw!r}.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}.")
    return value


def _parse_optional_float(
    raw: str,
    *,
    name: str,
    minimum: float,
    maximum: float,
) -> float | None:
    normalized = raw.strip()
    if not normalized:
        return None
    try:
        value = float(normalized)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {raw!r}.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}.")
    return value


def _parse_directory(raw: str, *, default: Path) -> Path:
    normalized = raw.strip()
    if not normalized:
        return default
    path = Path(normalized).expanduser()
    if not path.is_absolute():
        path = BACKEND_DIR / path
    return path


def load_settings(env_file: Path | str | None = None) -> Settings:
    """Load settings from the environment, hydrated by a local ``.env`` file.

    Variables already present in the process environment take precedence over
    values in the ``.env`` file, which keeps deployment overrides explicit and
    predictable.
    """

    dotenv_path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
    load_dotenv(dotenv_path=dotenv_path, override=False)

    defaults = Settings()
    cors_origins = _parse_cors_origins(os.getenv("CORS_ORIGINS", ""))
    chunk_size = _parse_int(
        os.getenv("CHUNK_SIZE", ""),
        name="CHUNK_SIZE",
        default=defaults.chunk_size,
        minimum=100,
        maximum=8000,
    )
    chunk_overlap = _parse_int(
        os.getenv("CHUNK_OVERLAP", ""),
        name="CHUNK_OVERLAP",
        default=defaults.chunk_overlap,
        minimum=0,
        maximum=chunk_size - 1,
    )

    return Settings(
        app_name=os.getenv("APP_NAME", "").strip() or defaults.app_name,
        app_version=os.getenv("APP_VERSION", "").strip() or defaults.app_version,
        environment=os.getenv("APP_ENVIRONMENT", "").strip() or defaults.environment,
        debug=_parse_bool(
            os.getenv("APP_DEBUG", ""),
            name="APP_DEBUG",
            default=defaults.debug,
        ),
        host=os.getenv("APP_HOST", "").strip() or defaults.host,
        port=_parse_port(os.getenv("APP_PORT", ""), default=defaults.port),
        cors_origins=cors_origins or defaults.cors_origins,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or defaults.embedding_model,
        embedding_dimension=_parse_int(
            os.getenv("EMBEDDING_DIMENSION", ""),
            name="EMBEDDING_DIMENSION",
            default=defaults.embedding_dimension,
            minimum=1,
            maximum=16384,
        ),
        embedding_batch_size=_parse_int(
            os.getenv("EMBEDDING_BATCH_SIZE", ""),
            name="EMBEDDING_BATCH_SIZE",
            default=defaults.embedding_batch_size,
            minimum=1,
            maximum=1024,
        ),
        embedding_device=os.getenv("EMBEDDING_DEVICE", "").strip() or defaults.embedding_device,
        embedding_local_files_only=_parse_bool(
            os.getenv("EMBEDDING_LOCAL_FILES_ONLY", ""),
            name="EMBEDDING_LOCAL_FILES_ONLY",
            default=defaults.embedding_local_files_only,
        ),
        embedding_cpu_threads=_parse_int(
            os.getenv("EMBEDDING_CPU_THREADS", ""),
            name="EMBEDDING_CPU_THREADS",
            default=defaults.embedding_cpu_threads,
            minimum=1,
            maximum=MAX_EMBEDDING_CPU_THREADS,
        ),
        embedding_preload=_parse_bool(
            os.getenv("EMBEDDING_PRELOAD", ""),
            name="EMBEDDING_PRELOAD",
            default=defaults.embedding_preload,
        ),
        processed_data_dir=_parse_directory(
            os.getenv("PROCESSED_DATA_DIR", ""), default=defaults.processed_data_dir
        ),
        chroma_db_dir=_parse_directory(
            os.getenv("CHROMA_DB_DIR", ""), default=defaults.chroma_db_dir
        ),
        chroma_collection_name=(
            os.getenv("CHROMA_COLLECTION_NAME", "").strip() or defaults.chroma_collection_name
        ),
        retrieval_top_k=_parse_int(
            os.getenv("RETRIEVAL_TOP_K", ""),
            name="RETRIEVAL_TOP_K",
            default=defaults.retrieval_top_k,
            minimum=1,
            maximum=MAX_RETRIEVAL_TOP_K,
        ),
        retrieval_min_relevance=_parse_float(
            os.getenv("RETRIEVAL_MIN_RELEVANCE", ""),
            name="RETRIEVAL_MIN_RELEVANCE",
            default=defaults.retrieval_min_relevance,
            minimum=0.0,
            maximum=1.0,
        ),
        retrieval_max_distance=_parse_optional_float(
            os.getenv("RETRIEVAL_MAX_DISTANCE", ""),
            name="RETRIEVAL_MAX_DISTANCE",
            minimum=0.0,
            maximum=2.0,
        ),
        retrieval_candidate_pool_size=_parse_int(
            os.getenv("RETRIEVAL_CANDIDATE_POOL_SIZE", ""),
            name="RETRIEVAL_CANDIDATE_POOL_SIZE",
            default=defaults.retrieval_candidate_pool_size,
            minimum=1,
            maximum=MAX_RETRIEVAL_CANDIDATE_POOL_SIZE,
        ),
        retrieval_flagged_penalty=_parse_float(
            os.getenv("RETRIEVAL_FLAGGED_PENALTY", ""),
            name="RETRIEVAL_FLAGGED_PENALTY",
            default=defaults.retrieval_flagged_penalty,
            minimum=0.0,
            maximum=1.0,
        ),
        retrieval_duplicate_threshold=_parse_float(
            os.getenv("RETRIEVAL_DUPLICATE_THRESHOLD", ""),
            name="RETRIEVAL_DUPLICATE_THRESHOLD",
            default=defaults.retrieval_duplicate_threshold,
            minimum=0.5,
            maximum=1.0,
        ),
        answer_min_relevance=_parse_float(
            os.getenv("ANSWER_MIN_RELEVANCE", ""),
            name="ANSWER_MIN_RELEVANCE",
            default=defaults.answer_min_relevance,
            minimum=0.0,
            maximum=1.0,
        ),
        llm_provider=(os.getenv("LLM_PROVIDER", "").strip().lower() or defaults.llm_provider),
        llm_model=os.getenv("LLM_MODEL", "").strip() or defaults.llm_model,
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "").strip() or defaults.llm_base_url,
        llm_temperature=_parse_float(
            os.getenv("LLM_TEMPERATURE", ""),
            name="LLM_TEMPERATURE",
            default=defaults.llm_temperature,
            minimum=0.0,
            maximum=2.0,
        ),
        llm_max_tokens=_parse_int(
            os.getenv("LLM_MAX_TOKENS", ""),
            name="LLM_MAX_TOKENS",
            default=defaults.llm_max_tokens,
            minimum=1,
            maximum=4096,
        ),
        llm_timeout_seconds=_parse_float(
            os.getenv("LLM_TIMEOUT_SECONDS", ""),
            name="LLM_TIMEOUT_SECONDS",
            default=defaults.llm_timeout_seconds,
            minimum=1.0,
            maximum=120.0,
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings for the running application process."""

    return load_settings()
