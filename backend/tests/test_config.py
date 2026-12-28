"""Tests for environment-driven configuration loading."""

from pathlib import Path

import pytest

from app.config import BACKEND_DIR, Settings, load_settings

SETTINGS_ENV_VARS = (
    "APP_NAME",
    "APP_VERSION",
    "APP_ENVIRONMENT",
    "APP_DEBUG",
    "APP_HOST",
    "APP_PORT",
    "CORS_ORIGINS",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSION",
    "EMBEDDING_BATCH_SIZE",
    "EMBEDDING_DEVICE",
    "EMBEDDING_LOCAL_FILES_ONLY",
    "EMBEDDING_CPU_THREADS",
    "EMBEDDING_PRELOAD",
    "PROCESSED_DATA_DIR",
    "CHROMA_DB_DIR",
    "CHROMA_COLLECTION_NAME",
    "RETRIEVAL_TOP_K",
    "RETRIEVAL_MIN_RELEVANCE",
    "RETRIEVAL_MAX_DISTANCE",
    "RETRIEVAL_CANDIDATE_POOL_SIZE",
    "RETRIEVAL_FLAGGED_PENALTY",
    "RETRIEVAL_DUPLICATE_THRESHOLD",
    "ANSWER_MIN_RELEVANCE",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_TIMEOUT_SECONDS",
)


@pytest.fixture(autouse=True)
def _clean_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure developer shell variables do not leak into configuration tests."""

    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _write_env_file(path: Path, content: str) -> Path:
    env_file = path / ".env"
    env_file.write_text(content, encoding="utf-8")
    return env_file


def test_defaults_are_used_when_no_env_file_or_variables_exist(tmp_path: Path) -> None:
    settings = load_settings(env_file=tmp_path / "missing.env")

    assert settings == Settings()


def test_values_are_loaded_from_dotenv_file(tmp_path: Path) -> None:
    env_file = _write_env_file(
        tmp_path,
        "\n".join(
            [
                "APP_NAME=FinBase Test API",
                "APP_VERSION=9.9.9",
                "APP_ENVIRONMENT=staging",
                "APP_DEBUG=true",
                "APP_HOST=0.0.0.0",
                "APP_PORT=9001",
                "CORS_ORIGINS=http://localhost:5173/, http://127.0.0.1:5173",
            ]
        ),
    )

    settings = load_settings(env_file=env_file)

    assert settings.app_name == "FinBase Test API"
    assert settings.app_version == "9.9.9"
    assert settings.environment == "staging"
    assert settings.debug is True
    assert settings.host == "0.0.0.0"
    assert settings.port == 9001
    assert settings.cors_origins == (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    )


def test_process_environment_takes_precedence_over_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = _write_env_file(tmp_path, "APP_PORT=9001\nCORS_ORIGINS=http://from-file:5173\n")
    monkeypatch.setenv("APP_PORT", "9100")
    monkeypatch.setenv("CORS_ORIGINS", "http://from-shell:5173")

    settings = load_settings(env_file=env_file)

    assert settings.port == 9100
    assert settings.cors_origins == ("http://from-shell:5173",)


def test_blank_optional_values_fall_back_to_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_DEBUG", "")
    monkeypatch.setenv("CORS_ORIGINS", "  ")

    settings = load_settings(env_file=tmp_path / "missing.env")

    assert settings.debug is False
    assert settings.cors_origins == Settings().cors_origins


@pytest.mark.parametrize("raw_port", ["not-a-number", "0", "65536", "-1"])
def test_invalid_port_raises_clear_error(
    raw_port: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_PORT", raw_port)

    with pytest.raises(ValueError, match="APP_PORT"):
        load_settings(env_file=tmp_path / "missing.env")


def test_invalid_boolean_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APP_DEBUG", "sometimes")

    with pytest.raises(ValueError, match="APP_DEBUG"):
        load_settings(env_file=tmp_path / "missing.env")


def test_phase_3_defaults_are_configured() -> None:
    settings = Settings()

    assert settings.chunk_size == 700
    assert settings.chunk_overlap == 100
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.embedding_dimension == 384
    assert settings.embedding_batch_size == 32
    assert settings.embedding_device == "cpu"
    assert settings.embedding_cpu_threads == 1
    assert settings.embedding_preload is False
    assert settings.processed_data_dir.parts[-2:] == ("data", "processed")


def test_embedding_runtime_values_load_from_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = _write_env_file(
        tmp_path,
        "EMBEDDING_CPU_THREADS=2\nEMBEDDING_PRELOAD=true\n",
    )
    monkeypatch.setenv("EMBEDDING_CPU_THREADS", "3")

    settings = load_settings(env_file=env_file)

    assert settings.embedding_cpu_threads == 3
    assert settings.embedding_preload is True


@pytest.mark.parametrize("raw_threads", ["0", "65", "many"])
def test_invalid_embedding_cpu_threads_raises_clear_error(
    raw_threads: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBEDDING_CPU_THREADS", raw_threads)

    with pytest.raises(ValueError, match="EMBEDDING_CPU_THREADS"):
        load_settings(env_file=tmp_path / "missing.env")


def test_invalid_embedding_preload_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EMBEDDING_PRELOAD", "sometimes")

    with pytest.raises(ValueError, match="EMBEDDING_PRELOAD"):
        load_settings(env_file=tmp_path / "missing.env")


def test_phase_3_values_load_from_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "processed-output"
    env_file = _write_env_file(
        tmp_path,
        "\n".join(
            [
                "CHUNK_SIZE=900",
                "CHUNK_OVERLAP=150",
                "EMBEDDING_MODEL=sentence-transformers/paraphrase-MiniLM-L3-v2",
                "EMBEDDING_DIMENSION=384",
                "EMBEDDING_BATCH_SIZE=16",
                "EMBEDDING_DEVICE=cpu",
                f"PROCESSED_DATA_DIR={output_dir}",
            ]
        ),
    )
    monkeypatch.setenv("CHUNK_SIZE", "800")

    settings = load_settings(env_file=env_file)

    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 150
    assert settings.embedding_model == "sentence-transformers/paraphrase-MiniLM-L3-v2"
    assert settings.embedding_dimension == 384
    assert settings.embedding_batch_size == 16
    assert settings.embedding_device == "cpu"
    assert settings.processed_data_dir == output_dir


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("CHUNK_SIZE", "50", "CHUNK_SIZE"),
        ("CHUNK_SIZE", "not-a-number", "CHUNK_SIZE"),
        ("CHUNK_OVERLAP", "-1", "CHUNK_OVERLAP"),
        ("CHUNK_OVERLAP", "700", "CHUNK_OVERLAP"),
        ("EMBEDDING_DIMENSION", "0", "EMBEDDING_DIMENSION"),
        ("EMBEDDING_BATCH_SIZE", "0", "EMBEDDING_BATCH_SIZE"),
    ],
)
def test_invalid_phase_3_settings_raise_clear_errors(
    name: str,
    value: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=message):
        load_settings(env_file=tmp_path / "missing.env")


def test_phase_4_defaults_are_configured() -> None:
    settings = Settings()

    assert settings.chroma_db_dir.parts[-2:] == ("data", "chroma_db")
    assert settings.chroma_db_dir.is_absolute()
    assert settings.chroma_collection_name == "finbase_policy_chunks"
    # The collection reuses the Phase 3 embedding dimension (384).
    assert settings.embedding_dimension == 384


def test_phase_4_values_load_from_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chroma_dir = tmp_path / "custom-chroma"
    env_file = _write_env_file(
        tmp_path,
        "\n".join(
            [
                f"CHROMA_DB_DIR={chroma_dir}",
                "CHROMA_COLLECTION_NAME=FinBase_Chunks-v1.test",
            ]
        ),
    )
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "shell_override_chunks")

    settings = load_settings(env_file=env_file)

    assert settings.chroma_db_dir == chroma_dir
    assert settings.chroma_collection_name == "shell_override_chunks"


def test_phase_4_relative_chroma_dir_resolves_against_backend_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHROMA_DB_DIR", "data/relative_chroma")

    settings = load_settings(env_file=tmp_path / "missing.env")

    assert settings.chroma_db_dir == BACKEND_DIR / "data" / "relative_chroma"


def test_blank_chroma_collection_name_falls_back_to_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", "   ")

    settings = load_settings(env_file=tmp_path / "missing.env")

    assert settings.chroma_collection_name == "finbase_policy_chunks"


@pytest.mark.parametrize(
    "bad_name",
    [
        "ab",
        "bad name",
        "-leading",
        "trailing-",
        "has..dots",
        "192.168.1.10",
        "slash/name",
        "x" * 513,
    ],
)
def test_invalid_chroma_collection_name_raises_clear_error(
    bad_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHROMA_COLLECTION_NAME", bad_name)

    with pytest.raises(ValueError, match="CHROMA_COLLECTION_NAME"):
        load_settings(env_file=tmp_path / "missing.env")


def test_phase_5_retrieval_defaults_are_configured() -> None:
    settings = Settings()

    assert settings.retrieval_top_k == 5
    assert settings.retrieval_min_relevance == 0.35
    assert settings.retrieval_max_distance is None
    assert settings.retrieval_candidate_pool_size == 20
    assert settings.retrieval_flagged_penalty == 0.02
    assert settings.retrieval_duplicate_threshold == 0.92


def test_phase_5_retrieval_values_load_from_dotenv_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = _write_env_file(
        tmp_path,
        "\n".join(
            [
                "RETRIEVAL_TOP_K=7",
                "RETRIEVAL_MIN_RELEVANCE=0.40",
                "RETRIEVAL_MAX_DISTANCE=0.70",
                "RETRIEVAL_CANDIDATE_POOL_SIZE=30",
                "RETRIEVAL_FLAGGED_PENALTY=0.05",
                "RETRIEVAL_DUPLICATE_THRESHOLD=0.95",
            ]
        ),
    )
    monkeypatch.setenv("RETRIEVAL_TOP_K", "9")
    monkeypatch.setenv("RETRIEVAL_MAX_DISTANCE", "0.60")

    settings = load_settings(env_file=env_file)

    assert settings.retrieval_top_k == 9
    assert settings.retrieval_min_relevance == 0.40
    assert settings.retrieval_max_distance == 0.60
    assert settings.retrieval_candidate_pool_size == 30
    assert settings.retrieval_flagged_penalty == 0.05
    assert settings.retrieval_duplicate_threshold == 0.95


def test_blank_retrieval_max_distance_uses_default_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RETRIEVAL_MAX_DISTANCE", "   ")

    settings = load_settings(env_file=tmp_path / "missing.env")

    assert settings.retrieval_max_distance is None


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("RETRIEVAL_TOP_K", "0", "RETRIEVAL_TOP_K"),
        ("RETRIEVAL_TOP_K", "21", "RETRIEVAL_TOP_K"),
        ("RETRIEVAL_TOP_K", "nope", "RETRIEVAL_TOP_K"),
        ("RETRIEVAL_MIN_RELEVANCE", "-0.1", "RETRIEVAL_MIN_RELEVANCE"),
        ("RETRIEVAL_MIN_RELEVANCE", "1.1", "RETRIEVAL_MIN_RELEVANCE"),
        ("RETRIEVAL_MIN_RELEVANCE", "nan", "RETRIEVAL_MIN_RELEVANCE"),
        ("RETRIEVAL_MAX_DISTANCE", "-0.1", "RETRIEVAL_MAX_DISTANCE"),
        ("RETRIEVAL_MAX_DISTANCE", "2.1", "RETRIEVAL_MAX_DISTANCE"),
        ("RETRIEVAL_MAX_DISTANCE", "inf", "RETRIEVAL_MAX_DISTANCE"),
        ("RETRIEVAL_CANDIDATE_POOL_SIZE", "0", "RETRIEVAL_CANDIDATE_POOL_SIZE"),
        ("RETRIEVAL_CANDIDATE_POOL_SIZE", "101", "RETRIEVAL_CANDIDATE_POOL_SIZE"),
        ("RETRIEVAL_FLAGGED_PENALTY", "-0.01", "RETRIEVAL_FLAGGED_PENALTY"),
        ("RETRIEVAL_FLAGGED_PENALTY", "1.5", "RETRIEVAL_FLAGGED_PENALTY"),
        ("RETRIEVAL_DUPLICATE_THRESHOLD", "0.4", "RETRIEVAL_DUPLICATE_THRESHOLD"),
        ("RETRIEVAL_DUPLICATE_THRESHOLD", "1.1", "RETRIEVAL_DUPLICATE_THRESHOLD"),
    ],
)
def test_invalid_phase_5_settings_raise_clear_errors(
    name: str,
    value: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=message):
        load_settings(env_file=tmp_path / "missing.env")


def test_retrieval_candidate_pool_must_cover_top_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "10")
    monkeypatch.setenv("RETRIEVAL_CANDIDATE_POOL_SIZE", "5")

    with pytest.raises(ValueError, match="RETRIEVAL_CANDIDATE_POOL_SIZE"):
        load_settings(env_file=tmp_path / "missing.env")


def test_phase_a_answer_threshold_default_is_configured() -> None:
    settings = Settings()

    assert settings.answer_min_relevance == 0.45
    assert settings.answer_min_relevance >= settings.retrieval_min_relevance


def test_answer_threshold_loads_from_dotenv_file(tmp_path: Path) -> None:
    env_file = _write_env_file(
        tmp_path,
        "RETRIEVAL_MIN_RELEVANCE=0.40\nANSWER_MIN_RELEVANCE=0.55\n",
    )

    settings = load_settings(env_file=env_file)

    assert settings.retrieval_min_relevance == 0.40
    assert settings.answer_min_relevance == 0.55


def test_answer_threshold_process_env_overrides_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = _write_env_file(tmp_path, "ANSWER_MIN_RELEVANCE=0.55\n")
    monkeypatch.setenv("ANSWER_MIN_RELEVANCE", "0.60")

    settings = load_settings(env_file=env_file)

    assert settings.answer_min_relevance == 0.60


@pytest.mark.parametrize("answer_threshold", [0.35, 0.45])
def test_answer_threshold_equal_to_or_above_retrieval_floor_is_accepted(
    answer_threshold: float,
) -> None:
    settings = Settings(
        retrieval_min_relevance=0.35,
        answer_min_relevance=answer_threshold,
    )

    assert settings.answer_min_relevance == answer_threshold


def test_answer_threshold_rejects_value_below_retrieval_floor() -> None:
    with pytest.raises(ValueError, match="ANSWER_MIN_RELEVANCE"):
        Settings(retrieval_min_relevance=0.35, answer_min_relevance=0.34)

    with pytest.raises(ValueError, match="ANSWER_MIN_RELEVANCE"):
        Settings(retrieval_min_relevance=0.50, answer_min_relevance=0.45)


@pytest.mark.parametrize(
    "value, message",
    [
        ("-0.01", "ANSWER_MIN_RELEVANCE"),
        ("1.01", "ANSWER_MIN_RELEVANCE"),
        ("nan", "ANSWER_MIN_RELEVANCE"),
        ("inf", "ANSWER_MIN_RELEVANCE"),
        ("not-a-number", "ANSWER_MIN_RELEVANCE"),
    ],
)
def test_invalid_answer_threshold_values_raise_clear_errors(
    value: str, message: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANSWER_MIN_RELEVANCE", value)

    with pytest.raises(ValueError, match=message):
        load_settings(env_file=tmp_path / "missing.env")


def test_answer_threshold_rejects_bool_and_nan_in_direct_settings() -> None:
    with pytest.raises(ValueError, match="ANSWER_MIN_RELEVANCE"):
        Settings(answer_min_relevance=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ANSWER_MIN_RELEVANCE"):
        Settings(answer_min_relevance=float("nan"))
