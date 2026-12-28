import pytest
from app.config import Settings


def test_embedding_local_files_only_default_false():
    s = Settings()
    assert s.embedding_local_files_only is False


def test_embedding_local_files_only_can_be_enabled():
    s = Settings(embedding_local_files_only=True)
    assert s.embedding_local_files_only is True


def test_production_rejects_debug_true():
    with pytest.raises(ValueError, match="APP_DEBUG must be false in production"):
        Settings(environment="production", debug=True, cors_origins=("https://app.example.com",))


def test_production_rejects_default_localhost_cors():
    with pytest.raises(ValueError, match="CORS_ORIGINS must be explicitly configured"):
        Settings(environment="production", debug=False)


def test_production_rejects_wildcard_cors():
    with pytest.raises(ValueError, match="must not use wildcard"):
        Settings(environment="production", debug=False, cors_origins=("*",))


def test_production_rejects_localhost_cors():
    with pytest.raises(ValueError, match="must not include localhost"):
        Settings(environment="production", debug=False, cors_origins=("http://localhost:5173",))


def test_production_rejects_placeholder_api_key():
    with pytest.raises(ValueError, match="must not be a placeholder"):
        Settings(environment="production", debug=False, cors_origins=("https://app.example.com",), llm_api_key="changeme")


def test_production_accepts_explicit_secure_settings():
    s = Settings(environment="production", debug=False, cors_origins=("https://app.example.com",), llm_provider="none")
    assert s.environment == "production"
    assert s.debug is False


def test_development_allows_localhost_defaults():
    s = Settings(environment="development", debug=True)
    assert "http://localhost:5555" in s.cors_origins
