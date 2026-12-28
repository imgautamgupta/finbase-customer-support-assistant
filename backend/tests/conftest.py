"""Shared pytest fixtures for the FinBase backend test suite."""

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

TEST_CORS_ORIGIN = "http://localhost:5555"


@pytest.fixture()
def settings() -> Settings:
    """Isolated settings that do not depend on the developer's local .env file."""

    return Settings(environment="test", cors_origins=(TEST_CORS_ORIGIN,))


@pytest.fixture()
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture()
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client
