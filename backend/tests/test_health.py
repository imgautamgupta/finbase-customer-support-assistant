"""Tests for the health endpoint, CORS policy and exception handling."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import GENERIC_ERROR_DETAIL, create_app

FRONTEND_ORIGIN = "http://localhost:5555"


def test_health_returns_running_payload(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload == {
        "status": "ok",
        "service": Settings().app_name,
        "version": Settings().app_version,
        "environment": "test",
        "message": "FinBase backend is running.",
    }


def test_health_responds_with_json_content_type(client: TestClient) -> None:
    response = client.get("/health")

    assert response.headers["content-type"].startswith("application/json")


def test_cors_allows_configured_frontend_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": FRONTEND_ORIGIN})

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == FRONTEND_ORIGIN


def test_cors_preflight_allows_get_from_frontend_origin(client: TestClient) -> None:
    response = client.options(
        "/health",
        headers={
            "Origin": FRONTEND_ORIGIN,
            "Access-Control-Request-Method": "GET",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == FRONTEND_ORIGIN
    assert "GET" in response.headers["access-control-allow-methods"]


def test_cors_rejects_unconfigured_origin(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": "https://evil.example"})

    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_unknown_route_returns_json_404(client: TestClient) -> None:
    response = client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_openapi_documents_api_and_health_endpoint(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == Settings().app_name
    assert schema["info"]["description"]
    health_operation = schema["paths"]["/health"]["get"]
    assert health_operation["summary"] == "Check backend health"
    assert "200" in health_operation["responses"]


def test_unhandled_exception_returns_generic_json_500() -> None:
    app: FastAPI = create_app(Settings(environment="test"))

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("sensitive internal detail")

    with TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/boom")

    assert response.status_code == 500
    assert response.json() == {"detail": GENERIC_ERROR_DETAIL}
    assert "sensitive internal detail" not in response.text
