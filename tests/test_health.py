"""Tests for GET /health endpoint."""

from fastapi.testclient import TestClient


def test_health_returns_ok_and_connected_db(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"
    assert payload["app_name"] == "RKitect AI"
    assert "timestamp" in payload
