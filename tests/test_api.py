"""End-to-end tests for the FastAPI prediction service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from applied_ai.app import app


def test_health_and_predict():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        response = client.post(
            "/predict",
            json={
                "sepal_length_cm": 5.1,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2,
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["species"] == "setosa"
        assert body["predicted_class"] == 0
        assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6


def test_predict_rejects_invalid_input():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={
                "sepal_length_cm": -1.0,
                "sepal_width_cm": 3.5,
                "petal_length_cm": 1.4,
                "petal_width_cm": 0.2,
            },
        )
        assert response.status_code == 422
