import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
from app.main import app

client = TestClient(app)


def mock_analyze(text, model="distilbert"):
    return {
        "text": text,
        "sentiment": "positive",
        "confidence": 0.99,
        "scores": {"positive": 0.99, "neutral": 0.005, "negative": 0.005},
        "processing_time_ms": 10.0,
        "model": model,
    }


@patch("app.routes.analyze.analyze_text", side_effect=mock_analyze)
def test_analyze_single(mock):
    response = client.post("/api/analyze/", json={"text": "Great product!"})
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] == "positive"
    assert data["confidence"] > 0.9


@patch("app.routes.analyze.analyze_text", side_effect=mock_analyze)
def test_analyze_batch(mock):
    response = client.post("/api/analyze/batch", json={"texts": ["Good", "Bad", "Okay"]})
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 3
    assert len(data["results"]) == 3


def test_health():
    response = client.get("/health")
    assert response.status_code == 200


def test_list_models():
    response = client.get("/api/models/")
    assert response.status_code == 200
    assert "models" in response.json()
