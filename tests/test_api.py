"""
tests/test_api.py
Basic sanity tests for the FastAPI endpoints.
Run with: pytest tests/
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_forecast_valid_store():
    resp = client.post("/forecast", json={"store_id": 1, "days": 7})
    assert resp.status_code in (200, 404)  # 404 acceptable if store 1 absent from sample data
    if resp.status_code == 200:
        data = resp.json()
        assert len(data["forecast"]) == 7
