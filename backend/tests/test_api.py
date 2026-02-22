"""
API Integration Tests
======================
"""

import pytest
from httpx import AsyncClient, ASGITransport

from backend.main import app


@pytest.fixture
async def client():
    """Async test client."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestHealthEndpoint:
    """Tests for /health endpoint."""

    @pytest.mark.asyncio
    async def test_health_check(self, client):
        """Health endpoint should return 200."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data


class TestMetricsEndpoint:
    """Tests for /metrics endpoints."""

    @pytest.mark.asyncio
    async def test_get_metrics(self, client):
        """Should return model metrics."""
        response = await client.get("/api/v1/metrics")
        assert response.status_code == 200
        data = response.json()
        assert "metrics" in data
        assert len(data["metrics"]) > 0

    @pytest.mark.asyncio
    async def test_get_ticker_metrics(self, client):
        """Should return per-ticker metrics."""
        response = await client.get("/api/v1/metrics/SPY")
        assert response.status_code == 200
        data = response.json()
        assert data["ticker"] == "SPY"
        assert len(data["metrics"]) > 0


class TestBacktestEndpoint:
    """Tests for /backtest endpoints."""

    @pytest.mark.asyncio
    async def test_submit_backtest(self, client):
        """Should accept backtest submission."""
        response = await client.post(
            "/api/v1/backtest",
            json={
                "ticker": "SPY",
                "start_date": "2020-01-01",
                "end_date": "2024-01-01",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "pending"
        assert "backtest_id" in data

    @pytest.mark.asyncio
    async def test_get_backtest_not_found(self, client):
        """Should return 404 for unknown backtest."""
        response = await client.get("/api/v1/backtest/nonexistent-id")
        assert response.status_code == 404


class TestPredictEndpoint:
    """Tests for /predict endpoint."""

    @pytest.mark.asyncio
    async def test_predict_no_model(self, client):
        """Should return 503 when no model is loaded."""
        response = await client.post(
            "/api/v1/predict",
            json={"ticker": "SPY", "horizon": 5},
        )
        # Expected 503 since no ONNX model is loaded in tests
        assert response.status_code == 503
