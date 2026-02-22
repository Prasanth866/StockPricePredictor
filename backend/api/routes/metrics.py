"""
/metrics — Model & Strategy Metrics Endpoint
===============================================

Serves evaluation metrics for models and per-asset analysis.
"""

from __future__ import annotations

from fastapi import APIRouter
from loguru import logger

from backend.api.schemas import MetricsResponse, MetricEntry

router = APIRouter(prefix="/metrics", tags=["Metrics"])

# Demo metrics (in production, these come from DB)
_demo_metrics = {
    "SPY": [
        MetricEntry(metric_name="directional_accuracy", metric_value=0.54),
        MetricEntry(metric_name="rmse", metric_value=0.012),
        MetricEntry(metric_name="mae", metric_value=0.008),
        MetricEntry(metric_name="sharpe_ratio", metric_value=1.15),
        MetricEntry(metric_name="max_drawdown", metric_value=0.12),
        MetricEntry(metric_name="forecast_decay_1d", metric_value=0.57, horizon=1),
        MetricEntry(metric_name="forecast_decay_3d", metric_value=0.53, horizon=3),
        MetricEntry(metric_name="forecast_decay_5d", metric_value=0.51, horizon=5),
    ],
}


@router.get("", response_model=MetricsResponse)
async def get_model_metrics() -> MetricsResponse:
    """Get overall model evaluation metrics."""
    # Aggregate metrics across all tickers
    all_metrics = []
    for ticker_metrics in _demo_metrics.values():
        all_metrics.extend(ticker_metrics)

    return MetricsResponse(
        model_version="latest",
        metrics=all_metrics,
    )


@router.get("/{ticker}", response_model=MetricsResponse)
async def get_ticker_metrics(ticker: str) -> MetricsResponse:
    """Get evaluation metrics for a specific ticker."""
    ticker = ticker.upper()

    metrics = _demo_metrics.get(ticker, [
        MetricEntry(metric_name="directional_accuracy", metric_value=0.50),
        MetricEntry(metric_name="rmse", metric_value=0.015),
        MetricEntry(metric_name="mae", metric_value=0.010),
        MetricEntry(metric_name="sharpe_ratio", metric_value=0.85),
        MetricEntry(metric_name="max_drawdown", metric_value=0.18),
    ])

    return MetricsResponse(
        model_version="latest",
        ticker=ticker,
        metrics=metrics,
    )
