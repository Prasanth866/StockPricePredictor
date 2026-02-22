"""
Pydantic v2 API Schemas
========================

JSON-schema validated request/response models for all API endpoints.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


# ════════════════════════════════════════════════════════════════════════
# Prediction Schemas
# ════════════════════════════════════════════════════════════════════════

class PredictRequest(BaseModel):
    """Request body for /predict endpoint."""
    ticker: str = Field(default="SPY", description="Stock ticker symbol", examples=["SPY", "AAPL"])
    horizon: int = Field(default=5, ge=1, le=30, description="Forecast horizon in days")


class PredictionDetail(BaseModel):
    """Single prediction for one horizon step."""
    day: int = Field(description="Days ahead (1-indexed)")
    predicted_return: float = Field(description="Predicted log-return")
    confidence_upper: Optional[float] = Field(default=None, description="Upper confidence bound")
    confidence_lower: Optional[float] = Field(default=None, description="Lower confidence bound")


class PredictResponse(BaseModel):
    """Response from /predict endpoint."""
    ticker: str
    prediction_date: datetime
    horizon: int
    predictions: list[PredictionDetail]
    model_version: str
    feature_version: str
    inference_latency_ms: float


# ════════════════════════════════════════════════════════════════════════
# Backtest Schemas
# ════════════════════════════════════════════════════════════════════════

class BacktestRequest(BaseModel):
    """Request body for /backtest endpoint."""
    ticker: str = Field(default="SPY", examples=["SPY"])
    start_date: str = Field(description="Start date YYYY-MM-DD", examples=["2020-01-01"])
    end_date: str = Field(description="End date YYYY-MM-DD", examples=["2024-01-01"])
    initial_capital: float = Field(default=100000.0, gt=0)
    strategy: str = Field(default="sign_based", description="Strategy type")


class BacktestStatusResponse(BaseModel):
    """Response for backtest status check."""
    backtest_id: uuid.UUID
    status: str
    ticker: str
    start_date: str
    end_date: str
    created_at: datetime
    completed_at: Optional[datetime] = None


class BacktestResultResponse(BaseModel):
    """Full backtest results."""
    backtest_id: uuid.UUID
    status: str
    ticker: str
    results: Optional[dict] = None
    equity_curve: Optional[list[dict]] = None
    metrics: Optional[dict] = None


class BacktestSubmitResponse(BaseModel):
    """Response for backtest submission."""
    backtest_id: uuid.UUID
    status: str = "pending"
    message: str = "Backtest submitted successfully"


# ════════════════════════════════════════════════════════════════════════
# Metrics Schemas
# ════════════════════════════════════════════════════════════════════════

class MetricEntry(BaseModel):
    """Single metric entry."""
    metric_name: str
    metric_value: float
    horizon: Optional[int] = None
    computed_at: Optional[datetime] = None


class MetricsResponse(BaseModel):
    """Response from /metrics endpoint."""
    model_version: Optional[str] = None
    ticker: Optional[str] = None
    metrics: list[MetricEntry]


# ════════════════════════════════════════════════════════════════════════
# Model Info Schemas
# ════════════════════════════════════════════════════════════════════════

class ModelInfoResponse(BaseModel):
    """Model metadata information."""
    model_hash: str
    feature_version: str
    training_window: Optional[str] = None
    val_loss: float
    created_at: datetime
    parameters_count: Optional[int] = None


# ════════════════════════════════════════════════════════════════════════
# Prediction History
# ════════════════════════════════════════════════════════════════════════

class PredictionHistoryEntry(BaseModel):
    """Single entry in prediction history."""
    prediction_date: datetime
    horizon: int
    predicted_return: float
    actual_return: Optional[float] = None
    direction_correct: Optional[bool] = None


class PredictionHistoryResponse(BaseModel):
    """Prediction history for an asset."""
    ticker: str
    predictions: list[PredictionHistoryEntry]
    total_predictions: int
    directional_accuracy: Optional[float] = None


# ════════════════════════════════════════════════════════════════════════
# Health
# ════════════════════════════════════════════════════════════════════════

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "0.1.0"
    model_loaded: bool = False
    database_connected: bool = False
