"""
CRUD Operations
================

Async CRUD functions for all database entities.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.db.models import (
    Backtest,
    EvaluationMetric,
    FeatureVersion,
    ModelMetadata,
    Prediction,
)


# ── Predictions ───────────────────────────────────────────────────────

async def create_prediction(
    db: AsyncSession,
    ticker: str,
    prediction_date: datetime,
    horizon: int,
    predicted_return: float,
    model_id: uuid.UUID,
    feature_version: str,
    confidence_upper: Optional[float] = None,
    confidence_lower: Optional[float] = None,
) -> Prediction:
    """Create a new prediction record."""
    pred = Prediction(
        ticker=ticker,
        prediction_date=prediction_date,
        horizon=horizon,
        predicted_return=predicted_return,
        model_id=model_id,
        feature_version=feature_version,
        confidence_upper=confidence_upper,
        confidence_lower=confidence_lower,
    )
    db.add(pred)
    await db.flush()
    return pred


async def get_predictions_by_ticker(
    db: AsyncSession,
    ticker: str,
    limit: int = 100,
) -> Sequence[Prediction]:
    """Get recent predictions for a ticker."""
    stmt = (
        select(Prediction)
        .where(Prediction.ticker == ticker)
        .order_by(Prediction.prediction_date.desc())
        .limit(limit)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


async def update_prediction_actual(
    db: AsyncSession,
    prediction_id: uuid.UUID,
    actual_return: float,
) -> Optional[Prediction]:
    """Update a prediction with the actual return."""
    stmt = select(Prediction).where(Prediction.id == prediction_id)
    result = await db.execute(stmt)
    pred = result.scalar_one_or_none()
    if pred:
        pred.actual_return = actual_return
        await db.flush()
    return pred


# ── Backtests ─────────────────────────────────────────────────────────

async def create_backtest(
    db: AsyncSession,
    ticker: str,
    start_date: datetime,
    end_date: datetime,
    strategy_params: Optional[dict] = None,
    model_id: Optional[uuid.UUID] = None,
) -> Backtest:
    """Create a new backtest record."""
    bt = Backtest(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        strategy_params=strategy_params,
        model_id=model_id,
        status="pending",
    )
    db.add(bt)
    await db.flush()
    return bt


async def get_backtest(
    db: AsyncSession,
    backtest_id: uuid.UUID,
) -> Optional[Backtest]:
    """Get a backtest by ID."""
    stmt = select(Backtest).where(Backtest.id == backtest_id)
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def update_backtest_status(
    db: AsyncSession,
    backtest_id: uuid.UUID,
    status: str,
    results: Optional[dict] = None,
    equity_curve: Optional[dict] = None,
    celery_task_id: Optional[str] = None,
) -> Optional[Backtest]:
    """Update backtest status and results."""
    bt = await get_backtest(db, backtest_id)
    if bt:
        bt.status = status
        if results:
            bt.results = results
        if equity_curve:
            bt.equity_curve = equity_curve
        if celery_task_id:
            bt.celery_task_id = celery_task_id
        if status in ("completed", "failed"):
            bt.completed_at = datetime.utcnow()
        await db.flush()
    return bt


# ── Model Metadata ───────────────────────────────────────────────────

async def create_model_metadata(
    db: AsyncSession,
    model_hash: str,
    feature_version_hash: str,
    training_window_start: datetime,
    training_window_end: datetime,
    val_loss: float,
    hyperparameters: Optional[dict] = None,
    checkpoint_path: Optional[str] = None,
    random_seed: int = 42,
) -> ModelMetadata:
    """Register a new trained model."""
    meta = ModelMetadata(
        model_hash=model_hash,
        feature_version_hash=feature_version_hash,
        training_window_start=training_window_start,
        training_window_end=training_window_end,
        val_loss=val_loss,
        hyperparameters=hyperparameters,
        checkpoint_path=checkpoint_path,
        random_seed=random_seed,
    )
    db.add(meta)
    await db.flush()
    return meta


async def get_latest_model(db: AsyncSession) -> Optional[ModelMetadata]:
    """Get the most recently trained model."""
    stmt = (
        select(ModelMetadata)
        .order_by(ModelMetadata.created_at.desc())
        .limit(1)
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


# ── Evaluation Metrics ───────────────────────────────────────────────

async def create_evaluation_metric(
    db: AsyncSession,
    model_id: uuid.UUID,
    ticker: str,
    metric_name: str,
    metric_value: float,
    horizon: Optional[int] = None,
) -> EvaluationMetric:
    """Store an evaluation metric."""
    metric = EvaluationMetric(
        model_id=model_id,
        ticker=ticker,
        metric_name=metric_name,
        metric_value=metric_value,
        horizon=horizon,
    )
    db.add(metric)
    await db.flush()
    return metric


async def get_metrics_by_model(
    db: AsyncSession,
    model_id: uuid.UUID,
) -> Sequence[EvaluationMetric]:
    """Get all metrics for a model."""
    stmt = (
        select(EvaluationMetric)
        .where(EvaluationMetric.model_id == model_id)
    )
    result = await db.execute(stmt)
    return result.scalars().all()


async def get_metrics_by_ticker(
    db: AsyncSession,
    ticker: str,
) -> Sequence[EvaluationMetric]:
    """Get all metrics for a ticker."""
    stmt = (
        select(EvaluationMetric)
        .where(EvaluationMetric.ticker == ticker)
        .order_by(EvaluationMetric.computed_at.desc())
    )
    result = await db.execute(stmt)
    return result.scalars().all()


# ── Feature Versions ─────────────────────────────────────────────────

async def create_feature_version(
    db: AsyncSession,
    version_hash: str,
    config_json: dict,
    description: Optional[str] = None,
) -> FeatureVersion:
    """Register a new feature version."""
    fv = FeatureVersion(
        version_hash=version_hash,
        config_json=config_json,
        description=description,
    )
    db.add(fv)
    await db.flush()
    return fv
