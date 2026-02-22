"""
SQLAlchemy 2.0 ORM Models
===========================

Defines all database entities for the TiMeXer-Quant system:
  - Prediction: individual forecasts
  - Backtest: backtesting runs
  - ModelMetadata: trained model versions
  - FeatureVersion: feature pipeline versions
  - EvaluationMetric: model evaluation results
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


class ModelMetadata(Base):
    """Trained model version metadata for reproducibility."""
    __tablename__ = "model_metadata"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
    )
    model_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    feature_version_hash: Mapped[str] = mapped_column(String(64))
    training_window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    training_window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    val_loss: Mapped[float] = mapped_column(Float)
    hyperparameters: Mapped[dict] = mapped_column(JSON, nullable=True)
    checkpoint_path: Mapped[str] = mapped_column(String(512), nullable=True)
    onnx_path: Mapped[str] = mapped_column(String(512), nullable=True)
    random_seed: Mapped[int] = mapped_column(Integer, default=42)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
    )

    # Relationships
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="model")
    metrics: Mapped[list["EvaluationMetric"]] = relationship(back_populates="model")


class Prediction(Base):
    """Individual forecast prediction."""
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
    )
    ticker: Mapped[str] = mapped_column(String(10), index=True)
    prediction_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True,
    )
    horizon: Mapped[int] = mapped_column(Integer)
    predicted_return: Mapped[float] = mapped_column(Float)
    confidence_upper: Mapped[float] = mapped_column(Float, nullable=True)
    confidence_lower: Mapped[float] = mapped_column(Float, nullable=True)
    actual_return: Mapped[float] = mapped_column(Float, nullable=True)
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("model_metadata.id"),
    )
    feature_version: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
    )

    # Relationships
    model: Mapped["ModelMetadata"] = relationship(back_populates="predictions")


class Backtest(Base):
    """Backtesting run."""
    __tablename__ = "backtests"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
    )
    ticker: Mapped[str] = mapped_column(String(10), index=True)
    start_date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_date: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    strategy_params: Mapped[dict] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(
        Enum("pending", "running", "completed", "failed", name="backtest_status"),
        default="pending",
    )
    celery_task_id: Mapped[str] = mapped_column(String(255), nullable=True)
    results: Mapped[dict] = mapped_column(JSON, nullable=True)
    equity_curve: Mapped[dict] = mapped_column(JSON, nullable=True)
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("model_metadata.id"), nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
    )
    completed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )


class FeatureVersion(Base):
    """Feature pipeline version tracking."""
    __tablename__ = "feature_versions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
    )
    version_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    config_json: Mapped[dict] = mapped_column(JSON)
    description: Mapped[str] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
    )


class EvaluationMetric(Base):
    """Model evaluation results."""
    __tablename__ = "evaluation_metrics"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4,
    )
    model_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("model_metadata.id"),
    )
    ticker: Mapped[str] = mapped_column(String(10), index=True)
    metric_name: Mapped[str] = mapped_column(String(50), index=True)
    metric_value: Mapped[float] = mapped_column(Float)
    horizon: Mapped[int] = mapped_column(Integer, nullable=True)
    evaluation_period_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    evaluation_period_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    computed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
    )

    # Relationships
    model: Mapped["ModelMetadata"] = relationship(back_populates="metrics")
