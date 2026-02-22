"""
/predict — Real-Time Inference Endpoint
=========================================

Accepts ticker + horizon, runs ONNX inference,
returns predicted returns with confidence intervals.
Target latency: <100ms.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from loguru import logger

from backend.api.deps import get_inference_engine_dep
from backend.api.schemas import PredictRequest, PredictResponse, PredictionDetail
from backend.data.ohlcv import fetch_ohlcv
from backend.data.features import (
    FeatureConfig,
    compute_endogenous_features,
    get_endogenous_columns,
)

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post("", response_model=PredictResponse)
async def predict(
    request: PredictRequest,
    engine=Depends(get_inference_engine_dep),
) -> PredictResponse:
    """
    Generate real-time forecasts for a ticker.

    Fetches latest data, computes features, and runs ONNX inference.
    Returns multi-horizon predicted log-returns.
    """
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Ensure ONNX model is available.",
        )

    t0 = time.perf_counter()

    try:
        # Fetch recent OHLCV data (last ~200 trading days for feature computation)
        prices = fetch_ohlcv(request.ticker)

        # Compute endogenous features
        config = FeatureConfig()
        featured = compute_endogenous_features(prices, config)
        featured = featured.dropna()

        if len(featured) < 96:
            raise HTTPException(
                status_code=400,
                detail=f"Insufficient data for {request.ticker}: "
                       f"need 96+ rows, got {len(featured)}",
            )

        # Prepare model input (last seq_len rows)
        endo_cols = get_endogenous_columns(config)
        # Filter to columns that actually exist
        endo_cols = [c for c in endo_cols if c in featured.columns]

        # Use available endogenous features as input
        x_endo = featured[endo_cols].iloc[-96:].values.astype(np.float32)
        x_endo = x_endo[np.newaxis, ...]  # [1, 96, n_endo]

        # Create zero exogenous input if no macro data available
        # (In production, this would be filled with macro features)
        n_exo = 6  # Default exogenous features count
        x_exo = np.zeros((1, 96, n_exo), dtype=np.float32)

        # Run inference
        forecast = engine.predict(x_endo, x_exo)  # [1, pred_len, n_targets]

        latency_ms = (time.perf_counter() - t0) * 1000

        # Build response
        predictions = []
        for day in range(min(request.horizon, forecast.shape[1])):
            pred_return = float(forecast[0, day, 0])
            predictions.append(PredictionDetail(
                day=day + 1,
                predicted_return=pred_return,
                confidence_upper=pred_return + 0.01,  # Placeholder: ±1% band
                confidence_lower=pred_return - 0.01,
            ))

        return PredictResponse(
            ticker=request.ticker,
            prediction_date=datetime.now(timezone.utc),
            horizon=request.horizon,
            predictions=predictions,
            model_version="latest",
            feature_version=config.version_hash(),
            inference_latency_ms=round(latency_ms, 2),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed for {request.ticker}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
