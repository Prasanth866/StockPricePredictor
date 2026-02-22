"""
TiMeXer-Quant — FastAPI Application
======================================

Production-grade quantitative forecasting API.

Endpoints:
  POST /predict     — Real-time inference
  POST /backtest    — Async backtesting
  GET  /backtest/{id} — Backtest results
  GET  /metrics     — Model evaluation metrics
  GET  /metrics/{t} — Per-ticker metrics
  GET  /health      — Health check
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.api.routes import predict, backtest, metrics
from backend.api.schemas import HealthResponse
from backend.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: startup and shutdown logic."""
    settings = get_settings()

    # ── Startup ──────────────────────────────────────────────────────
    logger.info("Starting TiMeXer-Quant API...")

    # Load ONNX model if available
    model_path = Path(settings.model_path)
    if model_path.exists():
        from backend.model.inference import OnnxInferenceEngine
        from backend.api.deps import set_inference_engine

        engine = OnnxInferenceEngine(model_path)
        engine.warmup()
        set_inference_engine(engine)
        logger.info(f"ONNX model loaded from {model_path}")
    else:
        logger.warning(f"ONNX model not found at {model_path}. /predict will return 503.")

    # Create data cache directory
    Path(settings.data_cache_dir).mkdir(parents=True, exist_ok=True)

    logger.info("TiMeXer-Quant API started successfully")

    yield

    # ── Shutdown ─────────────────────────────────────────────────────
    logger.info("Shutting down TiMeXer-Quant API...")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="TiMeXer-Quant API",
        description=(
            "Production-grade quantitative forecasting platform using "
            "TimeXer (NeurIPS 2024) time-series mixer model."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS ─────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Routes ───────────────────────────────────────────────────────
    app.include_router(predict.router, prefix="/api/v1")
    app.include_router(backtest.router, prefix="/api/v1")
    app.include_router(metrics.router, prefix="/api/v1")

    # ── Health ───────────────────────────────────────────────────────
    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        from backend.api.deps import get_inference_engine_dep
        engine = get_inference_engine_dep()
        return HealthResponse(
            status="healthy",
            version="0.1.0",
            model_loaded=engine is not None,
        )

    return app


# Create the app instance for uvicorn
app = create_app()
