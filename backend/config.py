"""Backend configuration using Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables / .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── FRED API ──────────────────────────────────────────────────────
    fred_api_key: str = "your_fred_api_key_here"

    # ── Database ──────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://timexer:timexer@localhost:5432/timexer_quant"
    database_url_sync: str = "postgresql://timexer:timexer@localhost:5432/timexer_quant"

    # ── Redis / Celery ────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ── API ───────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_debug: bool = False
    cors_origins: List[str] = ["http://localhost:5173", "http://localhost:3000"]

    # ── Model ─────────────────────────────────────────────────────────
    model_path: str = "artifacts/models/timexer_quantized.onnx"
    default_ticker: str = "SPY"
    default_horizon: int = 5

    # ── Data ──────────────────────────────────────────────────────────
    data_cache_dir: str = "artifacts/data_cache"

    # ── TimeXer Hyperparameters ───────────────────────────────────────
    seq_len: int = 96
    pred_len: int = 5
    patch_len: int = 16
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 2
    d_ff: int = 2048
    dropout: float = 0.1
    activation: str = "gelu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()
