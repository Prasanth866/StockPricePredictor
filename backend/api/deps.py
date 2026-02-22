"""
FastAPI Dependency Injection
==============================

Shared dependencies for API endpoints.
"""

from __future__ import annotations

from typing import Optional

from backend.config import get_settings, Settings
from backend.model.inference import OnnxInferenceEngine


# ── Settings dependency ──────────────────────────────────────────────

def get_app_settings() -> Settings:
    """Return application settings."""
    return get_settings()


# ── Inference engine (loaded on startup) ─────────────────────────────

_inference_engine: Optional[OnnxInferenceEngine] = None


def set_inference_engine(engine: OnnxInferenceEngine) -> None:
    """Set the inference engine (called during app startup)."""
    global _inference_engine
    _inference_engine = engine


def get_inference_engine_dep() -> Optional[OnnxInferenceEngine]:
    """Get the inference engine for dependency injection."""
    return _inference_engine
