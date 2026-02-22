"""
/backtest — Async Backtesting Endpoint
========================================

Dispatches backtesting tasks via Celery for async execution.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException
from loguru import logger

from backend.api.schemas import (
    BacktestRequest,
    BacktestSubmitResponse,
    BacktestResultResponse,
)

router = APIRouter(prefix="/backtest", tags=["Backtesting"])

# In-memory store for demo (production uses DB)
_backtest_store: dict[str, dict] = {}


@router.post("", response_model=BacktestSubmitResponse)
async def submit_backtest(request: BacktestRequest) -> BacktestSubmitResponse:
    """
    Submit a backtesting job for async execution.

    The backtest runs in a Celery worker and results can be
    polled via GET /backtest/{backtest_id}.
    """
    backtest_id = uuid.uuid4()

    # Store the request
    _backtest_store[str(backtest_id)] = {
        "id": str(backtest_id),
        "ticker": request.ticker,
        "start_date": request.start_date,
        "end_date": request.end_date,
        "initial_capital": request.initial_capital,
        "strategy": request.strategy,
        "status": "pending",
        "results": None,
    }

    # In production, dispatch to Celery:
    # from backend.workers.tasks import run_backtest_task
    # task = run_backtest_task.delay(str(backtest_id), request.model_dump())
    # _backtest_store[str(backtest_id)]["celery_task_id"] = task.id

    logger.info(f"Backtest {backtest_id} submitted for {request.ticker}")

    return BacktestSubmitResponse(
        backtest_id=backtest_id,
        status="pending",
        message=f"Backtest submitted for {request.ticker} ({request.start_date} to {request.end_date})",
    )


@router.get("/{backtest_id}", response_model=BacktestResultResponse)
async def get_backtest_result(backtest_id: str) -> BacktestResultResponse:
    """
    Get the status/results of a backtest.

    Poll this endpoint to check if the async backtest has completed.
    """
    if backtest_id not in _backtest_store:
        raise HTTPException(status_code=404, detail="Backtest not found")

    bt = _backtest_store[backtest_id]

    return BacktestResultResponse(
        backtest_id=uuid.UUID(bt["id"]),
        status=bt["status"],
        ticker=bt["ticker"],
        results=bt.get("results"),
        equity_curve=bt.get("equity_curve"),
        metrics=bt.get("metrics"),
    )
