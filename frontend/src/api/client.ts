/**
 * TiMeXer-Quant API Client
 *
 * Type-safe API bindings for the FastAPI backend.
 */

const API_BASE = '/api/v1';

// ── Types ────────────────────────────────────────────────────────────

export interface PredictionDetail {
    day: number;
    predicted_return: number;
    confidence_upper: number | null;
    confidence_lower: number | null;
}

export interface PredictResponse {
    ticker: string;
    prediction_date: string;
    horizon: number;
    predictions: PredictionDetail[];
    model_version: string;
    feature_version: string;
    inference_latency_ms: number;
}

export interface BacktestSubmitResponse {
    backtest_id: string;
    status: string;
    message: string;
}

export interface BacktestResult {
    backtest_id: string;
    status: string;
    ticker: string;
    results: Record<string, unknown> | null;
    equity_curve: Array<Record<string, unknown>> | null;
    metrics: Record<string, number> | null;
}

export interface MetricEntry {
    metric_name: string;
    metric_value: number;
    horizon: number | null;
}

export interface MetricsResponse {
    model_version: string | null;
    ticker: string | null;
    metrics: MetricEntry[];
}

export interface HealthResponse {
    status: string;
    version: string;
    model_loaded: boolean;
}

// ── API Functions ────────────────────────────────────────────────────

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${API_BASE}${path}`, {
        headers: { 'Content-Type': 'application/json' },
        ...init,
    });
    if (!res.ok) {
        const text = await res.text();
        throw new Error(`API error ${res.status}: ${text}`);
    }
    return res.json();
}

export async function fetchHealth(): Promise<HealthResponse> {
    const res = await fetch('/health');
    return res.json();
}

export async function fetchPrediction(
    ticker: string,
    horizon: number = 5
): Promise<PredictResponse> {
    return apiFetch('/predict', {
        method: 'POST',
        body: JSON.stringify({ ticker, horizon }),
    });
}

export async function submitBacktest(
    ticker: string,
    startDate: string,
    endDate: string,
    initialCapital: number = 100000
): Promise<BacktestSubmitResponse> {
    return apiFetch('/backtest', {
        method: 'POST',
        body: JSON.stringify({
            ticker,
            start_date: startDate,
            end_date: endDate,
            initial_capital: initialCapital,
        }),
    });
}

export async function fetchBacktestResult(
    backtestId: string
): Promise<BacktestResult> {
    return apiFetch(`/backtest/${backtestId}`);
}

export async function fetchMetrics(
    ticker?: string
): Promise<MetricsResponse> {
    const path = ticker ? `/metrics/${ticker}` : '/metrics';
    return apiFetch(path);
}
