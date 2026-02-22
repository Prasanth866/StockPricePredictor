/**
 * TiMeXer-Quant — Main Application
 *
 * Premium quantitative forecasting dashboard with dark theme,
 * glassmorphism design, and live data visualization.
 */

import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import PriceChart from './components/PriceChart';
import MetricsDashboard from './components/MetricsDashboard';
import BacktestPanel from './components/BacktestPanel';
import PredictionHistory from './components/PredictionHistory';
import { fetchHealth, type HealthResponse } from './api/client';

// Generate demo chart data
function generateDemoData() {
    const data = [];
    let price = 450;
    const startDate = new Date('2023-01-01');

    for (let i = 0; i < 252; i++) {
        const date = new Date(startDate);
        date.setDate(date.getDate() + i);
        if (date.getDay() === 0 || date.getDay() === 6) continue;

        price *= 1 + (Math.random() - 0.48) * 0.015;
        data.push({
            time: date.toISOString().split('T')[0],
            value: Math.round(price * 100) / 100,
        });
    }
    return data;
}

function generateForecastData(lastPrice: number, lastDate: string) {
    const forecast = [];
    let price = lastPrice;
    const start = new Date(lastDate);

    for (let i = 1; i <= 5; i++) {
        const date = new Date(start);
        date.setDate(date.getDate() + i);
        while (date.getDay() === 0 || date.getDay() === 6) {
            date.setDate(date.getDate() + 1);
        }
        price *= 1 + (Math.random() - 0.45) * 0.008;
        forecast.push({
            time: date.toISOString().split('T')[0],
            value: Math.round(price * 100) / 100,
            upper: Math.round((price * 1.01) * 100) / 100,
            lower: Math.round((price * 0.99) * 100) / 100,
        });
    }
    return forecast;
}

const historicalData = generateDemoData();
const lastPoint = historicalData[historicalData.length - 1];
const forecastData = generateForecastData(lastPoint.value, lastPoint.time);

export default function App() {
    const [ticker, setTicker] = useState('SPY');
    const [activeTab, setActiveTab] = useState<'overview' | 'backtest'>('overview');

    const healthQuery = useQuery({
        queryKey: ['health'],
        queryFn: fetchHealth,
        retry: false,
        staleTime: 10_000,
    });

    const isBackendOnline = healthQuery.data?.status === 'healthy';

    return (
        <div className="min-h-screen bg-surface-950">
            {/* ═══ Header ═══ */}
            <header className="sticky top-0 z-50 glass-card border-b border-surface-700/50">
                <div className="max-w-7xl mx-auto px-4 py-3 flex items-center justify-between">
                    <div className="flex items-center gap-3">
                        <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-brand-500 to-brand-700 flex items-center justify-center shadow-lg shadow-brand-500/20">
                            <span className="text-white font-bold text-sm">TX</span>
                        </div>
                        <div>
                            <h1 className="text-lg font-bold tracking-tight">
                                <span className="glow-text">TiMeXer</span>
                                <span className="text-gray-400 font-normal ml-1">Quant</span>
                            </h1>
                        </div>
                    </div>

                    <div className="flex items-center gap-4">
                        {/* Ticker Select */}
                        <div className="flex items-center gap-2">
                            <input
                                id="ticker-input"
                                type="text"
                                value={ticker}
                                onChange={(e) => setTicker(e.target.value.toUpperCase())}
                                className="w-24 px-3 py-1.5 bg-surface-800 border border-surface-700 rounded-lg
                           text-sm text-white font-mono text-center focus:outline-none focus:border-brand-500
                           transition-all"
                                placeholder="SPY"
                            />
                        </div>

                        {/* Status */}
                        <div className="flex items-center gap-2">
                            <span className={`w-2 h-2 rounded-full ${isBackendOnline ? 'bg-gain animate-pulse-slow' : 'bg-loss'}`} />
                            <span className="text-xs text-gray-400">
                                {isBackendOnline ? 'API Online' : 'API Offline'}
                            </span>
                        </div>
                    </div>
                </div>

                {/* Tab Navigation */}
                <div className="max-w-7xl mx-auto px-4 flex gap-1 -mb-px">
                    {(['overview', 'backtest'] as const).map((tab) => (
                        <button
                            key={tab}
                            onClick={() => setActiveTab(tab)}
                            className={`px-4 py-2 text-sm font-medium rounded-t-lg transition-all ${activeTab === tab
                                    ? 'bg-surface-800 text-brand-400 border-b-2 border-brand-500'
                                    : 'text-gray-400 hover:text-gray-200 hover:bg-surface-800/50'
                                }`}
                        >
                            {tab === 'overview' ? '📊 Overview' : '⚡ Backtest'}
                        </button>
                    ))}
                </div>
            </header>

            {/* ═══ Main Content ═══ */}
            <main className="max-w-7xl mx-auto px-4 py-6 space-y-6">
                {activeTab === 'overview' && (
                    <>
                        {/* Stats Bar */}
                        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                            {[
                                { label: 'Ticker', value: ticker, color: 'text-brand-400' },
                                { label: 'Last Close', value: `$${lastPoint.value}`, color: 'text-white' },
                                { label: 'Forecast', value: `$${forecastData[4].value}`, color: forecastData[4].value > lastPoint.value ? 'text-gain' : 'text-loss' },
                                { label: 'Latency', value: '<100ms', color: 'text-brand-400' },
                                { label: 'Model', value: 'TimeXer v1', color: 'text-gray-400' },
                            ].map((stat) => (
                                <div key={stat.label} className="glass-card-hover p-3 text-center">
                                    <p className="stat-label">{stat.label}</p>
                                    <p className={`text-lg font-semibold font-mono ${stat.color}`}>{stat.value}</p>
                                </div>
                            ))}
                        </div>

                        {/* Price Chart */}
                        <PriceChart
                            historicalData={historicalData}
                            forecastData={forecastData}
                            title={`${ticker} — 1Y Historical + 5D Forecast`}
                            height={420}
                        />

                        {/* Metrics + History */}
                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                            <MetricsDashboard ticker={ticker} />
                            <PredictionHistory ticker={ticker} />
                        </div>
                    </>
                )}

                {activeTab === 'backtest' && <BacktestPanel />}
            </main>

            {/* ═══ Footer ═══ */}
            <footer className="border-t border-surface-700/30 mt-12">
                <div className="max-w-7xl mx-auto px-4 py-4 flex items-center justify-between text-xs text-gray-500">
                    <p>TiMeXer-Quant © 2024 — Powered by TimeXer (NeurIPS 2024)</p>
                    <p className="font-mono">v0.1.0 · PyTorch + ONNX + FastAPI</p>
                </div>
            </footer>
        </div>
    );
}
