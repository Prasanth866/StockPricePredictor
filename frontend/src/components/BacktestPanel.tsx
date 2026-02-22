/**
 * Backtest Panel Component
 *
 * Trigger backtests and display equity curve results.
 */

import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { submitBacktest, type BacktestSubmitResponse } from '../api/client';

export default function BacktestPanel() {
    const [ticker, setTicker] = useState('SPY');
    const [startDate, setStartDate] = useState('2020-01-01');
    const [endDate, setEndDate] = useState('2024-01-01');
    const [capital, setCapital] = useState(100000);

    const mutation = useMutation({
        mutationFn: () => submitBacktest(ticker, startDate, endDate, capital),
        onSuccess: (data: BacktestSubmitResponse) => {
            console.log('Backtest submitted:', data);
        },
    });

    return (
        <div className="glass-card p-6 animate-fade-in">
            <h3 className="section-header mb-4">
                <svg className="w-5 h-5 text-brand-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 7h8m0 0v8m0-8l-8 8-4-4-6 6" />
                </svg>
                Backtest Engine
            </h3>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
                <div>
                    <label className="stat-label block mb-1.5">Ticker</label>
                    <input
                        id="backtest-ticker"
                        type="text"
                        value={ticker}
                        onChange={(e) => setTicker(e.target.value.toUpperCase())}
                        className="input-field"
                        placeholder="SPY"
                    />
                </div>
                <div>
                    <label className="stat-label block mb-1.5">Start Date</label>
                    <input
                        id="backtest-start-date"
                        type="date"
                        value={startDate}
                        onChange={(e) => setStartDate(e.target.value)}
                        className="input-field"
                    />
                </div>
                <div>
                    <label className="stat-label block mb-1.5">End Date</label>
                    <input
                        id="backtest-end-date"
                        type="date"
                        value={endDate}
                        onChange={(e) => setEndDate(e.target.value)}
                        className="input-field"
                    />
                </div>
                <div>
                    <label className="stat-label block mb-1.5">Capital ($)</label>
                    <input
                        id="backtest-capital"
                        type="number"
                        value={capital}
                        onChange={(e) => setCapital(Number(e.target.value))}
                        className="input-field"
                    />
                </div>
            </div>

            <button
                id="run-backtest-btn"
                onClick={() => mutation.mutate()}
                disabled={mutation.isPending}
                className="btn-primary w-full md:w-auto"
            >
                {mutation.isPending ? (
                    <span className="flex items-center gap-2">
                        <svg className="animate-spin w-4 h-4" viewBox="0 0 24 24">
                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                        </svg>
                        Running...
                    </span>
                ) : (
                    '▶ Run Backtest'
                )}
            </button>

            {mutation.isSuccess && (
                <div className="mt-4 p-4 rounded-lg bg-gain/10 border border-gain/20 animate-slide-up">
                    <p className="text-gain font-medium">
                        ✓ Backtest submitted — ID: <span className="font-mono text-sm">{mutation.data.backtest_id}</span>
                    </p>
                    <p className="text-gray-400 text-sm mt-1">{mutation.data.message}</p>
                </div>
            )}

            {mutation.isError && (
                <div className="mt-4 p-4 rounded-lg bg-loss/10 border border-loss/20 animate-slide-up">
                    <p className="text-loss font-medium">
                        ✗ Error: {(mutation.error as Error).message}
                    </p>
                </div>
            )}

            {/* Equity Curve Placeholder */}
            <div className="mt-6 h-48 rounded-lg bg-surface-800/50 border border-surface-700/30 flex items-center justify-center">
                <p className="text-gray-500 text-sm">
                    Equity curve will appear here after backtest completes
                </p>
            </div>
        </div>
    );
}
