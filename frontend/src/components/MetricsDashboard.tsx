/**
 * Metrics Dashboard Component
 *
 * Displays model evaluation metrics in a premium card grid.
 */

import { useQuery } from '@tanstack/react-query';
import { fetchMetrics, type MetricEntry } from '../api/client';

interface MetricCardProps {
    name: string;
    value: number;
    format?: 'percent' | 'decimal' | 'ratio';
}

function MetricCard({ name, value, format = 'decimal' }: MetricCardProps) {
    const formatValue = () => {
        switch (format) {
            case 'percent':
                return `${(value * 100).toFixed(1)}%`;
            case 'ratio':
                return value.toFixed(2);
            default:
                return value.toFixed(4);
        }
    };

    const isPositive =
        name.includes('accuracy') || name.includes('sharpe')
            ? value > 0.5
            : name.includes('drawdown')
                ? value < 0.2
                : true;

    return (
        <div className="glass-card-hover p-4 group">
            <p className="stat-label mb-2">{name.replace(/_/g, ' ')}</p>
            <p className={`stat-value ${isPositive ? 'text-gain' : 'text-loss'}`}>
                {formatValue()}
            </p>
            <div className="mt-2 h-1 rounded-full bg-surface-700 overflow-hidden">
                <div
                    className={`h-full rounded-full transition-all duration-1000 ${isPositive
                            ? 'bg-gradient-to-r from-gain/60 to-gain'
                            : 'bg-gradient-to-r from-loss/60 to-loss'
                        }`}
                    style={{
                        width: `${Math.min(Math.abs(value) * 100, 100)}%`,
                    }}
                />
            </div>
        </div>
    );
}

interface MetricsDashboardProps {
    ticker?: string;
}

export default function MetricsDashboard({ ticker }: MetricsDashboardProps) {
    const { data, isLoading, error } = useQuery({
        queryKey: ['metrics', ticker],
        queryFn: () => fetchMetrics(ticker),
        staleTime: 60_000,
    });

    const metricFormats: Record<string, 'percent' | 'decimal' | 'ratio'> = {
        directional_accuracy: 'percent',
        max_drawdown: 'percent',
        sharpe_ratio: 'ratio',
        rmse: 'decimal',
        mae: 'decimal',
        forecast_decay_1d: 'percent',
        forecast_decay_3d: 'percent',
        forecast_decay_5d: 'percent',
    };

    if (isLoading) {
        return (
            <div className="glass-card p-6 animate-pulse">
                <div className="h-6 bg-surface-700 rounded w-1/3 mb-4" />
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    {[...Array(4)].map((_, i) => (
                        <div key={i} className="h-24 bg-surface-700/50 rounded-xl" />
                    ))}
                </div>
            </div>
        );
    }

    if (error) {
        return (
            <div className="glass-card p-6">
                <p className="text-loss">Failed to load metrics: {(error as Error).message}</p>
            </div>
        );
    }

    return (
        <div className="glass-card p-6 animate-fade-in">
            <h3 className="section-header mb-4">
                <svg className="w-5 h-5 text-brand-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 19v-6a2 2 0 00-2-2H5a2 2 0 00-2 2v6a2 2 0 002 2h2a2 2 0 002-2zm0 0V9a2 2 0 012-2h2a2 2 0 012 2v10m-6 0a2 2 0 002 2h2a2 2 0 002-2m0 0V5a2 2 0 012-2h2a2 2 0 012 2v14a2 2 0 01-2 2h-2a2 2 0 01-2-2z" />
                </svg>
                Model Metrics {ticker && <span className="text-brand-400 font-mono text-sm ml-2">{ticker}</span>}
            </h3>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                {data?.metrics.map((m: MetricEntry) => (
                    <MetricCard
                        key={m.metric_name}
                        name={m.metric_name}
                        value={m.metric_value}
                        format={metricFormats[m.metric_name] || 'decimal'}
                    />
                ))}
            </div>
        </div>
    );
}
