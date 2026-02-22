/**
 * Prediction History Component
 *
 * Table showing past predictions with directional accuracy.
 */

interface PredictionRow {
    date: string;
    horizon: number;
    predictedReturn: number;
    actualReturn: number | null;
    directionCorrect: boolean | null;
}

interface PredictionHistoryProps {
    predictions?: PredictionRow[];
    ticker: string;
}

// Demo predictions
const demoPredictions: PredictionRow[] = [
    { date: '2024-02-15', horizon: 5, predictedReturn: 0.0023, actualReturn: 0.0018, directionCorrect: true },
    { date: '2024-02-14', horizon: 5, predictedReturn: -0.0011, actualReturn: -0.0007, directionCorrect: true },
    { date: '2024-02-13', horizon: 5, predictedReturn: 0.0015, actualReturn: -0.0003, directionCorrect: false },
    { date: '2024-02-12', horizon: 5, predictedReturn: 0.0008, actualReturn: 0.0012, directionCorrect: true },
    { date: '2024-02-09', horizon: 5, predictedReturn: -0.0019, actualReturn: -0.0022, directionCorrect: true },
    { date: '2024-02-08', horizon: 5, predictedReturn: 0.0005, actualReturn: 0.0009, directionCorrect: true },
    { date: '2024-02-07', horizon: 5, predictedReturn: -0.0013, actualReturn: 0.0002, directionCorrect: false },
    { date: '2024-02-06', horizon: 5, predictedReturn: 0.0021, actualReturn: 0.0017, directionCorrect: true },
];

export default function PredictionHistory({
    predictions = demoPredictions,
    ticker,
}: PredictionHistoryProps) {
    const accuracy =
        predictions.filter((p) => p.directionCorrect === true).length /
        predictions.filter((p) => p.directionCorrect !== null).length;

    return (
        <div className="glass-card p-6 animate-fade-in">
            <div className="flex items-center justify-between mb-4">
                <h3 className="section-header">
                    <svg className="w-5 h-5 text-brand-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 8v4l3 3m6-3a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                    Prediction History
                    <span className="font-mono text-sm text-brand-400 ml-2">{ticker}</span>
                </h3>
                <span className={`metric-badge ${accuracy >= 0.5 ? 'metric-badge-gain' : 'metric-badge-loss'}`}>
                    {(accuracy * 100).toFixed(1)}% accuracy
                </span>
            </div>

            <div className="overflow-x-auto">
                <table className="w-full text-sm">
                    <thead>
                        <tr className="border-b border-surface-700/50">
                            <th className="text-left py-2 px-3 stat-label">Date</th>
                            <th className="text-right py-2 px-3 stat-label">Horizon</th>
                            <th className="text-right py-2 px-3 stat-label">Predicted</th>
                            <th className="text-right py-2 px-3 stat-label">Actual</th>
                            <th className="text-center py-2 px-3 stat-label">Direction</th>
                        </tr>
                    </thead>
                    <tbody>
                        {predictions.map((p, i) => (
                            <tr
                                key={i}
                                className="border-b border-surface-700/20 hover:bg-surface-700/20 transition-colors"
                            >
                                <td className="py-2.5 px-3 font-mono text-gray-300">{p.date}</td>
                                <td className="py-2.5 px-3 text-right text-gray-400">{p.horizon}d</td>
                                <td className={`py-2.5 px-3 text-right font-mono ${p.predictedReturn >= 0 ? 'text-gain' : 'text-loss'}`}>
                                    {(p.predictedReturn * 100).toFixed(3)}%
                                </td>
                                <td className={`py-2.5 px-3 text-right font-mono ${p.actualReturn !== null ? (p.actualReturn >= 0 ? 'text-gain' : 'text-loss') : 'text-gray-500'}`}>
                                    {p.actualReturn !== null ? `${(p.actualReturn * 100).toFixed(3)}%` : '—'}
                                </td>
                                <td className="py-2.5 px-3 text-center">
                                    {p.directionCorrect === null ? (
                                        <span className="text-gray-500">—</span>
                                    ) : p.directionCorrect ? (
                                        <span className="text-gain">✓</span>
                                    ) : (
                                        <span className="text-loss">✗</span>
                                    )}
                                </td>
                            </tr>
                        ))}
                    </tbody>
                </table>
            </div>
        </div>
    );
}
