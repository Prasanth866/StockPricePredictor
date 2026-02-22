/**
 * TradingView Lightweight Charts — Price Chart Component
 *
 * Displays historical OHLC data with forecast overlay and confidence bands.
 */

import { useEffect, useRef } from 'react';
import { createChart, type IChartApi, type ISeriesApi, ColorType } from 'lightweight-charts';

interface ChartDataPoint {
    time: string;
    value: number;
}

interface ForecastPoint {
    time: string;
    value: number;
    upper?: number;
    lower?: number;
}

interface PriceChartProps {
    historicalData: ChartDataPoint[];
    forecastData?: ForecastPoint[];
    title?: string;
    height?: number;
}

export default function PriceChart({
    historicalData,
    forecastData = [],
    title = 'Price Chart',
    height = 400,
}: PriceChartProps) {
    const chartContainerRef = useRef<HTMLDivElement>(null);
    const chartRef = useRef<IChartApi | null>(null);
    const seriesRef = useRef<ISeriesApi<'Line'> | null>(null);

    useEffect(() => {
        if (!chartContainerRef.current) return;

        // Create chart
        const chart = createChart(chartContainerRef.current, {
            layout: {
                background: { type: ColorType.Solid, color: 'transparent' },
                textColor: '#94a3b8',
                fontFamily: 'Inter, system-ui, sans-serif',
            },
            grid: {
                vertLines: { color: 'rgba(51, 65, 85, 0.3)' },
                horzLines: { color: 'rgba(51, 65, 85, 0.3)' },
            },
            width: chartContainerRef.current.clientWidth,
            height,
            crosshair: {
                vertLine: { color: '#3396ff', width: 1, style: 2 },
                horzLine: { color: '#3396ff', width: 1, style: 2 },
            },
            rightPriceScale: {
                borderColor: 'rgba(51, 65, 85, 0.5)',
            },
            timeScale: {
                borderColor: 'rgba(51, 65, 85, 0.5)',
                timeVisible: true,
            },
        });

        chartRef.current = chart;

        // Historical series
        const historicalSeries = chart.addLineSeries({
            color: '#3396ff',
            lineWidth: 2,
            crosshairMarkerRadius: 4,
            crosshairMarkerBorderColor: '#3396ff',
            crosshairMarkerBackgroundColor: '#0f172a',
        });
        seriesRef.current = historicalSeries;

        if (historicalData.length > 0) {
            historicalSeries.setData(historicalData);
        }

        // Forecast overlay
        if (forecastData.length > 0) {
            const forecastSeries = chart.addLineSeries({
                color: '#22c55e',
                lineWidth: 2,
                lineStyle: 2, // Dashed
                crosshairMarkerRadius: 4,
            });
            forecastSeries.setData(forecastData.map((p) => ({ time: p.time, value: p.value })));

            // Confidence bands (upper)
            if (forecastData.some((p) => p.upper !== undefined)) {
                const upperSeries = chart.addLineSeries({
                    color: 'rgba(34, 197, 94, 0.3)',
                    lineWidth: 1,
                    lineStyle: 3,
                });
                upperSeries.setData(
                    forecastData
                        .filter((p) => p.upper !== undefined)
                        .map((p) => ({ time: p.time, value: p.upper! }))
                );

                const lowerSeries = chart.addLineSeries({
                    color: 'rgba(34, 197, 94, 0.3)',
                    lineWidth: 1,
                    lineStyle: 3,
                });
                lowerSeries.setData(
                    forecastData
                        .filter((p) => p.lower !== undefined)
                        .map((p) => ({ time: p.time, value: p.lower! }))
                );
            }
        }

        chart.timeScale().fitContent();

        // Resize handler
        const handleResize = () => {
            if (chartContainerRef.current) {
                chart.applyOptions({ width: chartContainerRef.current.clientWidth });
            }
        };
        window.addEventListener('resize', handleResize);

        return () => {
            window.removeEventListener('resize', handleResize);
            chart.remove();
        };
    }, [historicalData, forecastData, height]);

    return (
        <div className="glass-card p-4 animate-fade-in">
            <h3 className="section-header mb-4">
                <span className="w-2 h-2 rounded-full bg-brand-500 animate-pulse-slow" />
                {title}
            </h3>
            <div ref={chartContainerRef} className="rounded-lg overflow-hidden" />
        </div>
    );
}
