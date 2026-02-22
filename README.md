# TiMeXer-Quant

**Production-grade quantitative forecasting platform** powered by the TimeXer model (NeurIPS 2024), combining endogenous and exogenous time-series data for multi-horizon stock return prediction.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│   React UI  │────▶│  FastAPI      │────▶│  PostgreSQL   │
│  (Vite/TS)  │     │  + Celery     │     │  + Redis      │
└─────────────┘     └──────┬───────┘     └───────────────┘
                           │
                    ┌──────┴───────┐
                    │ ONNX Runtime │
                    │ (Quantized)  │
                    └──────────────┘
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| **Model** | PyTorch 2.5, TimeXer (patched self-attention + cross-attention) |
| **Inference** | ONNX Runtime with INT8 quantization |
| **Backend** | FastAPI, SQLAlchemy 2.0, Celery, Redis |
| **Frontend** | React 18, TypeScript, TradingView Lightweight Charts, Tailwind CSS |
| **Data** | yfinance (OHLCV), FRED API (macro), as-of join (leak prevention) |
| **DevOps** | Docker, GitHub Actions, Vercel + Render |

## Quick Start

### Backend
```bash
# Install Python dependencies
pip install -e .

# Start the API server
uvicorn backend.main:app --reload --port 8000

# Run tests
pytest backend/tests/ -v
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Docker (full stack)
```bash
cd docker
docker compose up -d
```

## Project Structure

```
├── backend/
│   ├── model/          # TimeXer model, ONNX export, inference engine
│   ├── data/           # OHLCV, macro ingest, features, as-of join
│   ├── training/       # Rolling-window trainer, evaluation, backtesting
│   ├── api/            # FastAPI routes, schemas, dependencies
│   ├── db/             # SQLAlchemy ORM, async CRUD
│   ├── workers/        # Celery async tasks
│   └── tests/          # Unit + integration tests
├── frontend/           # React + TypeScript + Vite
│   └── src/
│       ├── components/ # PriceChart, Metrics, Backtest, History
│       └── api/        # Type-safe API client
├── docker/             # Dockerfiles + docker-compose
└── .github/workflows/  # CI pipeline
```

## Key Features

- **TimeXer Model**: Patch-wise endogenous self-attention + variate-wise exogenous cross-attention via global token bridge
- **RevIN Normalization**: Handles non-stationary financial time series
- **As-Of Join**: Strict point-in-time data merging prevents information leakage
- **Rolling-Window Training**: Walk-forward with configurable train/val/test splits
- **ONNX Quantization**: INT8 quantized models for <100ms CPU inference
- **Feature Versioning**: SHA-256 hashing for reproducible feature pipelines

## Environment Variables

Copy `.env.example` to `.env` and configure:
- `FRED_API_KEY` — Required for macro data (get from [FRED](https://fred.stlouisfed.org/docs/api/api_key.html))
- `DATABASE_URL` — PostgreSQL connection string
- `REDIS_URL` — Redis connection string

## License

MIT
