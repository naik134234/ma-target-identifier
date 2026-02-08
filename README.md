# AI-Powered M&A Target Identification System

An intelligent system that identifies potential acquisition targets using machine learning, financial analysis, and strategic fit assessment.

## Features

- **SEC EDGAR Integration**: Fetch 10-K, 10-Q, 8-K filings and parse financial data
- **Yahoo Finance Pipeline**: Real-time prices, financials, and company profiles
- **M&A Transaction Database**: Historical deal data for pattern learning
- **Feature Engineering**: 50+ financial, ownership, and strategic features
- **Target Scoring**: ML-based ranking of acquisition candidates

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Fetch data for a company
python -m src.data.yahoo_finance --ticker AAPL

# Generate feature matrix
python -m src.features.financial --tickers data/universe.csv

# Run target screening
python -m src.models.screener --acquirer MSFT
```

## Project Structure

```
ma-target-identifier/
├── src/
│   ├── data/           # Data acquisition modules
│   ├── features/       # Feature engineering
│   ├── models/         # ML models
│   └── utils/          # Helper utilities
├── data/               # Data storage
├── notebooks/          # Jupyter exploration
├── tests/              # Unit tests
└── config/             # Configuration
```

## Data Sources

| Source | Data Type | Access |
|--------|-----------|--------|
| SEC EDGAR | Filings, XBRL | Free API |
| Yahoo Finance | Prices, Financials | Free API |
| SEC 8-K | M&A Announcements | Free API |

## License

MIT License - Educational/Research Use
