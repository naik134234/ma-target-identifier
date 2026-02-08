"""
Configuration settings for M&A Target Identifier
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FEATURES_DIR = DATA_DIR / "features"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Database
DATABASE_PATH = DATA_DIR / "ma_database.db"

# SEC EDGAR settings
SEC_EDGAR_BASE_URL = "https://www.sec.gov"
SEC_EDGAR_API_URL = "https://data.sec.gov"
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "MA-Target-Identifier research@example.com")
SEC_RATE_LIMIT = 10  # requests per second

# Yahoo Finance settings
YAHOO_FINANCE_BASE_URL = "https://query1.finance.yahoo.com"
YAHOO_RATE_LIMIT = 5  # requests per second

# Feature engineering
MIN_MARKET_CAP = 100_000_000  # $100M minimum
MAX_MARKET_CAP = 50_000_000_000  # $50B maximum
LOOKBACK_YEARS = 5  # Years of historical data

# Model settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
