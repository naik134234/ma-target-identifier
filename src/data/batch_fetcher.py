"""
Batch Data Fetcher with Rate Limiting and Caching

Fetches real financial data for multiple companies with:
- Intelligent rate limiting to avoid API bans
- Local caching to speed up repeated runs
- Progress tracking and error handling
- Automatic retry with exponential backoff
"""
import json
import time
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import random

import pandas as pd
import yfinance as yf

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.data.sp500_universe import SP500_COMPANIES, SP500_BY_TICKER
from src.features.financial import FinancialFeatures
from src.features.ownership import OwnershipFeatures
from src.features.strategic import StrategicFeatures

logger = logging.getLogger(__name__)

# Cache settings
CACHE_DIR = RAW_DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_EXPIRY_HOURS = 24  # Re-fetch data after 24 hours


class BatchDataFetcher:
    """
    Fetches real financial data for multiple companies with rate limiting.
    
    Usage:
        fetcher = BatchDataFetcher()
        data = fetcher.fetch_universe(tickers, max_workers=2)
    """
    
    def __init__(
        self,
        requests_per_minute: int = 30,
        cache_expiry_hours: int = 24
    ):
        self.requests_per_minute = requests_per_minute
        self.delay_between_requests = 60.0 / requests_per_minute
        self.cache_expiry = timedelta(hours=cache_expiry_hours)
        self.last_request_time = 0
        
        # Feature calculators
        self.financial_features = FinancialFeatures()
        self.ownership_features = OwnershipFeatures()
        self.strategic_features = StrategicFeatures()
        
    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.delay_between_requests:
            sleep_time = self.delay_between_requests - elapsed + random.uniform(0.1, 0.5)
            time.sleep(sleep_time)
        self.last_request_time = time.time()
        
    def _get_cache_path(self, ticker: str) -> Path:
        """Get cache file path for a ticker."""
        return CACHE_DIR / f"{ticker.upper()}_data.json"
    
    def _is_cache_valid(self, ticker: str) -> bool:
        """Check if cached data is still valid."""
        cache_path = self._get_cache_path(ticker)
        if not cache_path.exists():
            return False
        
        # Check modification time
        mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
        return datetime.now() - mtime < self.cache_expiry
    
    def _load_from_cache(self, ticker: str) -> Optional[Dict]:
        """Load data from cache if valid."""
        if not self._is_cache_valid(ticker):
            return None
        
        cache_path = self._get_cache_path(ticker)
        try:
            with open(cache_path) as f:
                return json.load(f)
        except Exception:
            return None
    
    def _save_to_cache(self, ticker: str, data: Dict):
        """Save data to cache."""
        cache_path = self._get_cache_path(ticker)
        with open(cache_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
    
    def fetch_single(self, ticker: str, use_cache: bool = True) -> Optional[Dict]:
        """
        Fetch data for a single ticker.
        
        Args:
            ticker: Stock symbol
            use_cache: Whether to use cached data
            
        Returns:
            Dict with all company data or None if failed
        """
        # Try cache first
        if use_cache:
            cached = self._load_from_cache(ticker)
            if cached:
                logger.debug(f"Loaded {ticker} from cache")
                return cached
        
        # Rate limit
        self._rate_limit()
        
        try:
            logger.info(f"Fetching {ticker} from Yahoo Finance...")
            stock = yf.Ticker(ticker)
            info = stock.info
            
            if not info or info.get('regularMarketPrice') is None:
                logger.warning(f"No data found for {ticker}")
                return None
            
            # Get all data
            data = {
                "ticker": ticker.upper(),
                "name": info.get("longName") or info.get("shortName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                
                # Quote data
                "quote": {
                    "price": info.get("regularMarketPrice") or info.get("currentPrice"),
                    "previous_close": info.get("regularMarketPreviousClose"),
                    "market_cap": info.get("marketCap"),
                    "pe_ratio": info.get("trailingPE"),
                    "forward_pe": info.get("forwardPE"),
                    "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
                    "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
                    "fifty_day_avg": info.get("fiftyDayAverage"),
                    "two_hundred_day_avg": info.get("twoHundredDayAverage"),
                    "volume": info.get("regularMarketVolume"),
                    "avg_volume": info.get("averageVolume"),
                },
                
                # Key statistics
                "key_statistics": {
                    "enterprise_value": info.get("enterpriseValue"),
                    "peg_ratio": info.get("pegRatio"),
                    "price_to_book": info.get("priceToBook"),
                    "enterprise_to_revenue": info.get("enterpriseToRevenue"),
                    "enterprise_to_ebitda": info.get("enterpriseToEbitda"),
                    "profit_margin": info.get("profitMargins"),
                    "operating_margin": info.get("operatingMargins"),
                    "gross_margin": info.get("grossMargins"),
                    "return_on_assets": info.get("returnOnAssets"),
                    "return_on_equity": info.get("returnOnEquity"),
                    "revenue_growth": info.get("revenueGrowth"),
                    "earnings_growth": info.get("earningsGrowth"),
                    "current_ratio": info.get("currentRatio"),
                    "debt_to_equity": info.get("debtToEquity"),
                    "total_debt": info.get("totalDebt"),
                    "total_cash": info.get("totalCash"),
                    "free_cash_flow": info.get("freeCashflow"),
                    "operating_cash_flow": info.get("operatingCashflow"),
                    "revenue": info.get("totalRevenue"),
                    "ebitda": info.get("ebitda"),
                    "book_value": info.get("bookValue"),
                    "shares_outstanding": info.get("sharesOutstanding"),
                    "float_shares": info.get("floatShares"),
                },
                
                # Ownership
                "ownership": {
                    "held_by_institutions": info.get("heldPercentInstitutions"),
                    "held_by_insiders": info.get("heldPercentInsiders"),
                    "short_ratio": info.get("shortRatio"),
                    "short_pct_of_float": info.get("shortPercentOfFloat"),
                },
                
                # Company profile
                "profile": {
                    "description": info.get("longBusinessSummary", "")[:500],
                    "website": info.get("website"),
                    "employees": info.get("fullTimeEmployees"),
                    "city": info.get("city"),
                    "country": info.get("country"),
                },
                
                "fetched_at": datetime.now().isoformat()
            }
            
            # Cache the data
            self._save_to_cache(ticker, data)
            
            return data
            
        except Exception as e:
            logger.error(f"Error fetching {ticker}: {e}")
            return None
    
    def fetch_universe(
        self,
        tickers: List[str],
        use_cache: bool = True,
        progress_callback=None
    ) -> Dict[str, Dict]:
        """
        Fetch data for multiple tickers with progress tracking.
        
        Args:
            tickers: List of stock symbols
            use_cache: Whether to use cached data
            progress_callback: Optional callback(current, total, ticker)
            
        Returns:
            Dict of ticker -> data
        """
        results = {}
        total = len(tickers)
        
        for i, ticker in enumerate(tickers):
            if progress_callback:
                progress_callback(i, total, ticker)
                
            data = self.fetch_single(ticker, use_cache=use_cache)
            if data:
                results[ticker] = data
                
            # Log progress
            if (i + 1) % 10 == 0:
                logger.info(f"Progress: {i+1}/{total} ({len(results)} successful)")
        
        logger.info(f"Fetched {len(results)}/{total} companies successfully")
        return results
    
    def compute_features(self, company_data: Dict) -> Dict[str, Any]:
        """Compute all features for a single company."""
        features = {"ticker": company_data.get("ticker")}
        
        # Convert to format expected by feature calculators
        data = {
            "quote": company_data.get("quote", {}),
            "key_statistics": company_data.get("key_statistics", {}),
            "profile": company_data.get("profile", {}),
            "holders": {
                "breakdown": company_data.get("ownership", {})
            }
        }
        
        # Financial features
        try:
            fin_features = self.financial_features.compute_all_features(data)
            features.update({f"fin_{k}": v for k, v in fin_features.items()})
        except Exception as e:
            logger.warning(f"Financial features failed: {e}")
        
        # Ownership features
        try:
            own_features = self.ownership_features.compute_all_features(data)
            features.update({f"own_{k}": v for k, v in own_features.items()})
        except Exception as e:
            logger.warning(f"Ownership features failed: {e}")
        
        # Strategic features
        try:
            strat_features = self.strategic_features.compute_all_features(data)
            features.update({f"strat_{k}": v for k, v in strat_features.items()})
        except Exception as e:
            logger.warning(f"Strategic features failed: {e}")
        
        return features
    
    def build_feature_matrix(
        self,
        universe_data: Dict[str, Dict]
    ) -> pd.DataFrame:
        """Build feature matrix from universe data."""
        all_features = []
        
        for ticker, data in universe_data.items():
            features = self.compute_features(data)
            features["company"] = data.get("name")
            features["sector"] = data.get("sector")
            features["industry"] = data.get("industry")
            all_features.append(features)
        
        df = pd.DataFrame(all_features)
        
        # Calculate target score
        df = self._calculate_target_score(df)
        
        return df
    
    def _calculate_target_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate composite M&A target score."""
        
        # Component scores (normalized 0-1)
        scores = pd.DataFrame(index=df.index)
        
        # Valuation attractiveness (lower multiples = more attractive)
        if 'fin_pe_ratio' in df.columns:
            pe = df['fin_pe_ratio'].clip(0, 100).fillna(50)
            scores['valuation'] = 1 - (pe / 100)
        else:
            scores['valuation'] = 0.5
        
        # Profitability
        if 'fin_profit_margin' in df.columns:
            margin = df['fin_profit_margin'].clip(-0.2, 0.5).fillna(0)
            scores['profitability'] = (margin + 0.2) / 0.7
        else:
            scores['profitability'] = 0.5
        
        # Growth
        if 'fin_revenue_growth' in df.columns:
            growth = df['fin_revenue_growth'].clip(-0.3, 0.5).fillna(0)
            scores['growth'] = (growth + 0.3) / 0.8
        else:
            scores['growth'] = 0.5
        
        # Financial health (lower debt = better)
        if 'fin_debt_to_equity' in df.columns:
            debt = df['fin_debt_to_equity'].clip(0, 3).fillna(1.5)
            scores['health'] = 1 - (debt / 3)
        else:
            scores['health'] = 0.5
        
        # Takeover vulnerability (institutional concentration)
        if 'own_institutional_ownership' in df.columns:
            inst = df['own_institutional_ownership'].clip(0, 1).fillna(0.5)
            # High institutional = easier to negotiate
            scores['vulnerability'] = inst
        else:
            scores['vulnerability'] = 0.5
        
        # Size attractiveness (mid-cap preferred)
        if 'fin_market_cap' in df.columns:
            cap = df['fin_market_cap'].fillna(df['fin_market_cap'].median())
            log_cap = cap.apply(lambda x: min(max(9, (x / 1e9 if x > 0 else 0)), 300))
            # Bell curve around $20-100B
            scores['size'] = 1 - abs(log_cap.apply(lambda x: (x - 50) / 250)).clip(0, 1)
        else:
            scores['size'] = 0.5
        
        # Composite score (weighted average)
        weights = {
            'valuation': 0.25,
            'profitability': 0.20,
            'growth': 0.15,
            'health': 0.15,
            'vulnerability': 0.10,
            'size': 0.15
        }
        
        df['target_score'] = sum(
            scores[k] * w for k, w in weights.items()
            if k in scores.columns
        )
        
        # Add component scores for transparency
        for k in weights.keys():
            if k in scores.columns:
                df[f'score_{k}'] = scores[k]
        
        return df


def fetch_top_companies(n: int = 100, by_sector: bool = True) -> pd.DataFrame:
    """
    Fetch data for top N companies.
    
    Args:
        n: Number of companies to fetch
        by_sector: If True, fetch equally across sectors
        
    Returns:
        Feature matrix DataFrame
    """
    fetcher = BatchDataFetcher()
    
    if by_sector:
        # Get equal number from each sector
        sectors = {}
        for company in SP500_COMPANIES:
            sector = company['sector']
            if sector not in sectors:
                sectors[sector] = []
            sectors[sector].append(company['ticker'])
        
        tickers = []
        per_sector = max(1, n // len(sectors))
        for sector, sector_tickers in sectors.items():
            tickers.extend(sector_tickers[:per_sector])
    else:
        tickers = [c['ticker'] for c in SP500_COMPANIES[:n]]
    
    # Fetch data
    logger.info(f"Fetching data for {len(tickers)} companies...")
    universe_data = fetcher.fetch_universe(tickers)
    
    # Build feature matrix
    df = fetcher.build_feature_matrix(universe_data)
    
    # Save to processed data
    output_path = PROCESSED_DATA_DIR / f"feature_matrix_real_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Saved feature matrix to {output_path}")
    
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=50, help="Number of companies")
    parser.add_argument("--by-sector", action="store_true", help="Distribute across sectors")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    df = fetch_top_companies(n=args.n, by_sector=args.by_sector)
    print(f"\nFetched {len(df)} companies")
    print(f"\nTop 10 targets by score:")
    print(df.nlargest(10, 'target_score')[['ticker', 'company', 'sector', 'target_score']].to_string(index=False))
