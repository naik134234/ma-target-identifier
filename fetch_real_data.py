"""
Robust Data Fetcher - Slower but reliable

Uses longer delays and better error handling to avoid rate limits.
"""
import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import yfinance as yf
import pandas as pd
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import DATA_DIR, PROCESSED_DATA_DIR
from src.data.sp500_universe import SP500_COMPANIES, SP500_BY_TICKER, SP500_BY_SECTOR

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def fetch_company_data(ticker: str, delay: float = 3.0) -> Optional[Dict]:
    """
    Fetch data for a single company with delay.
    
    Args:
        ticker: Stock symbol
        delay: Seconds to wait after request
        
    Returns:
        Dict with company data or None
    """
    try:
        logger.info(f"Fetching {ticker}...")
        stock = yf.Ticker(ticker)
        
        # Small delay before accessing info
        time.sleep(0.5)
        
        info = stock.info
        
        if not info or not info.get('regularMarketPrice'):
            logger.warning(f"No data for {ticker}")
            time.sleep(delay)
            return None
        
        data = {
            'ticker': ticker,
            'name': info.get('longName') or info.get('shortName', ticker),
            'sector': info.get('sector', 'Unknown'),
            'industry': info.get('industry', 'Unknown'),
            
            # Price data
            'price': info.get('regularMarketPrice') or info.get('currentPrice'),
            'previous_close': info.get('regularMarketPreviousClose'),
            'market_cap': info.get('marketCap'),
            'volume': info.get('regularMarketVolume'),
            'avg_volume': info.get('averageVolume'),
            
            # Valuation
            'pe_ratio': info.get('trailingPE'),
            'forward_pe': info.get('forwardPE'),
            'peg_ratio': info.get('pegRatio'),
            'price_to_book': info.get('priceToBook'),
            'ev_to_revenue': info.get('enterpriseToRevenue'),
            'ev_to_ebitda': info.get('enterpriseToEbitda'),
            'enterprise_value': info.get('enterpriseValue'),
            
            # Profitability
            'profit_margin': info.get('profitMargins'),
            'operating_margin': info.get('operatingMargins'),
            'gross_margin': info.get('grossMargins'),
            'return_on_equity': info.get('returnOnEquity'),
            'return_on_assets': info.get('returnOnAssets'),
            
            # Growth
            'revenue_growth': info.get('revenueGrowth'),
            'earnings_growth': info.get('earningsGrowth'),
            
            # Financial health
            'current_ratio': info.get('currentRatio'),
            'debt_to_equity': info.get('debtToEquity'),
            'total_debt': info.get('totalDebt'),
            'total_cash': info.get('totalCash'),
            'free_cash_flow': info.get('freeCashflow'),
            
            # Ownership
            'institutional_ownership': info.get('heldPercentInstitutions'),
            'insider_ownership': info.get('heldPercentInsiders'),
            'short_ratio': info.get('shortRatio'),
            
            # 52-week data
            'fifty_two_week_high': info.get('fiftyTwoWeekHigh'),
            'fifty_two_week_low': info.get('fiftyTwoWeekLow'),
            'fifty_day_avg': info.get('fiftyDayAverage'),
            'two_hundred_day_avg': info.get('twoHundredDayAverage'),
            
            # Company info
            'employees': info.get('fullTimeEmployees'),
            'country': info.get('country'),
            
            'fetched_at': datetime.now().isoformat()
        }
        
        # Cache the data
        cache_file = CACHE_DIR / f"{ticker}_data.json"
        with open(cache_file, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"✓ {ticker}: {data['name']} - ${data.get('market_cap', 0)/1e9:.1f}B")
        
        # Wait before next request
        time.sleep(delay)
        
        return data
        
    except Exception as e:
        logger.error(f"✗ {ticker}: {e}")
        time.sleep(delay * 2)  # Longer delay after error
        return None


def compute_target_score(row: pd.Series) -> float:
    """Compute M&A target attractiveness score."""
    score = 0.0
    weight_sum = 0.0
    
    # Valuation (lower PE = more attractive) - 25%
    pe = row.get('pe_ratio')
    if pe and pe > 0 and pe < 100:
        score += 0.25 * (1 - pe / 100)
        weight_sum += 0.25
    
    # Profitability (higher margin = more attractive) - 20%
    margin = row.get('profit_margin')
    if margin is not None:
        score += 0.20 * min(1, max(0, (margin + 0.1) / 0.5))
        weight_sum += 0.20
    
    # Growth (higher = more attractive) - 15%
    growth = row.get('revenue_growth')
    if growth is not None:
        score += 0.15 * min(1, max(0, (growth + 0.2) / 0.7))
        weight_sum += 0.15
    
    # Financial health (lower debt = better) - 15%
    debt = row.get('debt_to_equity')
    if debt is not None and debt >= 0:
        score += 0.15 * max(0, 1 - debt / 3)
        weight_sum += 0.15
    
    # Size attractiveness (mid-cap preferred) - 15%
    cap = row.get('market_cap')
    if cap and cap > 0:
        cap_b = cap / 1e9
        # Bell curve around 20-100B
        size_score = 1 - abs(cap_b - 50) / 200
        score += 0.15 * max(0, min(1, size_score))
        weight_sum += 0.15
    
    # Institutional ownership (higher = easier negotiation) - 10%
    inst = row.get('institutional_ownership')
    if inst is not None:
        score += 0.10 * min(1, inst)
        weight_sum += 0.10
    
    return score / weight_sum if weight_sum > 0 else 0.5


def fetch_companies(tickers: List[str], delay: float = 3.0) -> pd.DataFrame:
    """
    Fetch data for multiple companies.
    
    Args:
        tickers: List of stock symbols
        delay: Seconds between requests
        
    Returns:
        DataFrame with company data
    """
    results = []
    success = 0
    
    for i, ticker in enumerate(tickers):
        print(f"\n[{i+1}/{len(tickers)}] ", end="")
        
        data = fetch_company_data(ticker, delay)
        if data:
            results.append(data)
            success += 1
    
    print(f"\n\n✓ Successfully fetched {success}/{len(tickers)} companies")
    
    if not results:
        return pd.DataFrame()
    
    df = pd.DataFrame(results)
    
    # Compute target scores
    df['target_score'] = df.apply(compute_target_score, axis=1)
    
    # Component scores for transparency
    df['score_valuation'] = df['pe_ratio'].apply(
        lambda x: 1 - x/100 if x and 0 < x < 100 else 0.5
    )
    df['score_profitability'] = df['profit_margin'].apply(
        lambda x: min(1, max(0, (x + 0.1) / 0.5)) if x is not None else 0.5
    )
    df['score_growth'] = df['revenue_growth'].apply(
        lambda x: min(1, max(0, (x + 0.2) / 0.7)) if x is not None else 0.5
    )
    df['score_health'] = df['debt_to_equity'].apply(
        lambda x: max(0, 1 - x/3) if x is not None and x >= 0 else 0.5
    )
    
    # Save to file
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    output_path = PROCESSED_DATA_DIR / f"real_data_{timestamp}.csv"
    df.to_csv(output_path, index=False)
    print(f"✓ Saved to {output_path}")
    
    return df


def get_balanced_tickers(per_sector: int = 5) -> List[str]:
    """Get balanced tickers across all sectors."""
    tickers = []
    for sector, companies in SP500_BY_SECTOR.items():
        sector_tickers = [c['ticker'] for c in companies[:per_sector]]
        tickers.extend(sector_tickers)
    return tickers


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=5, help="Companies per sector")
    parser.add_argument("--delay", type=float, default=3.0, help="Delay between requests")
    parser.add_argument("--tickers", nargs="+", help="Specific tickers to fetch")
    args = parser.parse_args()
    
    if args.tickers:
        tickers = args.tickers
    else:
        tickers = get_balanced_tickers(args.n)
    
    print(f"Fetching {len(tickers)} companies with {args.delay}s delay...")
    print("This will take approximately", round(len(tickers) * args.delay / 60, 1), "minutes\n")
    
    df = fetch_companies(tickers, delay=args.delay)
    
    if len(df) > 0:
        print(f"\n{'='*60}")
        print("TOP 10 M&A TARGETS BY SCORE:")
        print("="*60)
        top10 = df.nlargest(10, 'target_score')[['ticker', 'name', 'sector', 'market_cap', 'target_score']]
        top10['market_cap'] = top10['market_cap'].apply(lambda x: f"${x/1e9:.1f}B" if x else "N/A")
        top10['target_score'] = top10['target_score'].apply(lambda x: f"{x:.3f}")
        print(top10.to_string(index=False))
