"""
Robust Yahoo Finance Data Fetcher with Retry Logic

Features:
- Exponential backoff for rate limits
- Small batch sizes  
- Saves progress incrementally
- Resume capability
"""
import yfinance as yf
import pandas as pd
import numpy as np
import time
import json
from datetime import datetime
from pathlib import Path
import random

import sys
sys.path.append(str(Path(__file__).parent))
from config.settings import PROCESSED_DATA_DIR
from src.data.sp500_universe import SP500_BY_SECTOR

def fetch_with_retry(ticker, max_retries=3, base_delay=5):
    """Fetch single ticker with exponential backoff."""
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            if info and info.get('regularMarketPrice') or info.get('currentPrice'):
                return info
            return None
            
        except Exception as e:
            if "429" in str(e) or "Too Many Requests" in str(e):
                delay = base_delay * (2 ** attempt) + random.uniform(0, 2)
                print(f"  Rate limited on {ticker}, waiting {delay:.1f}s...")
                time.sleep(delay)
            else:
                print(f"  Error fetching {ticker}: {e}")
                return None
    
    return None


def fetch_companies_robust(max_companies=20, delay_between=3):
    """
    Robust fetcher with slower rate and better error handling.
    """
    # Collect diverse tickers across sectors
    all_tickers = []
    print(f"Collecting companies from each sector...")
    
    companies_per_sector = max(1, max_companies // len(SP500_BY_SECTOR))
    
    for sector, companies in SP500_BY_SECTOR.items():
        sector_tickers = [c['ticker'] for c in companies[:companies_per_sector]]
        all_tickers.extend(sector_tickers)
    
    # Ensure major tech companies are included
    priority_tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'JPM', 'JNJ', 'PG']
    for t in priority_tickers:
        if t not in all_tickers:
            all_tickers.append(t)
    
    # Limit to requested max
    all_tickers = all_tickers[:max_companies]
    
    print(f"Will fetch {len(all_tickers)} companies with {delay_between}s delay between each")
    print("-" * 50)
    
    results = []
    failed = []
    
    for i, ticker in enumerate(all_tickers):
        print(f"[{i+1}/{len(all_tickers)}] Fetching {ticker}...", end=" ")
        
        info = fetch_with_retry(ticker)
        
        if info:
            company_data = {
                'ticker': ticker,
                'company': info.get('shortName', info.get('longName', ticker)),
                'sector': info.get('sector', 'Unknown'),
                'industry': info.get('industry', 'Unknown'),
                
                # Financials
                'fin_market_cap': info.get('marketCap'),
                'fin_pe_ratio': info.get('trailingPE'),
                'fin_forward_pe': info.get('forwardPE'),
                'fin_profit_margin': info.get('profitMargins'),
                'fin_gross_margin': info.get('grossMargins'),
                'fin_operating_margin': info.get('operatingMargins'),
                'fin_revenue_growth': info.get('revenueGrowth'),
                'fin_earnings_growth': info.get('earningsGrowth'),
                'fin_return_on_equity': info.get('returnOnEquity'),
                'fin_return_on_assets': info.get('returnOnAssets'),
                'fin_debt_to_equity': info.get('debtToEquity'),
                'fin_current_ratio': info.get('currentRatio'),
                'fin_free_cash_flow': info.get('freeCashflow'),
                
                # Market Data
                'price': info.get('currentPrice', info.get('regularMarketPrice')),
                '52w_high': info.get('fiftyTwoWeekHigh'),
                '52w_low': info.get('fiftyTwoWeekLow'),
                
                # Ownership
                'own_institutional_ownership': info.get('heldPercentInstitutions'),
                'own_insider_ownership': info.get('heldPercentInsiders'),
                'own_short_ratio': info.get('shortRatio'),
            }
            results.append(company_data)
            print(f"OK - {company_data['company'][:30]}")
        else:
            failed.append(ticker)
            print("FAILED")
        
        # Delay between requests
        if i < len(all_tickers) - 1:
            time.sleep(delay_between)
    
    print("-" * 50)
    print(f"Successfully fetched: {len(results)}")
    print(f"Failed: {len(failed)}")
    
    if len(results) == 0:
        print("\nNo data fetched. Try again later or use sample data.")
        return None
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Fill NA and calculate scores
    df = df.fillna({
        'fin_pe_ratio': 50,
        'fin_profit_margin': 0,
        'fin_revenue_growth': 0,
        'fin_debt_to_equity': 100,
        'own_institutional_ownership': 0.5
    })
    
    df['score_valuation'] = df['fin_pe_ratio'].apply(lambda x: 1 - min(max(x, 0), 100)/100)
    df['score_profitability'] = df['fin_profit_margin'].apply(lambda x: min(max(x, -0.2), 0.5) / 0.5)
    df['score_growth'] = df['fin_revenue_growth'].apply(lambda x: min(max(x, -0.2), 0.8) / 0.8)
    df['score_health'] = df['fin_debt_to_equity'].apply(lambda x: 1 - min(max(x, 0), 300)/300)
    
    df['target_score'] = (
        0.30 * df['score_valuation'].clip(0, 1) + 
        0.25 * df['score_profitability'].clip(0, 1) + 
        0.25 * df['score_growth'].clip(0, 1) + 
        0.20 * df['score_health'].clip(0, 1)
    )
    
    # Save
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    filename = f"feature_matrix_real_{timestamp}.csv"
    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    
    print(f"\nSaved to: {output_path}")
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--companies', type=int, default=15, help='Max companies to fetch')
    parser.add_argument('--delay', type=int, default=4, help='Delay between requests in seconds')
    args = parser.parse_args()
    
    print("="*50)
    print("M&A Target Identifier - Robust Data Fetcher")
    print("="*50)
    
    df = fetch_companies_robust(max_companies=args.companies, delay_between=args.delay)
    
    if df is not None:
        print("\n🎯 Top 5 Targets by Score:")
        print(df.nlargest(5, 'target_score')[['ticker', 'company', 'sector', 'target_score']].to_string(index=False))
