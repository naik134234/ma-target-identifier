"""
Optimized Real Data Fetcher using yfinance Ticker(tickers)

Leverages yfinance's built-in batch downloading and multi-threading capabilities
which are more optimized than sequential fetching.
"""
import yfinance as yf
import pandas as pd
import numpy as np
import time
import json
from datetime import datetime
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import PROCESSED_DATA_DIR
from src.data.sp500_universe import SP500_BY_SECTOR

def fetch_and_process_real_data(companies_per_sector=3):
    """
    Fetch real data using yfinance batch download.
    This is much faster and less prone to rate limits for price data.
    """
    # 1. Collect tickers
    all_tickers = []
    print(f"Collecting top {companies_per_sector} companies per sector...")
    
    for sector, companies in SP500_BY_SECTOR.items():
        # Take top companies
        sector_tickers = [c['ticker'] for c in companies[:companies_per_sector]]
        all_tickers.extend(sector_tickers)
    
    # Add some specific tech giants if not included
    for t in ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA']:
        if t not in all_tickers:
            all_tickers.append(t)
            
    print(f"Total companies to fetch: {len(all_tickers)}")
    
    # 2. Fetch using Tickers object (optimized batching)
    print("Fetching data from Yahoo Finance (this handles rate limits internally)...")
    tickers = yf.Tickers(" ".join(all_tickers))
    
    # 3. Process each ticker
    results = []
    
    for i, ticker in enumerate(all_tickers):
        try:
            # Accessing info for a specific ticker inside Tickers object
            # This is where yfinance lazily fetches data
            print(f"[{i+1}/{len(all_tickers)}] Processing {ticker}...", end="\r")
            
            info = tickers.tickers[ticker].info
            
            if not info or 'regularMarketPrice' not in info:
                continue
                
            # Extract key metrics
            company_data = {
                'ticker': ticker,
                'company': info.get('shortName', ticker),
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
                
                # Ownership (often missing in basic info, but we try)
                'own_institutional_ownership': info.get('heldPercentInstitutions'),
                'own_insider_ownership': info.get('heldPercentInsiders'),
                'own_short_ratio': info.get('shortRatio'),
            }
            
            results.append(company_data)
            
            # Small delay to be nice
            time.sleep(0.5)
            
        except Exception as e:
            # print(f"Error {ticker}: {e}")
            pass
            
    df = pd.DataFrame(results)
    
    if len(df) == 0:
        print("\nNo data fetched. Yahoo API might be blocking temporarily.")
        return None
        
    print(f"\nSuccessfully fetched {len(df)} companies!")
    
    # 4. Calculate Scores
    print("Calculating target scores...")
    
    # Handle missing values
    df = df.fillna({
        'fin_pe_ratio': 50,
        'fin_profit_margin': 0,
        'fin_revenue_growth': 0,
        'fin_debt_to_equity': 100,
        'own_institutional_ownership': 0.5
    })
    
    # Valuation Score (Lower PE is better)
    df['score_valuation'] = df['fin_pe_ratio'].apply(lambda x: 1 - min(x, 100)/100)
    
    # Profitability Score (Higher margin is better)
    df['score_profitability'] = df['fin_profit_margin'].apply(lambda x: min(max(x, -0.2), 0.5) / 0.5)
    
    # Growth Score
    df['score_growth'] = df['fin_revenue_growth'].apply(lambda x: min(max(x, -0.2), 0.8) / 0.8)
    
    # Health Score (Lower Debt/Equity is better)
    df['score_health'] = df['fin_debt_to_equity'].apply(lambda x: 1 - min(x, 300)/300)
    
    # Composite Target Score
    df['target_score'] = (
        0.30 * df['score_valuation'] + 
        0.25 * df['score_profitability'] + 
        0.25 * df['score_growth'] + 
        0.20 * df['score_health']
    )
    
    # Save processed data
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    filename = f"feature_matrix_real_{timestamp}.csv"
    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    
    print(f"Saved real data to: {output_path}")
    return df

if __name__ == "__main__":
    df = fetch_and_process_real_data(companies_per_sector=2) # Start small to test
