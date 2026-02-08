"""
Yahoo Finance Data Fetcher (using yfinance library)

Retrieves stock prices, financial statements, and company profiles
using the yfinance library for reliable Yahoo Finance access.
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any

import yfinance as yf

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import RAW_DATA_DIR

logger = logging.getLogger(__name__)


class YahooFinanceFetcher:
    """
    Fetches financial data from Yahoo Finance using yfinance library.
    
    Provides:
    - Historical price data
    - Financial statements (Income, Balance Sheet, Cash Flow)
    - Company profile and sector classification
    - Key statistics and valuation ratios
    """
    
    def __init__(self):
        self.cache_dir = RAW_DATA_DIR / "yahoo_finance"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def get_quote(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get current quote and key statistics.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with price, volume, market cap, P/E, etc.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            if not info or info.get('regularMarketPrice') is None:
                logger.warning(f"No data found for {ticker}")
                return None
            
            return {
                "ticker": ticker.upper(),
                "name": info.get("longName") or info.get("shortName"),
                "price": info.get("regularMarketPrice") or info.get("currentPrice"),
                "previous_close": info.get("regularMarketPreviousClose") or info.get("previousClose"),
                "open": info.get("regularMarketOpen") or info.get("open"),
                "day_high": info.get("regularMarketDayHigh") or info.get("dayHigh"),
                "day_low": info.get("regularMarketDayLow") or info.get("dayLow"),
                "volume": info.get("regularMarketVolume") or info.get("volume"),
                "avg_volume": info.get("averageVolume"),
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "eps": info.get("trailingEps"),
                "dividend_yield": info.get("dividendYield"),
                "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
                "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
                "fifty_day_avg": info.get("fiftyDayAverage"),
                "two_hundred_day_avg": info.get("twoHundredDayAverage"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "exchange": info.get("exchange"),
                "currency": info.get("currency"),
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error fetching quote for {ticker}: {e}")
            return None
    
    def get_historical_prices(
        self,
        ticker: str,
        period: str = "5y",
        interval: str = "1d"
    ) -> Optional[List[Dict[str, Any]]]:
        """
        Get historical price data.
        
        Args:
            ticker: Stock ticker symbol
            period: Time period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, max)
            interval: Data interval (1d, 1wk, 1mo)
            
        Returns:
            List of OHLCV data points
        """
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period, interval=interval)
            
            if hist.empty:
                return None
                
            prices = []
            for date, row in hist.iterrows():
                prices.append({
                    "date": date.strftime("%Y-%m-%d"),
                    "open": row.get("Open"),
                    "high": row.get("High"),
                    "low": row.get("Low"),
                    "close": row.get("Close"),
                    "volume": row.get("Volume")
                })
                
            return prices
        except Exception as e:
            logger.error(f"Error fetching history for {ticker}: {e}")
            return None
    
    def get_financials(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get financial statements (Income, Balance Sheet, Cash Flow).
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with annual and quarterly financial statements
        """
        try:
            stock = yf.Ticker(ticker)
            
            def df_to_list(df):
                if df is None or df.empty:
                    return []
                records = []
                for col in df.columns:
                    record = {"endDate": col.strftime("%Y-%m-%d") if hasattr(col, 'strftime') else str(col)}
                    for idx, val in df[col].items():
                        if val is not None and str(val) != 'nan':
                            record[str(idx)] = float(val) if isinstance(val, (int, float)) else val
                    records.append(record)
                return records
            
            financials = {
                "ticker": ticker.upper(),
                "income_statement_annual": df_to_list(stock.income_stmt),
                "income_statement_quarterly": df_to_list(stock.quarterly_income_stmt),
                "balance_sheet_annual": df_to_list(stock.balance_sheet),
                "balance_sheet_quarterly": df_to_list(stock.quarterly_balance_sheet),
                "cash_flow_annual": df_to_list(stock.cashflow),
                "cash_flow_quarterly": df_to_list(stock.quarterly_cashflow),
                "fetched_at": datetime.now().isoformat()
            }
            
            return financials
        except Exception as e:
            logger.error(f"Error fetching financials for {ticker}: {e}")
            return None
    
    def get_key_statistics(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get key statistics and valuation metrics.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with valuation ratios, profitability metrics, etc.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            if not info:
                return None
            
            stats = {
                "ticker": ticker.upper(),
                
                # Valuation
                "enterprise_value": info.get("enterpriseValue"),
                "forward_pe": info.get("forwardPE"),
                "peg_ratio": info.get("pegRatio"),
                "price_to_book": info.get("priceToBook"),
                "enterprise_to_revenue": info.get("enterpriseToRevenue"),
                "enterprise_to_ebitda": info.get("enterpriseToEbitda"),
                
                # Profitability
                "profit_margin": info.get("profitMargins"),
                "operating_margin": info.get("operatingMargins"),
                "gross_margin": info.get("grossMargins"),
                "return_on_assets": info.get("returnOnAssets"),
                "return_on_equity": info.get("returnOnEquity"),
                
                # Growth
                "revenue_growth": info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                
                # Financial Health
                "current_ratio": info.get("currentRatio"),
                "debt_to_equity": info.get("debtToEquity"),
                "total_debt": info.get("totalDebt"),
                "total_cash": info.get("totalCash"),
                "free_cash_flow": info.get("freeCashflow"),
                "operating_cash_flow": info.get("operatingCashflow"),
                
                # Per Share Data
                "revenue_per_share": info.get("revenuePerShare"),
                "book_value": info.get("bookValue"),
                
                # Shares
                "shares_outstanding": info.get("sharesOutstanding"),
                "float_shares": info.get("floatShares"),
                "held_by_institutions": info.get("heldPercentInstitutions"),
                "held_by_insiders": info.get("heldPercentInsiders"),
                "short_ratio": info.get("shortRatio"),
                
                # Dividends
                "dividend_rate": info.get("dividendRate"),
                "dividend_yield": info.get("dividendYield"),
                "payout_ratio": info.get("payoutRatio"),
                
                "fetched_at": datetime.now().isoformat()
            }
            
            return stats
        except Exception as e:
            logger.error(f"Error fetching stats for {ticker}: {e}")
            return None
    
    def get_company_profile(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get company profile and business description.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with sector, industry, description, officers, etc.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            if not info:
                return None
            
            return {
                "ticker": ticker.upper(),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "description": info.get("longBusinessSummary"),
                "website": info.get("website"),
                "employees": info.get("fullTimeEmployees"),
                "city": info.get("city"),
                "state": info.get("state"),
                "country": info.get("country"),
                "fetched_at": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error fetching profile for {ticker}: {e}")
            return None
    
    def get_institutional_holders(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get top institutional holders.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with institutional holders and breakdown
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            holders_df = stock.institutional_holders
            
            holders = []
            if holders_df is not None and not holders_df.empty:
                for _, row in holders_df.head(10).iterrows():
                    holders.append({
                        "organization": row.get("Holder"),
                        "shares": row.get("Shares"),
                        "value": row.get("Value"),
                        "pct_held": row.get("% Out"),
                        "report_date": str(row.get("Date Reported")) if row.get("Date Reported") else None
                    })
            
            return {
                "ticker": ticker.upper(),
                "holders": holders,
                "breakdown": {
                    "institutions_pct": info.get("heldPercentInstitutions"),
                    "insiders_pct": info.get("heldPercentInsiders"),
                    "institutions_count": info.get("institutionsCount")
                },
                "fetched_at": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error fetching holders for {ticker}: {e}")
            return None
    
    def fetch_all_data(self, ticker: str) -> Dict[str, Any]:
        """
        Fetch all available data for a ticker.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with all data (quote, financials, stats, profile, holders)
        """
        logger.info(f"Fetching all data for {ticker}")
        
        all_data = {
            "ticker": ticker.upper(),
            "quote": self.get_quote(ticker),
            "key_statistics": self.get_key_statistics(ticker),
            "profile": self.get_company_profile(ticker),
            "financials": self.get_financials(ticker),
            "holders": self.get_institutional_holders(ticker),
            "fetched_at": datetime.now().isoformat()
        }
        
        # Cache complete data
        cache_file = self.cache_dir / f"{ticker.upper()}_complete.json"
        with open(cache_file, 'w') as f:
            json.dump(all_data, f, indent=2, default=str)
            
        return all_data


def main():
    """Test Yahoo Finance fetcher."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fetch Yahoo Finance data")
    parser.add_argument("--ticker", "-t", required=True, help="Stock ticker")
    parser.add_argument("--quote", action="store_true", help="Get quote")
    parser.add_argument("--stats", action="store_true", help="Get key statistics")
    parser.add_argument("--profile", action="store_true", help="Get company profile")
    parser.add_argument("--financials", action="store_true", help="Get financials")
    parser.add_argument("--all", action="store_true", help="Get all data")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    fetcher = YahooFinanceFetcher()
    
    if args.quote:
        data = fetcher.get_quote(args.ticker)
        print(json.dumps(data, indent=2))
        
    if args.stats:
        data = fetcher.get_key_statistics(args.ticker)
        print(json.dumps(data, indent=2))
        
    if args.profile:
        data = fetcher.get_company_profile(args.ticker)
        print(json.dumps(data, indent=2))
        
    if args.financials:
        data = fetcher.get_financials(args.ticker)
        print(json.dumps(data, indent=2))
        
    if args.all:
        data = fetcher.fetch_all_data(args.ticker)
        print(json.dumps(data, indent=2, default=str))


if __name__ == "__main__":
    main()
