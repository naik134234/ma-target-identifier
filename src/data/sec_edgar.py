"""
SEC EDGAR Data Fetcher

Retrieves company filings (10-K, 10-Q, 8-K) from SEC EDGAR database.
Parses XBRL data for standardized financial statements.
"""
import json
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any

import requests
from ratelimit import limits, sleep_and_retry

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import (
    SEC_EDGAR_API_URL,
    SEC_USER_AGENT,
    SEC_RATE_LIMIT,
    RAW_DATA_DIR
)

logger = logging.getLogger(__name__)


class SECEdgarFetcher:
    """
    Fetches and parses SEC EDGAR filings.
    
    Supports:
    - 10-K Annual Reports
    - 10-Q Quarterly Reports  
    - 8-K Current Reports (M&A announcements)
    - DEF 14A Proxy Statements
    """
    
    FILING_TYPES = {
        "10-K": "Annual Report",
        "10-Q": "Quarterly Report",
        "8-K": "Current Report",
        "DEF 14A": "Proxy Statement"
    }
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": SEC_USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json"
        })
        self.cache_dir = RAW_DATA_DIR / "sec_edgar"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    @sleep_and_retry
    @limits(calls=SEC_RATE_LIMIT, period=1)
    def _make_request(self, url: str) -> Optional[Dict]:
        """Rate-limited API request."""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"SEC EDGAR request failed: {url} - {e}")
            return None
    
    def get_cik(self, ticker: str) -> Optional[str]:
        """
        Get CIK (Central Index Key) for a ticker symbol.
        
        Args:
            ticker: Stock ticker symbol (e.g., 'AAPL')
            
        Returns:
            10-digit CIK string or None if not found
        """
        url = f"{SEC_EDGAR_API_URL}/submissions/CIK{ticker.upper()}.json"
        
        # First try ticker lookup via company tickers file
        tickers_url = f"{SEC_EDGAR_API_URL}/company_tickers.json"
        data = self._make_request(tickers_url)
        
        if data:
            for entry in data.values():
                if entry.get("ticker", "").upper() == ticker.upper():
                    cik = str(entry["cik_str"]).zfill(10)
                    logger.info(f"Found CIK {cik} for {ticker}")
                    return cik
        
        logger.warning(f"Could not find CIK for ticker {ticker}")
        return None
    
    def get_company_info(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Fetch basic company information from SEC.
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with company name, CIK, SIC code, fiscal year end, etc.
        """
        cik = self.get_cik(ticker)
        if not cik:
            return None
            
        url = f"{SEC_EDGAR_API_URL}/submissions/CIK{cik}.json"
        data = self._make_request(url)
        
        if not data:
            return None
            
        return {
            "cik": cik,
            "ticker": ticker.upper(),
            "name": data.get("name"),
            "sic": data.get("sic"),
            "sic_description": data.get("sicDescription"),
            "fiscal_year_end": data.get("fiscalYearEnd"),
            "state": data.get("stateOfIncorporation"),
            "exchange": data.get("exchanges", [None])[0]
        }
    
    def get_filings(
        self,
        ticker: str,
        filing_type: str = "10-K",
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get recent filings for a company.
        
        Args:
            ticker: Stock ticker symbol
            filing_type: Type of filing (10-K, 10-Q, 8-K)
            limit: Maximum number of filings to return
            
        Returns:
            List of filing metadata dicts
        """
        cik = self.get_cik(ticker)
        if not cik:
            return []
            
        url = f"{SEC_EDGAR_API_URL}/submissions/CIK{cik}.json"
        data = self._make_request(url)
        
        if not data or "filings" not in data:
            return []
            
        recent = data["filings"]["recent"]
        filings = []
        
        for i, form in enumerate(recent.get("form", [])):
            if form == filing_type and len(filings) < limit:
                filings.append({
                    "accession_number": recent["accessionNumber"][i],
                    "filing_date": recent["filingDate"][i],
                    "report_date": recent.get("reportDate", [None] * len(recent["form"]))[i],
                    "form": form,
                    "primary_document": recent["primaryDocument"][i],
                    "description": recent.get("primaryDocDescription", [None] * len(recent["form"]))[i]
                })
                
        return filings
    
    def get_company_facts(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get XBRL company facts (standardized financial data).
        
        This provides structured financial statement data including:
        - Assets, Liabilities, Equity
        - Revenue, Net Income, EPS
        - Cash flows
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with XBRL facts organized by taxonomy
        """
        cik = self.get_cik(ticker)
        if not cik:
            return None
            
        url = f"{SEC_EDGAR_API_URL}/api/xbrl/companyfacts/CIK{cik}.json"
        data = self._make_request(url)
        
        if not data:
            return None
            
        # Cache the raw data
        cache_file = self.cache_dir / f"{ticker.upper()}_facts.json"
        with open(cache_file, 'w') as f:
            json.dump(data, f, indent=2)
            
        return data
    
    def extract_financial_metrics(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Extract key financial metrics from XBRL facts.
        
        Returns standardized metrics for feature engineering:
        - Total Assets, Total Liabilities, Stockholders Equity
        - Revenues, Net Income, EPS
        - Operating Cash Flow
        
        Args:
            ticker: Stock ticker symbol
            
        Returns:
            Dict with latest values for key metrics
        """
        facts = self.get_company_facts(ticker)
        if not facts:
            return None
            
        metrics = {}
        us_gaap = facts.get("facts", {}).get("us-gaap", {})
        
        # Key XBRL concepts to extract
        concepts = {
            "Assets": "total_assets",
            "Liabilities": "total_liabilities", 
            "StockholdersEquity": "stockholders_equity",
            "Revenues": "revenues",
            "NetIncomeLoss": "net_income",
            "EarningsPerShareBasic": "eps_basic",
            "EarningsPerShareDiluted": "eps_diluted",
            "OperatingIncomeLoss": "operating_income",
            "CashAndCashEquivalentsAtCarryingValue": "cash",
            "LongTermDebt": "long_term_debt",
            "CommonStockSharesOutstanding": "shares_outstanding"
        }
        
        for xbrl_concept, metric_name in concepts.items():
            concept_data = us_gaap.get(xbrl_concept, {})
            units = concept_data.get("units", {})
            
            # Get USD values (or shares for share counts)
            values = units.get("USD", units.get("shares", []))
            
            if values:
                # Get most recent annual value (10-K)
                annual_values = [
                    v for v in values 
                    if v.get("form") == "10-K" and "frame" not in v
                ]
                
                if annual_values:
                    # Sort by end date and get most recent
                    annual_values.sort(key=lambda x: x.get("end", ""), reverse=True)
                    latest = annual_values[0]
                    metrics[metric_name] = {
                        "value": latest.get("val"),
                        "end_date": latest.get("end"),
                        "filed": latest.get("filed")
                    }
                    
        return metrics
    
    def get_8k_ma_filings(self, ticker: str, limit: int = 20) -> List[Dict[str, Any]]:
        """
        Get 8-K filings that may contain M&A announcements.
        
        Filters for Item 1.01 (Material Agreement) and Item 2.01 (Acquisition/Disposition)
        
        Args:
            ticker: Stock ticker symbol
            limit: Maximum filings to check
            
        Returns:
            List of 8-K filings with M&A-related items
        """
        filings = self.get_filings(ticker, filing_type="8-K", limit=limit)
        
        ma_filings = []
        for filing in filings:
            # We would need to download and parse the 8-K to check items
            # For now, return all 8-Ks for manual review
            ma_filings.append({
                **filing,
                "potential_ma": True  # Flag for further analysis
            })
            
        return ma_filings


def main():
    """Test SEC EDGAR fetcher."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fetch SEC EDGAR data")
    parser.add_argument("--ticker", "-t", required=True, help="Stock ticker")
    parser.add_argument("--info", action="store_true", help="Get company info")
    parser.add_argument("--filings", action="store_true", help="Get recent filings")
    parser.add_argument("--metrics", action="store_true", help="Get financial metrics")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    fetcher = SECEdgarFetcher()
    
    if args.info:
        info = fetcher.get_company_info(args.ticker)
        print(json.dumps(info, indent=2))
        
    if args.filings:
        filings = fetcher.get_filings(args.ticker)
        print(json.dumps(filings, indent=2))
        
    if args.metrics:
        metrics = fetcher.extract_financial_metrics(args.ticker)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
