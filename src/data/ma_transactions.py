"""
M&A Transaction Data Fetcher

Acquires historical M&A transaction data from public sources:
- SEC 8-K filings with M&A announcements
- Wikipedia lists of mergers and acquisitions
- Financial news archives (future)
"""
import json
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any

import requests
from bs4 import BeautifulSoup
from ratelimit import limits, sleep_and_retry

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import RAW_DATA_DIR

logger = logging.getLogger(__name__)


class MATransactionFetcher:
    """
    Fetches and parses M&A transaction data from multiple sources.
    
    Primary sources:
    - SEC 8-K filings (official announcements)
    - Wikipedia M&A lists (historical context)
    - FDIC failed bank acquisitions
    """
    
    WIKIPEDIA_MA_PAGES = [
        "List_of_largest_mergers_and_acquisitions",
        "List_of_largest_technology_company_acquisitions",
        "List_of_largest_pharmaceutical_mergers_and_acquisitions",
        "List_of_largest_media_and_entertainment_mergers_and_acquisitions"
    ]
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "MA-Target-Identifier/1.0 (Educational Project)"
        })
        self.cache_dir = RAW_DATA_DIR / "ma_transactions"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.transactions = []
        
    @sleep_and_retry
    @limits(calls=2, period=1)
    def _make_request(self, url: str) -> Optional[str]:
        """Rate-limited request returning HTML content."""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return response.text
        except requests.exceptions.RequestException as e:
            logger.error(f"Request failed: {url} - {e}")
            return None
    
    def fetch_wikipedia_ma_list(self, page_title: str) -> List[Dict[str, Any]]:
        """
        Fetch and parse M&A transactions from Wikipedia list pages.
        
        Args:
            page_title: Wikipedia page title (without URL prefix)
            
        Returns:
            List of transaction dicts with deal details
        """
        url = f"https://en.wikipedia.org/wiki/{page_title}"
        html = self._make_request(url)
        
        if not html:
            return []
            
        soup = BeautifulSoup(html, 'html.parser')
        transactions = []
        
        # Find all tables (most lists are in tables)
        tables = soup.find_all('table', class_='wikitable')
        
        for table in tables:
            headers = []
            header_row = table.find('tr')
            if header_row:
                headers = [th.get_text(strip=True).lower() for th in header_row.find_all(['th', 'td'])]
            
            # Skip tables that don't look like M&A data
            if not any(h in ' '.join(headers) for h in ['acquirer', 'target', 'buyer', 'acquired']):
                continue
                
            rows = table.find_all('tr')[1:]  # Skip header
            
            for row in rows:
                cells = row.find_all(['td', 'th'])
                if len(cells) < 3:
                    continue
                    
                # Try to extract transaction data
                # Structure varies by page, so we use heuristics
                transaction = self._parse_wiki_row(headers, cells)
                if transaction:
                    transaction["source"] = f"wikipedia:{page_title}"
                    transactions.append(transaction)
                    
        logger.info(f"Extracted {len(transactions)} transactions from {page_title}")
        return transactions
    
    def _parse_wiki_row(self, headers: List[str], cells) -> Optional[Dict[str, Any]]:
        """Parse a Wikipedia table row into transaction data."""
        if len(cells) < 3:
            return None
            
        transaction = {}
        
        for i, (header, cell) in enumerate(zip(headers, cells)):
            text = cell.get_text(strip=True)
            
            # Link extraction for company names
            link = cell.find('a')
            if link:
                company_name = link.get_text(strip=True)
            else:
                company_name = text
                
            # Map common header patterns to standard fields
            if any(h in header for h in ['acquir', 'buyer', 'purchaser']):
                transaction['acquirer'] = company_name
            elif any(h in header for h in ['target', 'acquired', 'company', 'seller']):
                if 'acquirer' not in header:
                    transaction['target'] = company_name
            elif any(h in header for h in ['value', 'price', 'amount', 'deal']):
                transaction['deal_value'] = self._parse_value(text)
                transaction['deal_value_raw'] = text
            elif any(h in header for h in ['date', 'year', 'announced']):
                transaction['date'] = self._parse_date(text)
                transaction['date_raw'] = text
            elif any(h in header for h in ['industry', 'sector']):
                transaction['sector'] = text
                
        # Validate minimum required fields
        if transaction.get('acquirer') and transaction.get('target'):
            return transaction
        return None
    
    def _parse_value(self, text: str) -> Optional[float]:
        """Parse deal value from text (handles billions, millions, etc.)."""
        if not text:
            return None
            
        text = text.replace(',', '').replace('$', '').strip()
        
        # Match patterns like "67.0 billion", "500 million", "1.2B"
        patterns = [
            (r'([\d.]+)\s*(?:billion|B)', 1_000_000_000),
            (r'([\d.]+)\s*(?:million|M)', 1_000_000),
            (r'([\d.]+)\s*(?:thousand|K)', 1_000),
            (r'([\d.]+)', 1)
        ]
        
        for pattern, multiplier in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1)) * multiplier
                    return value
                except ValueError:
                    continue
                    
        return None
    
    def _parse_date(self, text: str) -> Optional[str]:
        """Parse date from various formats."""
        if not text:
            return None
            
        # Try common date patterns
        patterns = [
            r'(\d{4})',  # Just year
            r'(\w+\s+\d{1,2},?\s+\d{4})',  # Month Day, Year
            r'(\d{1,2}/\d{1,2}/\d{4})',  # MM/DD/YYYY
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
                
        return text[:20] if len(text) > 20 else text
    
    def fetch_all_wikipedia_lists(self) -> List[Dict[str, Any]]:
        """Fetch transactions from all known Wikipedia M&A lists."""
        all_transactions = []
        
        for page in self.WIKIPEDIA_MA_PAGES:
            transactions = self.fetch_wikipedia_ma_list(page)
            all_transactions.extend(transactions)
            
        # Deduplicate by acquirer + target + approximate date
        seen = set()
        unique_transactions = []
        
        for t in all_transactions:
            key = (
                t.get('acquirer', '').lower()[:20],
                t.get('target', '').lower()[:20],
                str(t.get('date', ''))[:4]
            )
            if key not in seen:
                seen.add(key)
                unique_transactions.append(t)
                
        logger.info(f"Total unique transactions: {len(unique_transactions)}")
        self.transactions = unique_transactions
        return unique_transactions
    
    def fetch_tech_acquisitions(self) -> List[Dict[str, Any]]:
        """
        Fetch technology company acquisitions with additional detail.
        
        Focuses on major tech acquirers:
        - Alphabet/Google
        - Microsoft
        - Amazon
        - Meta/Facebook  
        - Apple
        """
        tech_companies = [
            "List_of_mergers_and_acquisitions_by_Alphabet",
            "List_of_mergers_and_acquisitions_by_Microsoft",
            "List_of_mergers_and_acquisitions_by_Amazon",
            "List_of_mergers_and_acquisitions_by_Meta_Platforms",
            "List_of_mergers_and_acquisitions_by_Apple"
        ]
        
        all_transactions = []
        
        for page in tech_companies:
            transactions = self.fetch_wikipedia_ma_list(page)
            for t in transactions:
                t['category'] = 'technology'
            all_transactions.extend(transactions)
            
        return all_transactions
    
    def create_sample_dataset(self) -> List[Dict[str, Any]]:
        """
        Create a curated sample dataset of notable M&A transactions.
        
        Useful for initial model development and testing.
        """
        sample_transactions = [
            {
                "acquirer": "Microsoft",
                "target": "Activision Blizzard",
                "deal_value": 68_700_000_000,
                "date": "2022-01-18",
                "sector": "Gaming",
                "status": "Completed",
                "acquirer_ticker": "MSFT",
                "target_ticker": "ATVI"
            },
            {
                "acquirer": "Broadcom",
                "target": "VMware",
                "deal_value": 61_000_000_000,
                "date": "2022-05-26",
                "sector": "Technology",
                "status": "Completed",
                "acquirer_ticker": "AVGO",
                "target_ticker": "VMW"
            },
            {
                "acquirer": "Amazon",
                "target": "MGM",
                "deal_value": 8_450_000_000,
                "date": "2021-05-26",
                "sector": "Entertainment",
                "status": "Completed",
                "acquirer_ticker": "AMZN",
                "target_ticker": "MGM"
            },
            {
                "acquirer": "Salesforce",
                "target": "Slack",
                "deal_value": 27_700_000_000,
                "date": "2020-12-01",
                "sector": "Software",
                "status": "Completed",
                "acquirer_ticker": "CRM",
                "target_ticker": "WORK"
            },
            {
                "acquirer": "NVIDIA",
                "target": "ARM",
                "deal_value": 40_000_000_000,
                "date": "2020-09-13",
                "sector": "Semiconductors",
                "status": "Failed",
                "acquirer_ticker": "NVDA",
                "target_ticker": None
            },
            {
                "acquirer": "AMD",
                "target": "Xilinx",
                "deal_value": 35_000_000_000,
                "date": "2020-10-27",
                "sector": "Semiconductors",
                "status": "Completed",
                "acquirer_ticker": "AMD",
                "target_ticker": "XLNX"
            },
            {
                "acquirer": "Intuit",
                "target": "Mailchimp",
                "deal_value": 12_000_000_000,
                "date": "2021-09-13",
                "sector": "Software",
                "status": "Completed",
                "acquirer_ticker": "INTU",
                "target_ticker": None
            },
            {
                "acquirer": "Oracle",
                "target": "Cerner",
                "deal_value": 28_300_000_000,
                "date": "2021-12-20",
                "sector": "Healthcare IT",
                "status": "Completed",
                "acquirer_ticker": "ORCL",
                "target_ticker": "CERN"
            },
            {
                "acquirer": "Adobe",
                "target": "Figma",
                "deal_value": 20_000_000_000,
                "date": "2022-09-15",
                "sector": "Design Software",
                "status": "Failed",
                "acquirer_ticker": "ADBE",
                "target_ticker": None
            },
            {
                "acquirer": "Visa",
                "target": "Plaid",
                "deal_value": 5_300_000_000,
                "date": "2020-01-13",
                "sector": "Fintech",
                "status": "Failed",
                "acquirer_ticker": "V",
                "target_ticker": None
            },
            {
                "acquirer": "PayPal",
                "target": "Honey",
                "deal_value": 4_000_000_000,
                "date": "2019-11-20",
                "sector": "E-commerce",
                "status": "Completed",
                "acquirer_ticker": "PYPL",
                "target_ticker": None
            },
            {
                "acquirer": "Walmart",
                "target": "Jet.com",
                "deal_value": 3_300_000_000,
                "date": "2016-08-08",
                "sector": "E-commerce",
                "status": "Completed",
                "acquirer_ticker": "WMT",
                "target_ticker": None
            },
            {
                "acquirer": "Facebook",
                "target": "WhatsApp",
                "deal_value": 19_000_000_000,
                "date": "2014-02-19",
                "sector": "Social Media",
                "status": "Completed",
                "acquirer_ticker": "META",
                "target_ticker": None
            },
            {
                "acquirer": "Microsoft",
                "target": "LinkedIn",
                "deal_value": 26_200_000_000,
                "date": "2016-06-13",
                "sector": "Social Media",
                "status": "Completed",
                "acquirer_ticker": "MSFT",
                "target_ticker": "LNKD"
            },
            {
                "acquirer": "Alphabet",
                "target": "Fitbit",
                "deal_value": 2_100_000_000,
                "date": "2019-11-01",
                "sector": "Wearables",
                "status": "Completed",
                "acquirer_ticker": "GOOGL",
                "target_ticker": "FIT"
            }
        ]
        
        # Cache sample dataset
        cache_file = self.cache_dir / "sample_transactions.json"
        with open(cache_file, 'w') as f:
            json.dump(sample_transactions, f, indent=2)
            
        return sample_transactions
    
    def save_transactions(self, filename: str = "all_transactions.json"):
        """Save collected transactions to cache."""
        cache_file = self.cache_dir / filename
        with open(cache_file, 'w') as f:
            json.dump(self.transactions, f, indent=2, default=str)
        logger.info(f"Saved {len(self.transactions)} transactions to {cache_file}")
        
    def load_transactions(self, filename: str = "all_transactions.json") -> List[Dict]:
        """Load transactions from cache."""
        cache_file = self.cache_dir / filename
        if cache_file.exists():
            with open(cache_file, 'r') as f:
                self.transactions = json.load(f)
            return self.transactions
        return []


def main():
    """Test M&A transaction fetcher."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fetch M&A transaction data")
    parser.add_argument("--wikipedia", action="store_true", help="Fetch from Wikipedia")
    parser.add_argument("--tech", action="store_true", help="Fetch tech acquisitions")
    parser.add_argument("--sample", action="store_true", help="Create sample dataset")
    parser.add_argument("--all", action="store_true", help="Fetch all sources")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    fetcher = MATransactionFetcher()
    
    if args.sample or args.all:
        sample = fetcher.create_sample_dataset()
        print(f"Created sample dataset with {len(sample)} transactions")
        print(json.dumps(sample[:3], indent=2))
        
    if args.wikipedia or args.all:
        transactions = fetcher.fetch_all_wikipedia_lists()
        print(f"Fetched {len(transactions)} Wikipedia transactions")
        fetcher.save_transactions()
        
    if args.tech or args.all:
        tech = fetcher.fetch_tech_acquisitions()
        print(f"Fetched {len(tech)} tech acquisitions")


if __name__ == "__main__":
    main()
