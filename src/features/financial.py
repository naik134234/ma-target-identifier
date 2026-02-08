"""
Financial Feature Engineering

Computes financial ratios and metrics for M&A target identification:
- Profitability ratios (ROE, ROA, margins)
- Valuation multiples (P/E, P/B, EV/EBITDA)  
- Growth metrics
- Leverage ratios
- Efficiency metrics
"""
import logging
from datetime import datetime
from typing import Optional, Dict, List, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FinancialFeatures:
    """
    Computes financial features for target identification.
    
    Features grouped by category:
    - Profitability (8 features)
    - Valuation (8 features)
    - Growth (6 features)
    - Leverage (5 features)
    - Efficiency (4 features)
    - Size (3 features)
    """
    
    def __init__(self):
        self.feature_names = []
        
    def compute_all_features(self, data: Dict[str, Any]) -> Dict[str, float]:
        """
        Compute all financial features from company data.
        
        Args:
            data: Dict with financial data (from Yahoo Finance or SEC EDGAR)
            
        Returns:
            Dict of feature name -> value
        """
        features = {}
        
        # Profitability features
        features.update(self._compute_profitability_features(data))
        
        # Valuation features
        features.update(self._compute_valuation_features(data))
        
        # Growth features
        features.update(self._compute_growth_features(data))
        
        # Leverage features
        features.update(self._compute_leverage_features(data))
        
        # Efficiency features
        features.update(self._compute_efficiency_features(data))
        
        # Size features
        features.update(self._compute_size_features(data))
        
        self.feature_names = list(features.keys())
        return features
    
    def _compute_profitability_features(self, data: Dict) -> Dict[str, float]:
        """Compute profitability ratios."""
        features = {}
        
        # Get from key_statistics or compute from financials
        stats = data.get('key_statistics', {}) or {}
        
        features['gross_margin'] = self._safe_get(stats, 'gross_margin')
        features['operating_margin'] = self._safe_get(stats, 'operating_margin') 
        features['profit_margin'] = self._safe_get(stats, 'profit_margin')
        features['return_on_assets'] = self._safe_get(stats, 'return_on_assets')
        features['return_on_equity'] = self._safe_get(stats, 'return_on_equity')
        
        # Operating income to assets (efficiency of asset use)
        operating_income = self._safe_get(stats, 'operating_cash_flow')
        total_assets = self._get_balance_sheet_item(data, 'totalAssets')
        if operating_income and total_assets and total_assets > 0:
            features['operating_roa'] = operating_income / total_assets
        else:
            features['operating_roa'] = None
            
        # Free cash flow margin
        free_cf = self._safe_get(stats, 'free_cash_flow')
        revenue = self._get_income_item(data, 'totalRevenue')
        if free_cf and revenue and revenue > 0:
            features['fcf_margin'] = free_cf / revenue
        else:
            features['fcf_margin'] = None
            
        # EBITDA margin (if available)
        features['ebitda_margin'] = self._compute_ebitda_margin(data)
        
        return features
    
    def _compute_valuation_features(self, data: Dict) -> Dict[str, float]:
        """Compute valuation multiples."""
        features = {}
        
        stats = data.get('key_statistics', {}) or {}
        quote = data.get('quote', {}) or {}
        
        features['pe_ratio'] = self._safe_get(quote, 'pe_ratio') or self._safe_get(stats, 'pe_ratio')
        features['forward_pe'] = self._safe_get(stats, 'forward_pe')
        features['peg_ratio'] = self._safe_get(stats, 'peg_ratio')
        features['price_to_book'] = self._safe_get(stats, 'price_to_book')
        features['ev_to_revenue'] = self._safe_get(stats, 'enterprise_to_revenue')
        features['ev_to_ebitda'] = self._safe_get(stats, 'enterprise_to_ebitda')
        
        # Price to sales
        market_cap = self._safe_get(quote, 'market_cap')
        revenue = self._get_income_item(data, 'totalRevenue')
        if market_cap and revenue and revenue > 0:
            features['price_to_sales'] = market_cap / revenue
        else:
            features['price_to_sales'] = None
            
        # Price to free cash flow
        free_cf = self._safe_get(stats, 'free_cash_flow')
        if market_cap and free_cf and free_cf > 0:
            features['price_to_fcf'] = market_cap / free_cf
        else:
            features['price_to_fcf'] = None
            
        return features
    
    def _compute_growth_features(self, data: Dict) -> Dict[str, float]:
        """Compute growth metrics."""
        features = {}
        
        stats = data.get('key_statistics', {}) or {}
        
        features['revenue_growth'] = self._safe_get(stats, 'revenue_growth')
        features['earnings_growth'] = self._safe_get(stats, 'earnings_growth')
        
        # Compute historical growth from financials if available
        financials = data.get('financials', {}) or {}
        
        # Revenue CAGR (3 year)
        income_annual = financials.get('income_statement_annual', [])
        if len(income_annual) >= 3:
            revenues = [self._safe_get(stmt, 'totalRevenue') for stmt in income_annual[:3]]
            features['revenue_cagr_3y'] = self._compute_cagr(revenues)
        else:
            features['revenue_cagr_3y'] = None
            
        # Earnings CAGR (3 year)  
        if len(income_annual) >= 3:
            earnings = [self._safe_get(stmt, 'netIncome') for stmt in income_annual[:3]]
            features['earnings_cagr_3y'] = self._compute_cagr(earnings)
        else:
            features['earnings_cagr_3y'] = None
            
        # Book value growth
        balance_annual = financials.get('balance_sheet_annual', [])
        if len(balance_annual) >= 2:
            equity_now = self._safe_get(balance_annual[0], 'totalStockholderEquity')
            equity_prev = self._safe_get(balance_annual[1], 'totalStockholderEquity')
            if equity_now and equity_prev and equity_prev > 0:
                features['book_value_growth'] = (equity_now - equity_prev) / equity_prev
            else:
                features['book_value_growth'] = None
        else:
            features['book_value_growth'] = None
            
        # Asset growth
        if len(balance_annual) >= 2:
            assets_now = self._safe_get(balance_annual[0], 'totalAssets')
            assets_prev = self._safe_get(balance_annual[1], 'totalAssets')
            if assets_now and assets_prev and assets_prev > 0:
                features['asset_growth'] = (assets_now - assets_prev) / assets_prev
            else:
                features['asset_growth'] = None
        else:
            features['asset_growth'] = None
            
        return features
    
    def _compute_leverage_features(self, data: Dict) -> Dict[str, float]:
        """Compute leverage ratios."""
        features = {}
        
        stats = data.get('key_statistics', {}) or {}
        
        features['debt_to_equity'] = self._safe_get(stats, 'debt_to_equity')
        features['current_ratio'] = self._safe_get(stats, 'current_ratio')
        
        # Additional leverage metrics from balance sheet
        total_debt = self._safe_get(stats, 'total_debt')
        total_cash = self._safe_get(stats, 'total_cash')
        
        # Net debt
        if total_debt is not None and total_cash is not None:
            features['net_debt'] = total_debt - total_cash
        else:
            features['net_debt'] = None
            
        # Net debt to EBITDA (rough estimate)
        ev_to_ebitda = self._safe_get(stats, 'enterprise_to_ebitda')
        enterprise_value = self._safe_get(stats, 'enterprise_value')
        if ev_to_ebitda and enterprise_value and ev_to_ebitda > 0:
            ebitda = enterprise_value / ev_to_ebitda
            if features['net_debt'] is not None and ebitda > 0:
                features['net_debt_to_ebitda'] = features['net_debt'] / ebitda
            else:
                features['net_debt_to_ebitda'] = None
        else:
            features['net_debt_to_ebitda'] = None
            
        # Interest coverage (if we have operating income and interest expense)
        features['interest_coverage'] = None  # Would need detailed financials
        
        return features
    
    def _compute_efficiency_features(self, data: Dict) -> Dict[str, float]:
        """Compute efficiency ratios."""
        features = {}
        
        stats = data.get('key_statistics', {}) or {}
        
        # Asset turnover
        revenue = self._get_income_item(data, 'totalRevenue')
        total_assets = self._get_balance_sheet_item(data, 'totalAssets')
        if revenue and total_assets and total_assets > 0:
            features['asset_turnover'] = revenue / total_assets
        else:
            features['asset_turnover'] = None
            
        # Revenue per employee
        quote = data.get('quote', {}) or {}
        profile = data.get('profile', {}) or {}
        employees = self._safe_get(profile, 'employees')
        if revenue and employees and employees > 0:
            features['revenue_per_employee'] = revenue / employees
        else:
            features['revenue_per_employee'] = None
            
        # Cash conversion cycle (simplified - would need AR, inventory, AP data)
        features['cash_conversion'] = None
        
        # Operating efficiency
        operating_cf = self._safe_get(stats, 'operating_cash_flow')
        if operating_cf and revenue and revenue > 0:
            features['operating_cf_efficiency'] = operating_cf / revenue
        else:
            features['operating_cf_efficiency'] = None
            
        return features
    
    def _compute_size_features(self, data: Dict) -> Dict[str, float]:
        """Compute size-related features."""
        features = {}
        
        quote = data.get('quote', {}) or {}
        stats = data.get('key_statistics', {}) or {}
        
        market_cap = self._safe_get(quote, 'market_cap')
        features['market_cap'] = market_cap
        
        # Log market cap (useful for ML)
        if market_cap and market_cap > 0:
            features['log_market_cap'] = np.log10(market_cap)
        else:
            features['log_market_cap'] = None
            
        features['enterprise_value'] = self._safe_get(stats, 'enterprise_value')
        
        # Total assets
        features['total_assets'] = self._get_balance_sheet_item(data, 'totalAssets')
        
        return features
    
    def _safe_get(self, d: Dict, key: str) -> Optional[float]:
        """Safely get a numeric value from dict."""
        if not d:
            return None
        val = d.get(key)
        if val is None:
            return None
        if isinstance(val, (int, float)) and not np.isnan(val):
            return float(val)
        return None
    
    def _get_income_item(self, data: Dict, item: str) -> Optional[float]:
        """Get item from most recent income statement."""
        financials = data.get('financials', {}) or {}
        income = financials.get('income_statement_annual', [])
        if income and len(income) > 0:
            return self._safe_get(income[0], item)
        return None
    
    def _get_balance_sheet_item(self, data: Dict, item: str) -> Optional[float]:
        """Get item from most recent balance sheet."""
        financials = data.get('financials', {}) or {}
        balance = financials.get('balance_sheet_annual', [])
        if balance and len(balance) > 0:
            return self._safe_get(balance[0], item)
        return None
    
    def _compute_cagr(self, values: List[Optional[float]]) -> Optional[float]:
        """Compute CAGR from list of values (newest first)."""
        # Filter out None values
        valid = [v for v in values if v is not None and v > 0]
        if len(valid) < 2:
            return None
            
        start = valid[-1]  # Oldest
        end = valid[0]  # Newest
        n = len(valid) - 1
        
        if start <= 0 or end <= 0:
            return None
            
        return (end / start) ** (1 / n) - 1
    
    def _compute_ebitda_margin(self, data: Dict) -> Optional[float]:
        """Estimate EBITDA margin."""
        stats = data.get('key_statistics', {}) or {}
        ev = self._safe_get(stats, 'enterprise_value')
        ev_ebitda = self._safe_get(stats, 'enterprise_to_ebitda')
        
        if ev and ev_ebitda and ev_ebitda > 0:
            ebitda = ev / ev_ebitda
            revenue = self._get_income_item(data, 'totalRevenue')
            if revenue and revenue > 0:
                return ebitda / revenue
        return None
    
    def compute_features_batch(
        self,
        companies_data: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Compute features for multiple companies.
        
        Args:
            companies_data: List of company data dicts
            
        Returns:
            DataFrame with features for each company
        """
        all_features = []
        
        for company in companies_data:
            ticker = company.get('ticker', company.get('quote', {}).get('ticker', 'UNKNOWN'))
            features = self.compute_all_features(company)
            features['ticker'] = ticker
            all_features.append(features)
            
        df = pd.DataFrame(all_features)
        
        # Move ticker to first column
        cols = ['ticker'] + [c for c in df.columns if c != 'ticker']
        df = df[cols]
        
        return df
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Return descriptions of all features."""
        return {
            # Profitability
            'gross_margin': 'Gross profit / Revenue',
            'operating_margin': 'Operating income / Revenue',
            'profit_margin': 'Net income / Revenue',
            'return_on_assets': 'Net income / Total assets',
            'return_on_equity': 'Net income / Shareholder equity',
            'operating_roa': 'Operating cash flow / Total assets',
            'fcf_margin': 'Free cash flow / Revenue',
            'ebitda_margin': 'EBITDA / Revenue',
            
            # Valuation
            'pe_ratio': 'Price / Earnings per share',
            'forward_pe': 'Price / Forward earnings',
            'peg_ratio': 'P/E / Expected earnings growth',
            'price_to_book': 'Market cap / Book value',
            'ev_to_revenue': 'Enterprise value / Revenue',
            'ev_to_ebitda': 'Enterprise value / EBITDA',
            'price_to_sales': 'Market cap / Revenue',
            'price_to_fcf': 'Market cap / Free cash flow',
            
            # Growth
            'revenue_growth': 'Year-over-year revenue growth',
            'earnings_growth': 'Year-over-year earnings growth',
            'revenue_cagr_3y': '3-year revenue CAGR',
            'earnings_cagr_3y': '3-year earnings CAGR',
            'book_value_growth': 'Year-over-year equity growth',
            'asset_growth': 'Year-over-year asset growth',
            
            # Leverage
            'debt_to_equity': 'Total debt / Shareholder equity',
            'current_ratio': 'Current assets / Current liabilities',
            'net_debt': 'Total debt - Cash',
            'net_debt_to_ebitda': 'Net debt / EBITDA',
            'interest_coverage': 'EBIT / Interest expense',
            
            # Efficiency
            'asset_turnover': 'Revenue / Total assets',
            'revenue_per_employee': 'Revenue / Number of employees',
            'cash_conversion': 'Cash conversion cycle days',
            'operating_cf_efficiency': 'Operating cash flow / Revenue',
            
            # Size
            'market_cap': 'Market capitalization',
            'log_market_cap': 'Log10 of market cap',
            'enterprise_value': 'Market cap + Debt - Cash',
            'total_assets': 'Total assets'
        }


def main():
    """Test financial feature computation."""
    import argparse
    import json
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Compute financial features")
    parser.add_argument("--ticker", "-t", help="Test with ticker data file")
    parser.add_argument("--list-features", action="store_true", help="List all features")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    calculator = FinancialFeatures()
    
    if args.list_features:
        for name, desc in calculator.get_feature_descriptions().items():
            print(f"{name}: {desc}")
        return
        
    if args.ticker:
        # Try to load cached data
        cache_file = Path(f"data/raw/yahoo_finance/{args.ticker.upper()}_complete.json")
        if cache_file.exists():
            with open(cache_file) as f:
                data = json.load(f)
            features = calculator.compute_all_features(data)
            print(json.dumps(features, indent=2, default=str))
        else:
            print(f"No cached data found for {args.ticker}")


if __name__ == "__main__":
    main()
