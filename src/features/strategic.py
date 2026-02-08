"""
Strategic Positioning Features

Computes features related to strategic position and M&A fit:
- Industry/sector classification
- Market position indicators
- Geographic exposure
- Business diversification
"""
import logging
from typing import Optional, Dict, List, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# Sector to M&A activity mapping (based on historical patterns)
SECTOR_MA_ACTIVITY = {
    'Technology': 0.9,
    'Healthcare': 0.85,
    'Financial Services': 0.75,
    'Consumer Cyclical': 0.7,
    'Communication Services': 0.7,
    'Industrials': 0.65,
    'Consumer Defensive': 0.6,
    'Basic Materials': 0.55,
    'Energy': 0.5,
    'Real Estate': 0.45,
    'Utilities': 0.4
}

# Industry consolidation scores (higher = more M&A activity expected)
INDUSTRY_CONSOLIDATION = {
    'Software': 0.95,
    'Biotechnology': 0.9,
    'Semiconductors': 0.85,
    'Internet Content & Information': 0.85,
    'Drug Manufacturers': 0.8,
    'Banks—Regional': 0.75,
    'Oil & Gas E&P': 0.7,
    'Insurance': 0.7,
    'Asset Management': 0.65,
    'Restaurants': 0.6
}


class StrategicFeatures:
    """
    Computes strategic positioning features.
    
    These features capture a company's position in its industry
    and likelihood of being an attractive M&A target.
    """
    
    def __init__(self):
        self.feature_names = []
        
    def compute_all_features(self, data: Dict[str, Any]) -> Dict[str, float]:
        """
        Compute all strategic features.
        
        Args:
            data: Company data dict
            
        Returns:
            Dict of feature name -> value
        """
        features = {}
        
        # Sector/industry features
        features.update(self._compute_sector_features(data))
        
        # Market position features
        features.update(self._compute_market_position_features(data))
        
        # Strategic attractiveness
        features.update(self._compute_attractiveness_features(data))
        
        self.feature_names = list(features.keys())
        return features
    
    def _compute_sector_features(self, data: Dict) -> Dict[str, Any]:
        """Compute sector and industry related features."""
        features = {}
        
        quote = data.get('quote', {}) or {}
        profile = data.get('profile', {}) or {}
        
        sector = quote.get('sector') or profile.get('sector')
        industry = quote.get('industry') or profile.get('industry')
        
        # Sector M&A activity score
        features['sector_ma_activity'] = SECTOR_MA_ACTIVITY.get(sector, 0.5)
        
        # Industry consolidation score  
        features['industry_consolidation'] = INDUSTRY_CONSOLIDATION.get(industry, 0.5)
        
        # One-hot encode major sectors for ML
        features['is_technology'] = 1.0 if sector == 'Technology' else 0.0
        features['is_healthcare'] = 1.0 if sector == 'Healthcare' else 0.0
        features['is_financial'] = 1.0 if sector == 'Financial Services' else 0.0
        features['is_consumer'] = 1.0 if sector in ['Consumer Cyclical', 'Consumer Defensive'] else 0.0
        features['is_industrial'] = 1.0 if sector == 'Industrials' else 0.0
        
        return features
    
    def _compute_market_position_features(self, data: Dict) -> Dict[str, float]:
        """Compute market position indicators."""
        features = {}
        
        quote = data.get('quote', {}) or {}
        stats = data.get('key_statistics', {}) or {}
        
        # Price momentum (relative to 52-week range)
        price = self._safe_get(quote, 'price')
        high_52w = self._safe_get(quote, 'fifty_two_week_high')
        low_52w = self._safe_get(quote, 'fifty_two_week_low')
        
        if price and high_52w and low_52w and high_52w > low_52w:
            range_52w = high_52w - low_52w
            features['price_vs_52w_range'] = (price - low_52w) / range_52w
            features['discount_from_52w_high'] = (high_52w - price) / high_52w
        else:
            features['price_vs_52w_range'] = None
            features['discount_from_52w_high'] = None
            
        # Moving average signals
        ma_50 = self._safe_get(quote, 'fifty_day_avg')
        ma_200 = self._safe_get(quote, 'two_hundred_day_avg')
        
        if price and ma_50:
            features['price_vs_50dma'] = price / ma_50 - 1
        else:
            features['price_vs_50dma'] = None
            
        if price and ma_200:
            features['price_vs_200dma'] = price / ma_200 - 1
        else:
            features['price_vs_200dma'] = None
            
        # Volatility proxy
        if ma_50 and ma_200 and ma_200 > 0:
            features['ma_ratio'] = ma_50 / ma_200
        else:
            features['ma_ratio'] = None
            
        return features
    
    def _compute_attractiveness_features(self, data: Dict) -> Dict[str, float]:
        """Compute M&A attractiveness indicators."""
        features = {}
        
        quote = data.get('quote', {}) or {}
        stats = data.get('key_statistics', {}) or {}
        profile = data.get('profile', {}) or {}
        
        # Size attractiveness (mid-size companies often targeted)
        market_cap = self._safe_get(quote, 'market_cap')
        if market_cap:
            # Score peaks around $5-20B range
            log_cap = np.log10(market_cap)
            # Optimal range: 9.7 to 10.3 (5B to 20B)
            if 9.7 <= log_cap <= 10.3:
                features['size_attractiveness'] = 1.0
            elif log_cap < 9.7:
                features['size_attractiveness'] = max(0, log_cap - 8) / 1.7
            else:
                features['size_attractiveness'] = max(0, 1 - (log_cap - 10.3) / 1.5)
        else:
            features['size_attractiveness'] = None
            
        # Valuation attractiveness (lower = more attractive to acquirer)
        pe = self._safe_get(quote, 'pe_ratio')
        if pe and pe > 0:
            # Lower P/E relatively more attractive
            features['valuation_attractiveness'] = 1 / (1 + pe / 30)
        else:
            features['valuation_attractiveness'] = None
            
        # Growth-adjusted valuation
        peg = self._safe_get(stats, 'peg_ratio')
        if peg and 0 < peg < 3:
            features['growth_adjusted_value'] = 1 - peg / 3
        else:
            features['growth_adjusted_value'] = None
            
        # Profitability attractiveness
        profit_margin = self._safe_get(stats, 'profit_margin')
        if profit_margin is not None:
            features['profitability_score'] = min(1, max(0, profit_margin))
        else:
            features['profitability_score'] = None
            
        # Cash position attractiveness
        total_cash = self._safe_get(stats, 'total_cash')
        if market_cap and total_cash:
            features['cash_ratio'] = total_cash / market_cap
        else:
            features['cash_ratio'] = None
            
        # Underperformance signal (underperforming companies may be targets)
        discount = features.get('discount_from_52w_high')
        if discount and discount > 0.2:  # More than 20% below 52-week high
            features['underperformance_signal'] = min(1, discount)
        else:
            features['underperformance_signal'] = 0.0
            
        return features
    
    def _safe_get(self, d: Dict, key: str) -> Optional[float]:
        """Safely get numeric value."""
        if not d:
            return None
        val = d.get(key)
        if val is None:
            return None
        if isinstance(val, (int, float)) and not np.isnan(val):
            return float(val)
        return None
    
    def compute_strategic_fit(
        self,
        acquirer_data: Dict[str, Any],
        target_data: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Compute strategic fit between acquirer and target.
        
        Args:
            acquirer_data: Acquirer company data
            target_data: Target company data
            
        Returns:
            Dict with fit scores
        """
        fit_scores = {}
        
        # Sector match
        acq_sector = (acquirer_data.get('quote', {}) or {}).get('sector')
        tgt_sector = (target_data.get('quote', {}) or {}).get('sector')
        fit_scores['same_sector'] = 1.0 if acq_sector == tgt_sector else 0.0
        
        # Industry match
        acq_industry = (acquirer_data.get('quote', {}) or {}).get('industry')
        tgt_industry = (target_data.get('quote', {}) or {}).get('industry')
        fit_scores['same_industry'] = 1.0 if acq_industry == tgt_industry else 0.0
        
        # Size ratio (acquirer should be larger)
        acq_cap = (acquirer_data.get('quote', {}) or {}).get('market_cap')
        tgt_cap = (target_data.get('quote', {}) or {}).get('market_cap')
        
        if acq_cap and tgt_cap and acq_cap > 0:
            size_ratio = tgt_cap / acq_cap
            # Optimal: target is 10-30% of acquirer size
            if 0.1 <= size_ratio <= 0.3:
                fit_scores['size_fit'] = 1.0
            elif size_ratio < 0.1:
                fit_scores['size_fit'] = size_ratio / 0.1
            elif size_ratio <= 0.5:
                fit_scores['size_fit'] = 1 - (size_ratio - 0.3) / 0.2
            else:
                fit_scores['size_fit'] = max(0, 1 - size_ratio)
        else:
            fit_scores['size_fit'] = None
            
        # Complementary profitability
        acq_margin = (acquirer_data.get('key_statistics', {}) or {}).get('profit_margin')
        tgt_margin = (target_data.get('key_statistics', {}) or {}).get('profit_margin')
        
        if acq_margin is not None and tgt_margin is not None:
            # Higher margin target = value creation opportunity
            fit_scores['margin_complement'] = 0.5 + 0.5 * (tgt_margin - acq_margin)
        else:
            fit_scores['margin_complement'] = None
            
        # Overall strategic fit score
        valid_scores = [v for v in fit_scores.values() if v is not None]
        fit_scores['overall_fit'] = np.mean(valid_scores) if valid_scores else None
        
        return fit_scores
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Return descriptions of all features."""
        return {
            'sector_ma_activity': 'Historical M&A activity level in sector',
            'industry_consolidation': 'Industry consolidation trend score',
            'is_technology': 'Binary: Technology sector',
            'is_healthcare': 'Binary: Healthcare sector',
            'is_financial': 'Binary: Financial Services sector',
            'is_consumer': 'Binary: Consumer sector',
            'is_industrial': 'Binary: Industrials sector',
            'price_vs_52w_range': 'Price position within 52-week range',
            'discount_from_52w_high': 'Percentage below 52-week high',
            'price_vs_50dma': 'Price relative to 50-day moving average',
            'price_vs_200dma': 'Price relative to 200-day moving average',
            'ma_ratio': 'Ratio of 50-day to 200-day moving average',
            'size_attractiveness': 'Size-based M&A attractiveness (peaks at mid-cap)',
            'valuation_attractiveness': 'Lower valuation = more attractive',
            'growth_adjusted_value': 'Value considering growth (inverse PEG)',
            'profitability_score': 'Profit margin as score',
            'cash_ratio': 'Cash / Market cap ratio',
            'underperformance_signal': 'Recent underperformance indicator'
        }


def main():
    """Test strategic feature computation."""
    import argparse
    import json
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Compute strategic features")
    parser.add_argument("--ticker", "-t", help="Test with ticker data file")
    parser.add_argument("--list-features", action="store_true", help="List all features")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    calculator = StrategicFeatures()
    
    if args.list_features:
        for name, desc in calculator.get_feature_descriptions().items():
            print(f"{name}: {desc}")
        return
        
    if args.ticker:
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
