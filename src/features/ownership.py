"""
Ownership Feature Engineering

Computes ownership-related features for M&A target identification:
- Institutional ownership patterns
- Insider ownership and transactions
- Shareholder concentration
- Ownership changes
"""
import logging
from typing import Optional, Dict, List, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class OwnershipFeatures:
    """
    Computes ownership-related features for target identification.
    
    High institutional ownership and recent insider selling
    can signal M&A receptivity.
    """
    
    def __init__(self):
        self.feature_names = []
        
    def compute_all_features(self, data: Dict[str, Any]) -> Dict[str, float]:
        """
        Compute all ownership features.
        
        Args:
            data: Company data dict with 'holders' and 'key_statistics'
            
        Returns:
            Dict of feature name -> value
        """
        features = {}
        
        # Basic ownership percentages
        features.update(self._compute_ownership_percentages(data))
        
        # Holder concentration
        features.update(self._compute_holder_concentration(data))
        
        # Ownership signals
        features.update(self._compute_ownership_signals(data))
        
        self.feature_names = list(features.keys())
        return features
    
    def _compute_ownership_percentages(self, data: Dict) -> Dict[str, float]:
        """Compute basic ownership percentages."""
        features = {}
        
        stats = data.get('key_statistics', {}) or {}
        holders = data.get('holders', {}) or {}
        breakdown = holders.get('breakdown', {}) or {}
        
        # Institutional ownership
        features['institutional_ownership'] = (
            self._safe_get(stats, 'held_by_institutions') or
            self._safe_get(breakdown, 'institutions_pct')
        )
        
        # Insider ownership
        features['insider_ownership'] = (
            self._safe_get(stats, 'held_by_insiders') or
            self._safe_get(breakdown, 'insiders_pct')
        )
        
        # Float percentage (inverse of insider ownership approximately)
        float_shares = self._safe_get(stats, 'float_shares')
        shares_outstanding = self._safe_get(stats, 'shares_outstanding')
        if float_shares and shares_outstanding and shares_outstanding > 0:
            features['float_percentage'] = float_shares / shares_outstanding
        else:
            features['float_percentage'] = None
            
        # Number of institutional holders
        features['institutional_holders_count'] = self._safe_get(breakdown, 'institutions_count')
        
        return features
    
    def _compute_holder_concentration(self, data: Dict) -> Dict[str, float]:
        """Compute holder concentration metrics."""
        features = {}
        
        holders = data.get('holders', {}) or {}
        holder_list = holders.get('holders', [])
        
        if not holder_list:
            features['top5_concentration'] = None
            features['top10_concentration'] = None
            features['herfindahl_index'] = None
            return features
            
        # Extract ownership percentages
        pcts = []
        for h in holder_list[:10]:
            pct = self._safe_get(h, 'pct_held')
            if pct is not None:
                pcts.append(pct)
                
        if not pcts:
            features['top5_concentration'] = None
            features['top10_concentration'] = None
            features['herfindahl_index'] = None
            return features
        
        # Top 5 concentration
        features['top5_concentration'] = sum(pcts[:5])
        
        # Top 10 concentration
        features['top10_concentration'] = sum(pcts[:10])
        
        # Herfindahl-Hirschman Index (concentration measure)
        # Higher = more concentrated ownership
        features['herfindahl_index'] = sum(p ** 2 for p in pcts)
        
        return features
    
    def _compute_ownership_signals(self, data: Dict) -> Dict[str, float]:
        """Compute ownership-related signals for M&A likelihood."""
        features = {}
        
        stats = data.get('key_statistics', {}) or {}
        
        # Short interest ratio (higher = more bearish sentiment)
        features['short_ratio'] = self._safe_get(stats, 'short_ratio')
        
        # Activist-friendly ownership score (heuristic)
        # High institutional + low insider = potentially activist target
        inst = features.get('institutional_ownership') or self._safe_get(stats, 'held_by_institutions')
        insider = features.get('insider_ownership') or self._safe_get(stats, 'held_by_insiders')
        
        if inst is not None and insider is not None:
            # Higher score = more likely activist target
            features['activist_score'] = inst * (1 - insider)
        else:
            features['activist_score'] = None
            
        # Takeover defense score (inverse - lower = more vulnerable)
        # This is a simplified heuristic; real analysis would check poison pills, staggered boards, etc.
        if insider is not None:
            # Low insider ownership = less protected
            features['takeover_vulnerability'] = 1 - min(insider, 0.5)
        else:
            features['takeover_vulnerability'] = None
            
        return features
    
    def _safe_get(self, d: Dict, key: str) -> Optional[float]:
        """Safely get numeric value from dict."""
        if not d:
            return None
        val = d.get(key)
        if val is None:
            return None
        if isinstance(val, (int, float)) and not np.isnan(val):
            return float(val)
        return None
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """Return descriptions of all features."""
        return {
            'institutional_ownership': 'Percentage of shares held by institutions',
            'insider_ownership': 'Percentage of shares held by insiders',
            'float_percentage': 'Percentage of shares in public float',
            'institutional_holders_count': 'Number of institutional holders',
            'top5_concentration': 'Combined ownership of top 5 holders',
            'top10_concentration': 'Combined ownership of top 10 holders',
            'herfindahl_index': 'Ownership concentration index (higher = more concentrated)',
            'short_ratio': 'Days to cover short interest',
            'activist_score': 'Likelihood of activist interest (high inst + low insider)',
            'takeover_vulnerability': 'Vulnerability to takeover (1 - insider ownership)'
        }


def main():
    """Test ownership feature computation."""
    import argparse
    import json
    from pathlib import Path
    
    parser = argparse.ArgumentParser(description="Compute ownership features")
    parser.add_argument("--ticker", "-t", help="Test with ticker data file")
    parser.add_argument("--list-features", action="store_true", help="List all features")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    calculator = OwnershipFeatures()
    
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
