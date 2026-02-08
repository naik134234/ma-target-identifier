"""
M&A Target Identification Pipeline

Main orchestration script that:
1. Fetches data from multiple sources
2. Computes features for target universe
3. Generates ranked target recommendations
"""
import json
import logging
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd

# Data modules
from src.data.yahoo_finance import YahooFinanceFetcher
from src.data.sec_edgar import SECEdgarFetcher
from src.data.ma_transactions import MATransactionFetcher
from src.data.data_cleaner import DataCleaner

# Feature modules
from src.features.financial import FinancialFeatures
from src.features.ownership import OwnershipFeatures
from src.features.strategic import StrategicFeatures

# Database
from src.utils.database import DatabaseManager

from config.settings import PROCESSED_DATA_DIR, FEATURES_DIR

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MAPipeline:
    """
    Main pipeline for M&A target identification.
    
    Usage:
        pipeline = MAPipeline()
        pipeline.fetch_universe(['AAPL', 'MSFT', 'GOOGL'])
        features = pipeline.compute_features()
        targets = pipeline.rank_targets()
    """
    
    def __init__(self):
        self.yahoo = YahooFinanceFetcher()
        self.sec = SECEdgarFetcher()
        self.ma_fetcher = MATransactionFetcher()
        self.cleaner = DataCleaner()
        self.db = DatabaseManager()
        
        self.financial_features = FinancialFeatures()
        self.ownership_features = OwnershipFeatures()
        self.strategic_features = StrategicFeatures()
        
        self.universe_data = {}
        self.feature_matrix = None
        
    def fetch_universe(
        self,
        tickers: List[str],
        include_sec: bool = False
    ) -> Dict[str, Any]:
        """
        Fetch data for a universe of companies.
        
        Args:
            tickers: List of ticker symbols
            include_sec: Also fetch SEC EDGAR data
            
        Returns:
            Dict of ticker -> company data
        """
        logger.info(f"Fetching data for {len(tickers)} companies")
        
        for i, ticker in enumerate(tickers):
            logger.info(f"[{i+1}/{len(tickers)}] Fetching {ticker}")
            
            try:
                # Yahoo Finance data
                data = self.yahoo.fetch_all_data(ticker)
                
                # Optionally add SEC data
                if include_sec:
                    sec_metrics = self.sec.extract_financial_metrics(ticker)
                    if sec_metrics:
                        data['sec_metrics'] = sec_metrics
                        
                self.universe_data[ticker] = data
                
                # Store in database
                self._store_company(ticker, data)
                
            except Exception as e:
                logger.error(f"Error fetching {ticker}: {e}")
                
        logger.info(f"Successfully fetched {len(self.universe_data)} companies")
        return self.universe_data
    
    def _store_company(self, ticker: str, data: Dict):
        """Store company data in database."""
        quote = data.get('quote', {}) or {}
        profile = data.get('profile', {}) or {}
        
        company_data = {
            'ticker': ticker,
            'name': quote.get('name'),
            'sector': quote.get('sector'),
            'industry': quote.get('industry'),
            'exchange': quote.get('exchange'),
            'country': profile.get('country'),
            'employees': profile.get('employees'),
            'description': profile.get('description', '')[:1000]
        }
        self.db.upsert_company(company_data)
        
        # Store financial metrics
        stats = data.get('key_statistics', {}) or {}
        metrics_data = {
            'ticker': ticker,
            'report_date': datetime.now().strftime('%Y-%m-%d'),
            'market_cap': quote.get('market_cap'),
            'enterprise_value': stats.get('enterprise_value'),
            'pe_ratio': quote.get('pe_ratio'),
            'forward_pe': stats.get('forward_pe'),
            'price_to_book': stats.get('price_to_book'),
            'ev_to_revenue': stats.get('enterprise_to_revenue'),
            'ev_to_ebitda': stats.get('enterprise_to_ebitda'),
            'gross_margin': stats.get('gross_margin'),
            'operating_margin': stats.get('operating_margin'),
            'profit_margin': stats.get('profit_margin'),
            'return_on_assets': stats.get('return_on_assets'),
            'return_on_equity': stats.get('return_on_equity'),
            'revenue_growth': stats.get('revenue_growth'),
            'earnings_growth': stats.get('earnings_growth'),
            'current_ratio': stats.get('current_ratio'),
            'debt_to_equity': stats.get('debt_to_equity'),
            'total_debt': stats.get('total_debt'),
            'total_cash': stats.get('total_cash'),
            'free_cash_flow': stats.get('free_cash_flow'),
            'institutional_ownership': stats.get('held_by_institutions'),
            'insider_ownership': stats.get('held_by_insiders'),
            'price': quote.get('price'),
            'fifty_two_week_high': quote.get('fifty_two_week_high'),
            'fifty_two_week_low': quote.get('fifty_two_week_low')
        }
        self.db.add_financial_metrics(metrics_data)
    
    def compute_features(self) -> pd.DataFrame:
        """
        Compute all features for the universe.
        
        Returns:
            DataFrame with features for each company
        """
        logger.info("Computing features for universe")
        
        all_features = []
        
        for ticker, data in self.universe_data.items():
            logger.info(f"Computing features for {ticker}")
            
            features = {'ticker': ticker}
            
            # Financial features
            fin_features = self.financial_features.compute_all_features(data)
            features.update({f'fin_{k}': v for k, v in fin_features.items()})
            
            # Ownership features
            own_features = self.ownership_features.compute_all_features(data)
            features.update({f'own_{k}': v for k, v in own_features.items()})
            
            # Strategic features
            strat_features = self.strategic_features.compute_all_features(data)
            features.update({f'strat_{k}': v for k, v in strat_features.items()})
            
            all_features.append(features)
            
        self.feature_matrix = pd.DataFrame(all_features)
        
        # Clean the feature matrix
        numeric_cols = self.feature_matrix.select_dtypes(include=['float64', 'int64']).columns
        self.feature_matrix = self.cleaner.clean_dataframe(
            self.feature_matrix,
            handle_missing='median',
            handle_outliers='clip'
        )
        
        # Save to file
        output_path = FEATURES_DIR / f"feature_matrix_{datetime.now().strftime('%Y%m%d')}.csv"
        self.feature_matrix.to_csv(output_path, index=False)
        logger.info(f"Saved feature matrix to {output_path}")
        
        return self.feature_matrix
    
    def rank_targets(
        self,
        acquirer_ticker: Optional[str] = None,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Rank potential targets based on attractiveness.
        
        Args:
            acquirer_ticker: Optional acquirer for strategic fit scoring
            top_n: Number of top targets to return
            
        Returns:
            DataFrame with ranked targets
        """
        if self.feature_matrix is None:
            raise ValueError("Must compute features before ranking")
            
        logger.info("Ranking potential targets")
        
        df = self.feature_matrix.copy()
        
        # Composite score based on key features
        # Higher = more attractive target
        score_cols = []
        
        # Valuation attractiveness (lower valuation = higher score)
        if 'strat_valuation_attractiveness' in df.columns:
            df['score_valuation'] = df['strat_valuation_attractiveness'].fillna(0.5)
            score_cols.append('score_valuation')
            
        # Size attractiveness (mid-cap preferred)
        if 'strat_size_attractiveness' in df.columns:
            df['score_size'] = df['strat_size_attractiveness'].fillna(0.5)
            score_cols.append('score_size')
            
        # Sector M&A activity
        if 'strat_sector_ma_activity' in df.columns:
            df['score_sector'] = df['strat_sector_ma_activity'].fillna(0.5)
            score_cols.append('score_sector')
            
        # Takeover vulnerability
        if 'own_takeover_vulnerability' in df.columns:
            df['score_vulnerability'] = df['own_takeover_vulnerability'].fillna(0.5)
            score_cols.append('score_vulnerability')
            
        # Profitability
        if 'strat_profitability_score' in df.columns:
            df['score_profitability'] = df['strat_profitability_score'].fillna(0.5)
            score_cols.append('score_profitability')
            
        # Underperformance signal
        if 'strat_underperformance_signal' in df.columns:
            df['score_underperformance'] = df['strat_underperformance_signal'].fillna(0)
            score_cols.append('score_underperformance')
        
        # Compute composite score
        if score_cols:
            df['target_score'] = df[score_cols].mean(axis=1)
        else:
            df['target_score'] = 0.5
            
        # If acquirer specified, add strategic fit
        if acquirer_ticker and acquirer_ticker in self.universe_data:
            acquirer_data = self.universe_data[acquirer_ticker]
            
            fit_scores = []
            for ticker, data in self.universe_data.items():
                if ticker != acquirer_ticker:
                    fit = self.strategic_features.compute_strategic_fit(acquirer_data, data)
                    fit_scores.append({
                        'ticker': ticker,
                        'strategic_fit': fit.get('overall_fit', 0.5)
                    })
                    
            fit_df = pd.DataFrame(fit_scores)
            df = df.merge(fit_df, on='ticker', how='left')
            
            # Adjust target score with fit
            if 'strategic_fit' in df.columns:
                df['target_score'] = (df['target_score'] + df['strategic_fit'].fillna(0.5)) / 2
        
        # Rank and return top N
        df = df.sort_values('target_score', ascending=False)
        
        result_cols = ['ticker', 'target_score'] + score_cols
        if 'strategic_fit' in df.columns:
            result_cols.append('strategic_fit')
            
        return df[result_cols].head(top_n)
    
    def fetch_ma_transactions(self) -> List[Dict]:
        """Fetch and store M&A transaction data."""
        logger.info("Fetching M&A transactions")
        
        # Create sample dataset
        sample = self.ma_fetcher.create_sample_dataset()
        
        # Fetch from Wikipedia
        wiki = self.ma_fetcher.fetch_all_wikipedia_lists()
        
        # Store in database
        for t in sample:
            self.db.add_transaction(t)
            
        for t in wiki:
            # Map Wikipedia format to database format
            db_transaction = {
                'acquirer': t.get('acquirer'),
                'target': t.get('target'),
                'deal_value': t.get('deal_value'),
                'announced_date': t.get('date'),
                'sector': t.get('sector'),
                'status': t.get('status', 'Completed'),
                'source': t.get('source')
            }
            if db_transaction['acquirer'] and db_transaction['target']:
                self.db.add_transaction(db_transaction)
                
        return self.db.get_all_transactions()


def main():
    parser = argparse.ArgumentParser(
        description="M&A Target Identification Pipeline"
    )
    parser.add_argument(
        "--tickers", "-t",
        nargs="+",
        default=["AAPL", "MSFT", "GOOGL", "AMZN", "META"],
        help="Ticker symbols to analyze"
    )
    parser.add_argument(
        "--acquirer", "-a",
        help="Acquirer ticker for strategic fit scoring"
    )
    parser.add_argument(
        "--fetch-ma",
        action="store_true",
        help="Fetch M&A transaction data"
    )
    parser.add_argument(
        "--top-n", "-n",
        type=int,
        default=10,
        help="Number of top targets to show"
    )
    args = parser.parse_args()
    
    pipeline = MAPipeline()
    
    # Fetch M&A data if requested
    if args.fetch_ma:
        transactions = pipeline.fetch_ma_transactions()
        print(f"\nFetched {len(transactions)} M&A transactions")
    
    # Fetch company data
    print(f"\nFetching data for: {', '.join(args.tickers)}")
    pipeline.fetch_universe(args.tickers)
    
    # Compute features
    print("\nComputing features...")
    features = pipeline.compute_features()
    print(f"Feature matrix shape: {features.shape}")
    
    # Rank targets
    print(f"\nTop {args.top_n} potential targets:")
    targets = pipeline.rank_targets(
        acquirer_ticker=args.acquirer,
        top_n=args.top_n
    )
    print(targets.to_string(index=False))


if __name__ == "__main__":
    main()
