"""
ML Models for M&A Target Identification

Implements multiple models for predicting acquisition likelihood:
- Gradient Boosted Trees (XGBoost)
- Random Forest
- Logistic Regression (baseline)
- Neural Network (optional)

Also includes ensemble methods for combining predictions.
"""
import json
import logging
import pickle
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import PROCESSED_DATA_DIR, DATA_DIR

logger = logging.getLogger(__name__)

# Model storage directory
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class MATargetClassifier:
    """
    Classifies companies as likely or unlikely M&A targets.
    
    Uses ensemble of multiple models with class imbalance handling.
    """
    
    def __init__(self, model_type: str = "xgboost"):
        """
        Initialize classifier.
        
        Args:
            model_type: 'xgboost', 'random_forest', 'logistic', 'ensemble'
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_trained = False
        self.metrics = {}
        
    def _create_model(self, model_type: str):
        """Create model instance based on type."""
        if model_type == "xgboost" and HAS_XGBOOST:
            return xgb.XGBClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                scale_pos_weight=10,  # Handle class imbalance
                random_state=42,
                use_label_encoder=False,
                eval_metric='logloss'
            )
        elif model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                class_weight='balanced',
                random_state=42,
                n_jobs=-1
            )
        elif model_type == "gradient_boost":
            return GradientBoostingClassifier(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
        else:  # logistic
            return LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=42
            )
    
    def prepare_data(
        self,
        features_df: pd.DataFrame,
        target_col: str = "was_acquired",
        drop_cols: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare data for training.
        
        Args:
            features_df: DataFrame with features and target
            target_col: Name of target column
            drop_cols: Columns to drop (non-features)
            
        Returns:
            X, y, feature_names
        """
        df = features_df.copy()
        
        # Default columns to drop
        if drop_cols is None:
            drop_cols = ['ticker', 'company', 'name', target_col]
        
        # Separate target
        if target_col in df.columns:
            y = df[target_col].values
        else:
            y = np.zeros(len(df))  # Dummy target for prediction mode
            
        # Drop non-feature columns
        drop_cols = [c for c in drop_cols if c in df.columns]
        X_df = df.drop(columns=drop_cols, errors='ignore')
        
        # Keep only numeric columns
        X_df = X_df.select_dtypes(include=[np.number])
        
        # Handle missing values
        X_df = X_df.fillna(X_df.median())
        
        self.feature_names = X_df.columns.tolist()
        X = X_df.values
        
        return X, y, self.feature_names
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_smote: bool = True,
        test_size: float = 0.2
    ) -> Dict[str, float]:
        """
        Train the model.
        
        Args:
            X: Feature matrix
            y: Target vector
            use_smote: Whether to use SMOTE for oversampling
            test_size: Fraction for test set
            
        Returns:
            Dict of evaluation metrics
        """
        logger.info(f"Training {self.model_type} model with {len(X)} samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Apply SMOTE if requested and if there's class imbalance
        if use_smote and len(np.unique(y_train)) > 1:
            try:
                smote = SMOTE(random_state=42)
                X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
                logger.info(f"SMOTE resampled to {len(X_train_scaled)} samples")
            except Exception as e:
                logger.warning(f"SMOTE failed: {e}")
        
        # Create and train model
        self.model = self._create_model(self.model_type)
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1] if hasattr(self.model, 'predict_proba') else y_pred
        
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else 0.5,
            'train_samples': len(X_train_scaled),
            'test_samples': len(X_test)
        }
        
        self.is_trained = True
        logger.info(f"Model trained - AUC: {self.metrics['roc_auc']:.3f}, F1: {self.metrics['f1']:.3f}")
        
        return self.metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        X_scaled = self.scaler.transform(X)
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X_scaled)[:, 1]
        return self.predict(X)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importances."""
        if not self.is_trained or self.feature_names is None:
            return pd.DataFrame()
            
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_[0])
        else:
            return pd.DataFrame()
            
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save(self, filename: str = "ma_classifier.pkl"):
        """Save model to disk."""
        path = MODELS_DIR / filename
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'metrics': self.metrics,
                'model_type': self.model_type
            }, f)
        logger.info(f"Model saved to {path}")
        
    def load(self, filename: str = "ma_classifier.pkl"):
        """Load model from disk."""
        path = MODELS_DIR / filename
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_names = data['feature_names']
        self.metrics = data['metrics']
        self.model_type = data['model_type']
        self.is_trained = True
        logger.info(f"Model loaded from {path}")


class StrategicFitScorer:
    """
    Scores strategic fit between acquirer and potential targets.
    
    Uses similarity-based scoring with weighted features.
    """
    
    # Feature weights for strategic fit
    FEATURE_WEIGHTS = {
        'sector_match': 0.25,
        'size_compatibility': 0.20,
        'margin_complement': 0.15,
        'growth_alignment': 0.15,
        'valuation_gap': 0.15,
        'geographic_overlap': 0.10
    }
    
    def __init__(self):
        self.acquirer_profile = None
        
    def set_acquirer(self, acquirer_data: Dict[str, Any]):
        """Set acquirer profile for fit scoring."""
        self.acquirer_profile = acquirer_data
        
    def score_fit(
        self,
        acquirer_features: Dict[str, Any],
        target_features: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Score strategic fit between acquirer and target.
        
        Returns:
            Dict with component scores and overall fit score
        """
        scores = {}
        
        # Sector match (categorical)
        acq_sector = acquirer_features.get('sector') or acquirer_features.get('strat_is_technology', 0)
        tgt_sector = target_features.get('sector') or target_features.get('strat_is_technology', 0)
        scores['sector_match'] = 1.0 if acq_sector == tgt_sector else 0.3
        
        # Size compatibility (target should be 5-30% of acquirer)
        acq_cap = acquirer_features.get('market_cap') or acquirer_features.get('fin_market_cap')
        tgt_cap = target_features.get('market_cap') or target_features.get('fin_market_cap')
        
        if acq_cap and tgt_cap and acq_cap > 0:
            ratio = tgt_cap / acq_cap
            if 0.05 <= ratio <= 0.30:
                scores['size_compatibility'] = 1.0
            elif ratio < 0.05:
                scores['size_compatibility'] = ratio / 0.05
            elif ratio <= 0.50:
                scores['size_compatibility'] = 1.0 - (ratio - 0.30) / 0.20
            else:
                scores['size_compatibility'] = max(0, 1 - ratio)
        else:
            scores['size_compatibility'] = 0.5
            
        # Margin complement (higher target margin = value creation opportunity)
        acq_margin = acquirer_features.get('profit_margin') or acquirer_features.get('fin_profit_margin')
        tgt_margin = target_features.get('profit_margin') or target_features.get('fin_profit_margin')
        
        if acq_margin is not None and tgt_margin is not None:
            margin_diff = tgt_margin - acq_margin
            scores['margin_complement'] = 0.5 + 0.5 * np.clip(margin_diff * 5, -1, 1)
        else:
            scores['margin_complement'] = 0.5
            
        # Growth alignment
        acq_growth = acquirer_features.get('revenue_growth') or acquirer_features.get('fin_revenue_growth')
        tgt_growth = target_features.get('revenue_growth') or target_features.get('fin_revenue_growth')
        
        if acq_growth is not None and tgt_growth is not None:
            # Both growing = good fit
            if acq_growth > 0 and tgt_growth > 0:
                scores['growth_alignment'] = 0.8 + 0.2 * min(1, tgt_growth / max(acq_growth, 0.01))
            else:
                scores['growth_alignment'] = 0.4
        else:
            scores['growth_alignment'] = 0.5
            
        # Valuation gap (lower target valuation = better deal)
        acq_pe = acquirer_features.get('pe_ratio') or acquirer_features.get('fin_pe_ratio')
        tgt_pe = target_features.get('pe_ratio') or target_features.get('fin_pe_ratio')
        
        if acq_pe and tgt_pe and tgt_pe > 0:
            pe_ratio = acq_pe / tgt_pe
            scores['valuation_gap'] = np.clip(pe_ratio / 2, 0, 1)
        else:
            scores['valuation_gap'] = 0.5
            
        # Geographic overlap (placeholder - would need geographic data)
        scores['geographic_overlap'] = 0.5
        
        # Overall weighted score
        total_weight = sum(self.FEATURE_WEIGHTS.values())
        overall = sum(
            scores.get(k, 0.5) * w 
            for k, w in self.FEATURE_WEIGHTS.items()
        ) / total_weight
        
        scores['overall_fit'] = overall
        
        return scores


class EnsembleRanker:
    """
    Combines multiple signals to rank potential M&A targets.
    
    Signals:
    - Acquisition likelihood (from classifier)
    - Strategic fit (from scorer)
    - Valuation attractiveness
    - Market position
    """
    
    # Signal weights for final ranking
    SIGNAL_WEIGHTS = {
        'acquisition_likelihood': 0.35,
        'strategic_fit': 0.30,
        'valuation_attractiveness': 0.20,
        'market_position': 0.15
    }
    
    def __init__(
        self,
        classifier: Optional[MATargetClassifier] = None,
        fit_scorer: Optional[StrategicFitScorer] = None
    ):
        self.classifier = classifier
        self.fit_scorer = fit_scorer
        
    def rank_targets(
        self,
        candidates_df: pd.DataFrame,
        acquirer_features: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Rank candidate targets.
        
        Args:
            candidates_df: DataFrame with candidate features
            acquirer_features: Optional acquirer data for fit scoring
            
        Returns:
            DataFrame with rankings and scores
        """
        df = candidates_df.copy()
        
        # 1. Acquisition likelihood from classifier
        if self.classifier and self.classifier.is_trained:
            X, _, _ = self.classifier.prepare_data(df)
            df['acquisition_likelihood'] = self.classifier.predict_proba(X)
        else:
            # Use heuristic
            df['acquisition_likelihood'] = 0.5
            
        # 2. Strategic fit if acquirer provided
        if acquirer_features and self.fit_scorer:
            fit_scores = []
            for _, row in df.iterrows():
                target_features = row.to_dict()
                fit = self.fit_scorer.score_fit(acquirer_features, target_features)
                fit_scores.append(fit['overall_fit'])
            df['strategic_fit'] = fit_scores
        else:
            df['strategic_fit'] = 0.5
            
        # 3. Valuation attractiveness (inverse of valuation multiples)
        if 'fin_pe_ratio' in df.columns:
            pe = df['fin_pe_ratio'].fillna(df['fin_pe_ratio'].median())
            df['valuation_attractiveness'] = 1 / (1 + pe / 30)
        elif 'strat_valuation_attractiveness' in df.columns:
            df['valuation_attractiveness'] = df['strat_valuation_attractiveness'].fillna(0.5)
        else:
            df['valuation_attractiveness'] = 0.5
            
        # 4. Market position (based on size and sector activity)
        if 'strat_size_attractiveness' in df.columns:
            df['market_position'] = df['strat_size_attractiveness'].fillna(0.5)
        else:
            df['market_position'] = 0.5
            
        # Compute composite score
        df['target_score'] = sum(
            df[col].fillna(0.5) * weight
            for col, weight in self.SIGNAL_WEIGHTS.items()
            if col in df.columns
        )
        
        # Rank
        df['rank'] = df['target_score'].rank(ascending=False).astype(int)
        df = df.sort_values('rank')
        
        return df


def create_training_dataset(
    features_path: Path,
    transactions_path: Path
) -> pd.DataFrame:
    """
    Create labeled training dataset by matching features to M&A history.
    
    Args:
        features_path: Path to feature matrix CSV
        transactions_path: Path to M&A transactions JSON
        
    Returns:
        DataFrame with features and 'was_acquired' label
    """
    # Load features
    features_df = pd.read_csv(features_path)
    
    # Load transactions
    with open(transactions_path) as f:
        transactions = json.load(f)
    
    # Get acquired tickers
    acquired_tickers = set()
    for t in transactions:
        if t.get('target_ticker'):
            acquired_tickers.add(t['target_ticker'].upper())
        if t.get('target'):
            # Also try to match by name
            pass
            
    # Label features
    features_df['was_acquired'] = features_df['ticker'].str.upper().isin(acquired_tickers).astype(int)
    
    logger.info(f"Created dataset with {len(features_df)} samples, {features_df['was_acquired'].sum()} acquired")
    
    return features_df


def main():
    """Demo ML training and ranking."""
    import argparse
    
    parser = argparse.ArgumentParser(description="M&A ML Models")
    parser.add_argument("--train", action="store_true", help="Train classifier")
    parser.add_argument("--rank", action="store_true", help="Rank targets")
    parser.add_argument("--features", type=str, help="Path to feature matrix CSV")
    parser.add_argument("--acquirer", type=str, help="Acquirer ticker for fit scoring")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    if args.train:
        # Demo with synthetic data
        logger.info("Creating synthetic training data for demo...")
        
        np.random.seed(42)
        n_samples = 500
        n_acquired = 25  # 5% acquired (realistic imbalance)
        
        # Generate synthetic features
        data = {
            'ticker': [f'TICK{i}' for i in range(n_samples)],
            'fin_pe_ratio': np.random.uniform(5, 50, n_samples),
            'fin_profit_margin': np.random.uniform(-0.1, 0.3, n_samples),
            'fin_revenue_growth': np.random.uniform(-0.2, 0.5, n_samples),
            'fin_debt_to_equity': np.random.uniform(0, 3, n_samples),
            'fin_market_cap': np.random.uniform(1e8, 1e11, n_samples),
            'own_institutional_ownership': np.random.uniform(0.3, 0.9, n_samples),
            'strat_sector_ma_activity': np.random.uniform(0.3, 0.95, n_samples),
            'strat_valuation_attractiveness': np.random.uniform(0.2, 0.8, n_samples),
        }
        
        # Create target variable with some signal
        df = pd.DataFrame(data)
        
        # Higher likelihood of acquisition for:
        # - Lower PE, higher margins, more MA activity
        acquisition_prob = (
            0.3 * (1 - df['fin_pe_ratio'] / 50) +
            0.3 * df['fin_profit_margin'] +
            0.2 * df['strat_sector_ma_activity'] +
            0.2 * df['strat_valuation_attractiveness']
        )
        acquisition_prob = (acquisition_prob - acquisition_prob.min()) / (acquisition_prob.max() - acquisition_prob.min())
        
        # Sample based on probability
        df['was_acquired'] = (np.random.random(n_samples) < acquisition_prob * 0.1).astype(int)
        
        # Ensure at least some acquired
        if df['was_acquired'].sum() < 10:
            top_indices = acquisition_prob.nlargest(20).index
            df.loc[top_indices[:10], 'was_acquired'] = 1
        
        print(f"\nTraining data: {len(df)} samples, {df['was_acquired'].sum()} acquired ({df['was_acquired'].mean()*100:.1f}%)")
        
        # Train model
        classifier = MATargetClassifier(model_type="random_forest")
        X, y, features = classifier.prepare_data(df)
        metrics = classifier.train(X, y)
        
        print(f"\nModel Metrics:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
        
        # Feature importance
        importance = classifier.get_feature_importance()
        print(f"\nTop Features:")
        print(importance.head(10).to_string(index=False))
        
        # Save model
        classifier.save()
        
    if args.rank:
        # Demo ranking
        print("\nDemo target ranking...")
        
        # Create sample candidates
        candidates = pd.DataFrame({
            'ticker': ['AAPL', 'NVDA', 'AMD', 'CRM', 'NFLX'],
            'fin_pe_ratio': [28, 65, 45, 120, 35],
            'fin_profit_margin': [0.25, 0.55, 0.05, 0.20, 0.15],
            'fin_market_cap': [3e12, 1.5e12, 2e11, 3e11, 2.5e11],
            'strat_valuation_attractiveness': [0.3, 0.15, 0.5, 0.2, 0.4],
            'strat_size_attractiveness': [0.2, 0.4, 0.8, 0.7, 0.75]
        })
        
        ranker = EnsembleRanker()
        
        # Rank with hypothetical MSFT as acquirer
        acquirer = {
            'market_cap': 2.8e12,
            'profit_margin': 0.35,
            'pe_ratio': 33,
            'revenue_growth': 0.12
        }
        
        ranked = ranker.rank_targets(candidates, acquirer)
        
        print("\nTarget Rankings for MSFT:")
        print(ranked[['ticker', 'rank', 'target_score', 'strategic_fit', 'valuation_attractiveness']].to_string(index=False))


if __name__ == "__main__":
    main()
