"""
Data Cleaning Utilities

Handles missing values, outliers, type conversions, and consistency checks
for financial data used in M&A target identification.
"""
import logging
from typing import Optional, Dict, List, Any, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataCleaner:
    """
    Cleans and preprocesses financial data for ML models.
    
    Handles:
    - Missing value imputation
    - Outlier detection and treatment
    - Data type standardization
    - Feature scaling
    - Consistency validation
    """
    
    # Financial ratios that should be bounded
    BOUNDED_RATIOS = {
        "pe_ratio": (-100, 1000),
        "forward_pe": (-100, 500),
        "price_to_book": (-10, 100),
        "profit_margin": (-5, 1),
        "operating_margin": (-5, 1),
        "gross_margin": (-1, 1),
        "return_on_assets": (-2, 2),
        "return_on_equity": (-5, 5),
        "current_ratio": (0, 50),
        "debt_to_equity": (-5, 100),
        "revenue_growth": (-1, 10),
        "earnings_growth": (-10, 100),
        "dividend_yield": (0, 1),
        "payout_ratio": (0, 5)
    }
    
    # Columns that should be positive
    POSITIVE_COLUMNS = [
        "market_cap", "enterprise_value", "total_assets",
        "total_revenue", "shares_outstanding", "volume",
        "employees"
    ]
    
    def __init__(self):
        self.stats = {}  # Store computed statistics
        
    def clean_dataframe(
        self,
        df: pd.DataFrame,
        handle_missing: str = "median",
        handle_outliers: str = "clip",
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Apply full cleaning pipeline to a DataFrame.
        
        Args:
            df: Input DataFrame
            handle_missing: Strategy for missing values ('drop', 'median', 'mean', 'zero')
            handle_outliers: Strategy for outliers ('clip', 'remove', 'none')
            verbose: Print cleaning statistics
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        original_shape = df.shape
        
        # 1. Drop duplicate rows
        df = df.drop_duplicates()
        
        # 2. Standardize column names
        df.columns = df.columns.str.lower().str.replace(' ', '_')
        
        # 3. Convert numeric columns
        df = self._convert_numeric_columns(df)
        
        # 4. Handle missing values
        df = self._handle_missing_values(df, strategy=handle_missing)
        
        # 5. Handle outliers in ratio columns
        df = self._handle_outliers(df, strategy=handle_outliers)
        
        # 6. Validate positive columns
        df = self._validate_positive_columns(df)
        
        if verbose:
            logger.info(f"Cleaning complete: {original_shape} -> {df.shape}")
            logger.info(f"Missing values remaining: {df.isnull().sum().sum()}")
            
        return df
    
    def _convert_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns to appropriate numeric types."""
        for col in df.columns:
            if df[col].dtype == 'object':
                # Try to convert to numeric
                numeric_vals = pd.to_numeric(df[col], errors='coerce')
                if numeric_vals.notna().sum() > 0.5 * len(df):
                    df[col] = numeric_vals
                    
        return df
    
    def _handle_missing_values(
        self,
        df: pd.DataFrame,
        strategy: str = "median"
    ) -> pd.DataFrame:
        """
        Handle missing values in DataFrame.
        
        Args:
            df: Input DataFrame
            strategy: 'drop', 'median', 'mean', 'zero', 'forward_fill'
            
        Returns:
            DataFrame with missing values handled
        """
        if strategy == "drop":
            # Drop rows with any missing values
            df = df.dropna()
            
        elif strategy == "median":
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                self.stats[f"{col}_median"] = median_val
                
        elif strategy == "mean":
            # Fill numeric columns with mean
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                mean_val = df[col].mean()
                df[col] = df[col].fillna(mean_val)
                self.stats[f"{col}_mean"] = mean_val
                
        elif strategy == "zero":
            # Fill missing with zero
            df = df.fillna(0)
            
        elif strategy == "forward_fill":
            # Forward fill (useful for time series)
            df = df.ffill()
            
        return df
    
    def _handle_outliers(
        self,
        df: pd.DataFrame,
        strategy: str = "clip"
    ) -> pd.DataFrame:
        """
        Handle outliers in ratio columns.
        
        Args:
            df: Input DataFrame
            strategy: 'clip', 'remove', 'winsorize', 'none'
            
        Returns:
            DataFrame with outliers handled
        """
        if strategy == "none":
            return df
            
        for col, (lower, upper) in self.BOUNDED_RATIOS.items():
            if col in df.columns:
                if strategy == "clip":
                    df[col] = df[col].clip(lower=lower, upper=upper)
                elif strategy == "remove":
                    mask = (df[col] >= lower) & (df[col] <= upper)
                    df = df[mask]
                elif strategy == "winsorize":
                    # Winsorize at 1st and 99th percentile
                    q01 = df[col].quantile(0.01)
                    q99 = df[col].quantile(0.99)
                    df[col] = df[col].clip(lower=q01, upper=q99)
                    
        return df
    
    def _validate_positive_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure positive-only columns have valid values."""
        for col in self.POSITIVE_COLUMNS:
            if col in df.columns:
                # Replace negative values with NaN or zero
                df.loc[df[col] < 0, col] = np.nan
                
        return df
    
    def detect_outliers_iqr(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        multiplier: float = 1.5
    ) -> pd.DataFrame:
        """
        Detect outliers using IQR method.
        
        Args:
            df: Input DataFrame
            columns: Columns to check (default: all numeric)
            multiplier: IQR multiplier (default 1.5)
            
        Returns:
            Boolean DataFrame with True for outliers
        """
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
            
        outliers = pd.DataFrame(index=df.index)
        
        for col in columns:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - multiplier * IQR
                upper_bound = Q3 + multiplier * IQR
                
                outliers[col] = (df[col] < lower_bound) | (df[col] > upper_bound)
                
        return outliers
    
    def compute_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute summary statistics for data quality assessment.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dict with data quality metrics
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        stats = {
            "n_rows": len(df),
            "n_columns": len(df.columns),
            "n_numeric_columns": len(numeric_cols),
            "missing_values": df.isnull().sum().to_dict(),
            "missing_pct": (df.isnull().sum() / len(df) * 100).to_dict(),
            "dtypes": df.dtypes.astype(str).to_dict()
        }
        
        # Compute basic stats for numeric columns
        for col in numeric_cols:
            stats[col] = {
                "mean": df[col].mean(),
                "std": df[col].std(),
                "min": df[col].min(),
                "max": df[col].max(),
                "median": df[col].median(),
                "q25": df[col].quantile(0.25),
                "q75": df[col].quantile(0.75)
            }
            
        return stats
    
    def normalize_company_names(self, names: pd.Series) -> pd.Series:
        """
        Normalize company names for matching.
        
        Removes common suffixes like Inc., Corp., Ltd., etc.
        """
        if names.dtype != 'object':
            return names
            
        normalized = names.str.upper()
        
        # Remove common suffixes
        suffixes = [
            r'\s*,?\s*INC\.?$',
            r'\s*,?\s*CORP\.?$',
            r'\s*,?\s*CORPORATION$',
            r'\s*,?\s*LTD\.?$',
            r'\s*,?\s*LLC\.?$',
            r'\s*,?\s*PLC\.?$',
            r'\s*,?\s*CO\.?$',
            r'\s*,?\s*COMPANY$',
            r'\s*,?\s*THE$',
            r'\s*,?\s*HOLDINGS?$'
        ]
        
        for suffix in suffixes:
            normalized = normalized.str.replace(suffix, '', regex=True)
            
        # Remove extra whitespace
        normalized = normalized.str.strip()
        normalized = normalized.str.replace(r'\s+', ' ', regex=True)
        
        return normalized
    
    def merge_datasets(
        self,
        left: pd.DataFrame,
        right: pd.DataFrame,
        left_on: str,
        right_on: str,
        how: str = "left"
    ) -> pd.DataFrame:
        """
        Merge datasets with company name normalization.
        
        Args:
            left: Left DataFrame
            right: Right DataFrame
            left_on: Column to join on from left
            right_on: Column to join on from right
            how: Join type ('left', 'right', 'inner', 'outer')
            
        Returns:
            Merged DataFrame
        """
        left = left.copy()
        right = right.copy()
        
        # Create normalized keys
        left['_join_key'] = self.normalize_company_names(left[left_on])
        right['_join_key'] = self.normalize_company_names(right[right_on])
        
        # Merge
        merged = pd.merge(left, right, on='_join_key', how=how, suffixes=('', '_right'))
        
        # Drop join key
        merged = merged.drop(columns=['_join_key'])
        
        return merged


def main():
    """Test data cleaner."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Data cleaning utilities")
    parser.add_argument("--test", action="store_true", help="Run test")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    if args.test:
        # Create sample data with issues
        data = {
            "ticker": ["AAPL", "MSFT", "GOOGL", "AMZN", None],
            "pe_ratio": [25.5, -1000, 150, 50, 30],  # -1000 is outlier
            "market_cap": [2.5e12, 2.2e12, 1.5e12, -1e12, 1e12],  # -1e12 invalid
            "profit_margin": [0.25, None, 0.30, 0.05, 0.15],  # Missing value
            "revenue_growth": [0.10, 0.15, 500, 0.20, 0.08]  # 500 is outlier
        }
        
        df = pd.DataFrame(data)
        print("Original data:")
        print(df)
        print()
        
        cleaner = DataCleaner()
        cleaned = cleaner.clean_dataframe(df)
        
        print("Cleaned data:")
        print(cleaned)
        print()
        
        # Show outlier detection
        outliers = cleaner.detect_outliers_iqr(df)
        print("Outliers detected:")
        print(outliers)


if __name__ == "__main__":
    main()
