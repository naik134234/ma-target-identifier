"""
Database Manager

SQLite database for storing company data, financial metrics, and M&A transactions.
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config.settings import DATABASE_PATH

logger = logging.getLogger(__name__)

Base = declarative_base()


class Company(Base):
    """Company master table."""
    __tablename__ = 'companies'
    
    id = Column(Integer, primary_key=True)
    ticker = Column(String(10), unique=True, nullable=False, index=True)
    name = Column(String(255))
    cik = Column(String(10))
    sector = Column(String(100))
    industry = Column(String(100))
    exchange = Column(String(20))
    country = Column(String(50))
    employees = Column(Integer)
    description = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    
class FinancialMetrics(Base):
    """Financial metrics for a company at a point in time."""
    __tablename__ = 'financial_metrics'
    
    id = Column(Integer, primary_key=True)
    ticker = Column(String(10), nullable=False, index=True)
    report_date = Column(String(10))  # YYYY-MM-DD
    
    # Valuation
    market_cap = Column(Float)
    enterprise_value = Column(Float)
    pe_ratio = Column(Float)
    forward_pe = Column(Float)
    price_to_book = Column(Float)
    ev_to_revenue = Column(Float)
    ev_to_ebitda = Column(Float)
    
    # Profitability
    gross_margin = Column(Float)
    operating_margin = Column(Float)
    profit_margin = Column(Float)
    return_on_assets = Column(Float)
    return_on_equity = Column(Float)
    
    # Growth
    revenue_growth = Column(Float)
    earnings_growth = Column(Float)
    
    # Financial Health
    current_ratio = Column(Float)
    debt_to_equity = Column(Float)
    total_debt = Column(Float)
    total_cash = Column(Float)
    free_cash_flow = Column(Float)
    
    # Ownership
    institutional_ownership = Column(Float)
    insider_ownership = Column(Float)
    
    # Price data
    price = Column(Float)
    fifty_two_week_high = Column(Float)
    fifty_two_week_low = Column(Float)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    

class MATransaction(Base):
    """M&A transaction record."""
    __tablename__ = 'ma_transactions'
    
    id = Column(Integer, primary_key=True)
    acquirer = Column(String(255), nullable=False)
    acquirer_ticker = Column(String(10), index=True)
    target = Column(String(255), nullable=False)
    target_ticker = Column(String(10), index=True)
    
    announced_date = Column(String(10))
    completed_date = Column(String(10))
    deal_value = Column(Float)
    deal_type = Column(String(50))  # Merger, Acquisition, LBO, etc.
    payment_type = Column(String(50))  # Cash, Stock, Mixed
    premium_paid = Column(Float)  # Percentage premium
    sector = Column(String(100))
    status = Column(String(20))  # Announced, Completed, Failed
    source = Column(String(100))
    
    created_at = Column(DateTime, default=datetime.utcnow)


class DatabaseManager:
    """
    Manages database operations for M&A target identification.
    
    Provides:
    - Company data storage
    - Financial metrics history
    - M&A transaction records
    - Query utilities
    """
    
    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or DATABASE_PATH
        self.engine = create_engine(f'sqlite:///{self.db_path}')
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine)
        
    def get_session(self):
        """Get a new database session."""
        return self.Session()
    
    # Company operations
    def upsert_company(self, data: Dict[str, Any]) -> bool:
        """Insert or update a company record."""
        session = self.get_session()
        try:
            company = session.query(Company).filter_by(ticker=data['ticker']).first()
            
            if company:
                for key, value in data.items():
                    if hasattr(company, key):
                        setattr(company, key, value)
            else:
                company = Company(**data)
                session.add(company)
                
            session.commit()
            return True
        except Exception as e:
            logger.error(f"Error upserting company: {e}")
            session.rollback()
            return False
        finally:
            session.close()
    
    def get_company(self, ticker: str) -> Optional[Dict]:
        """Get company by ticker."""
        session = self.get_session()
        try:
            company = session.query(Company).filter_by(ticker=ticker.upper()).first()
            if company:
                return {c.name: getattr(company, c.name) for c in company.__table__.columns}
            return None
        finally:
            session.close()
    
    def get_all_companies(self) -> List[Dict]:
        """Get all companies."""
        session = self.get_session()
        try:
            companies = session.query(Company).all()
            return [
                {c.name: getattr(company, c.name) for c in company.__table__.columns}
                for company in companies
            ]
        finally:
            session.close()
    
    # Financial metrics operations
    def add_financial_metrics(self, data: Dict[str, Any]) -> bool:
        """Add financial metrics for a company."""
        session = self.get_session()
        try:
            metrics = FinancialMetrics(**data)
            session.add(metrics)
            session.commit()
            return True
        except Exception as e:
            logger.error(f"Error adding metrics: {e}")
            session.rollback()
            return False
        finally:
            session.close()
    
    def get_latest_metrics(self, ticker: str) -> Optional[Dict]:
        """Get most recent financial metrics for a company."""
        session = self.get_session()
        try:
            metrics = session.query(FinancialMetrics)\
                .filter_by(ticker=ticker.upper())\
                .order_by(FinancialMetrics.created_at.desc())\
                .first()
            if metrics:
                return {c.name: getattr(metrics, c.name) for c in metrics.__table__.columns}
            return None
        finally:
            session.close()
    
    def get_metrics_history(self, ticker: str) -> List[Dict]:
        """Get all historical metrics for a company."""
        session = self.get_session()
        try:
            metrics_list = session.query(FinancialMetrics)\
                .filter_by(ticker=ticker.upper())\
                .order_by(FinancialMetrics.report_date.desc())\
                .all()
            return [
                {c.name: getattr(m, c.name) for c in m.__table__.columns}
                for m in metrics_list
            ]
        finally:
            session.close()
    
    # M&A transaction operations
    def add_transaction(self, data: Dict[str, Any]) -> bool:
        """Add an M&A transaction."""
        session = self.get_session()
        try:
            transaction = MATransaction(**data)
            session.add(transaction)
            session.commit()
            return True
        except Exception as e:
            logger.error(f"Error adding transaction: {e}")
            session.rollback()
            return False
        finally:
            session.close()
    
    def add_transactions_bulk(self, transactions: List[Dict[str, Any]]) -> int:
        """Add multiple transactions at once."""
        session = self.get_session()
        count = 0
        try:
            for data in transactions:
                transaction = MATransaction(**data)
                session.add(transaction)
                count += 1
            session.commit()
            return count
        except Exception as e:
            logger.error(f"Error adding transactions: {e}")
            session.rollback()
            return 0
        finally:
            session.close()
    
    def get_transactions_by_acquirer(self, acquirer_ticker: str) -> List[Dict]:
        """Get all transactions by an acquirer."""
        session = self.get_session()
        try:
            transactions = session.query(MATransaction)\
                .filter_by(acquirer_ticker=acquirer_ticker.upper())\
                .order_by(MATransaction.announced_date.desc())\
                .all()
            return [
                {c.name: getattr(t, c.name) for c in t.__table__.columns}
                for t in transactions
            ]
        finally:
            session.close()
    
    def get_acquired_companies(self) -> List[str]:
        """Get list of all acquired company tickers."""
        session = self.get_session()
        try:
            results = session.query(MATransaction.target_ticker)\
                .filter(MATransaction.target_ticker.isnot(None))\
                .filter(MATransaction.status == 'Completed')\
                .distinct()\
                .all()
            return [r[0] for r in results if r[0]]
        finally:
            session.close()
    
    def get_all_transactions(self) -> List[Dict]:
        """Get all M&A transactions."""
        session = self.get_session()
        try:
            transactions = session.query(MATransaction).all()
            return [
                {c.name: getattr(t, c.name) for c in t.__table__.columns}
                for t in transactions
            ]
        finally:
            session.close()
    
    # Query utilities
    def get_potential_targets(
        self,
        min_market_cap: float = 100_000_000,
        max_market_cap: float = 50_000_000_000,
        sector: Optional[str] = None
    ) -> List[Dict]:
        """
        Get companies that match target criteria.
        
        Args:
            min_market_cap: Minimum market cap
            max_market_cap: Maximum market cap
            sector: Optional sector filter
            
        Returns:
            List of company dicts meeting criteria
        """
        session = self.get_session()
        try:
            # Get latest metrics for each company
            query = session.query(Company, FinancialMetrics)\
                .join(FinancialMetrics, Company.ticker == FinancialMetrics.ticker)
            
            # Apply filters
            query = query.filter(
                FinancialMetrics.market_cap >= min_market_cap,
                FinancialMetrics.market_cap <= max_market_cap
            )
            
            if sector:
                query = query.filter(Company.sector == sector)
            
            results = query.all()
            
            targets = []
            for company, metrics in results:
                target = {c.name: getattr(company, c.name) for c in company.__table__.columns}
                target.update({c.name: getattr(metrics, c.name) for c in metrics.__table__.columns})
                targets.append(target)
                
            return targets
        finally:
            session.close()


def main():
    """Test database manager."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Database management")
    parser.add_argument("--init", action="store_true", help="Initialize database")
    parser.add_argument("--stats", action="store_true", help="Show database stats")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    db = DatabaseManager()
    
    if args.init:
        logger.info(f"Database initialized at {db.db_path}")
        
    if args.stats:
        companies = db.get_all_companies()
        transactions = db.get_all_transactions()
        
        print(f"Companies: {len(companies)}")
        print(f"M&A Transactions: {len(transactions)}")


if __name__ == "__main__":
    main()
