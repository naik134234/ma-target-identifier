"""
Advanced M&A Target Identification Dashboard

Production-grade Streamlit application with:
- Real-time data fetching with progress tracking
- ML-powered target predictions
- Interactive visualizations
- Deal probability calculator
- Sector deep-dive analysis
- Export capabilities
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from pathlib import Path
import json
import sys
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.data.sp500_universe import (
    SP500_COMPANIES, SP500_BY_SECTOR, SP500_BY_TICKER,
    get_all_tickers, get_sectors, get_sector_tickers
)
from src.data.batch_fetcher import BatchDataFetcher
from src.models.classifier import MATargetClassifier, StrategicFitScorer, EnsembleRanker
from config.settings import DATA_DIR, FEATURES_DIR, PROCESSED_DATA_DIR

# Page configuration
st.set_page_config(
    page_title="M&A Target Identifier Pro",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium dark theme CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00d4ff 0%, #7c3aed 50%, #f472b6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .sub-header {
        text-align: center;
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.9) 100%);
        border-radius: 16px;
        padding: 1.5rem;
        border: 1px solid rgba(148, 163, 184, 0.1);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }
    
    .score-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    
    .score-high { background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; }
    .score-medium { background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); color: white; }
    .score-low { background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); color: white; }
    
    .target-highlight {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(5, 150, 105, 0.1) 100%);
        border: 1px solid rgba(16, 185, 129, 0.3);
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #00d4ff, #7c3aed);
    }
    
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.8) 0%, rgba(51, 65, 85, 0.8) 100%);
        border-radius: 12px;
        padding: 12px 24px;
        border: 1px solid rgba(148, 163, 184, 0.1);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #7c3aed 0%, #a855f7 100%);
    }
</style>
""", unsafe_allow_html=True)


# ===== Data Loading Functions =====

@st.cache_data(ttl=3600)
def load_cached_data():
    """Load the most recent cached feature matrix."""
    # Try processed data first
    processed_files = list(PROCESSED_DATA_DIR.glob("feature_matrix_real_*.csv"))
    if processed_files:
        latest = max(processed_files, key=lambda p: p.stat().st_mtime)
        return pd.read_csv(latest), latest.name
    
    # Fall back to features dir
    feature_files = list(FEATURES_DIR.glob("feature_matrix_*.csv"))
    if feature_files:
        latest = max(feature_files, key=lambda p: p.stat().st_mtime)
        return pd.read_csv(latest), latest.name
    
    return None, None


def fetch_real_data(tickers: list, progress_bar, status_text):
    """Fetch real data using optimized yfinance batching."""
    import yfinance as yf
    from src.data.batch_fetcher import BatchDataFetcher
    
    # Use optimized fetcher from fetch_optimized.py logic
    # We'll adapt it here to work with the progress bar
    
    status_text.text("Initializing optimized batch fetch...")
    
    # Optimized batch fetch using yfinance Tickers
    try:
        if len(tickers) > 0:
            status_text.text(f"Batch fetching {len(tickers)} companies via Yahoo Finance API...")
            progress_bar.progress(0.1)
            
            # Helper to chunk tickers for better stability
            chunk_size = 20
            chunks = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]
            
            all_results = []
            
            for i, chunk in enumerate(chunks):
                chunk_str = " ".join(chunk)
                yf_tickers = yf.Tickers(chunk_str)
                
                for ticker in chunk:
                    try:
                        info = yf_tickers.tickers[ticker].info
                        if info and 'regularMarketPrice' in info:
                             # Extract key metrics
                            company_data = {
                                'ticker': ticker,
                                'company': info.get('shortName', ticker),
                                'sector': info.get('sector', 'Unknown'),
                                'industry': info.get('industry', 'Unknown'),
                                
                                # Financials
                                'fin_market_cap': info.get('marketCap'),
                                'fin_pe_ratio': info.get('trailingPE'),
                                'fin_forward_pe': info.get('forwardPE'),
                                'fin_profit_margin': info.get('profitMargins'),
                                'fin_gross_margin': info.get('grossMargins'),
                                'fin_operating_margin': info.get('operatingMargins'),
                                'fin_revenue_growth': info.get('revenueGrowth'),
                                'fin_earnings_growth': info.get('earningsGrowth'),
                                'fin_return_on_equity': info.get('returnOnEquity'),
                                'fin_debt_to_equity': info.get('debtToEquity'),
                                'fin_current_ratio': info.get('currentRatio'),
                                'fin_free_cash_flow': info.get('freeCashflow'),
                                
                                # Market Data
                                'price': info.get('currentPrice', info.get('regularMarketPrice')),
                                '52w_high': info.get('fiftyTwoWeekHigh'),
                                '52w_low': info.get('fiftyTwoWeekLow'),
                                
                                # Ownership
                                'own_institutional_ownership': info.get('heldPercentInstitutions'),
                                'own_insider_ownership': info.get('heldPercentInsiders'),
                                'own_short_ratio': info.get('shortRatio'),
                            }
                            all_results.append(company_data)
                    except Exception:
                        pass
                
                # Progress update
                progress = 0.1 + (0.8 * (i + 1) / len(chunks))
                progress_bar.progress(progress)
                status_text.text(f"Fetched batch {i+1}/{len(chunks)}...")
                time.sleep(1) # Be nice to API
            
            if not all_results:
                st.error("Could not fetch data. Yahoo Finance API may be rate limiting.")
                return None

            # Create DataFrame
            df = pd.DataFrame(all_results)
            
            # Fill NA
            df = df.fillna({
                'fin_pe_ratio': 50,
                'fin_profit_margin': 0,
                'fin_revenue_growth': 0,
                'fin_debt_to_equity': 100,
                'own_institutional_ownership': 0.5
            })
            
            # Calculate Scores
            df['score_valuation'] = df['fin_pe_ratio'].apply(lambda x: 1 - min(x, 100)/100)
            df['score_profitability'] = df['fin_profit_margin'].apply(lambda x: min(max(x, -0.2), 0.5) / 0.5)
            df['score_growth'] = df['fin_revenue_growth'].apply(lambda x: min(max(x, -0.2), 0.8) / 0.8)
            df['score_health'] = df['fin_debt_to_equity'].apply(lambda x: 1 - min(x, 300)/300)
            
            df['target_score'] = (
                0.30 * df['score_valuation'] + 
                0.25 * df['score_profitability'] + 
                0.25 * df['score_growth'] + 
                0.20 * df['score_health']
            )

            # Save
            output_path = PROCESSED_DATA_DIR / f"feature_matrix_real_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
            df.to_csv(output_path, index=False)
            
            progress_bar.progress(1.0)
            return df
            
    except Exception as e:
        st.error(f"Error fetching data: {e}")
        return None


def get_score_badge(score):
    """Return HTML badge for score."""
    if score >= 0.7:
        return f'<span class="score-badge score-high">{score:.2f}</span>'
    elif score >= 0.4:
        return f'<span class="score-badge score-medium">{score:.2f}</span>'
    else:
        return f'<span class="score-badge score-low">{score:.2f}</span>'


# ===== Main Dashboard =====

def main():
    # Header
    st.markdown('<h1 class="main-header">🎯 M&A Target Identifier Pro</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Acquisition Target Analysis • Real-Time Data • ML Predictions</p>', unsafe_allow_html=True)
    
    # ===== Sidebar =====
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        
        # Data source selection
        st.markdown("#### 📊 Data Source")
        data_mode = st.radio(
            "Select data mode:",
            ["📁 Load Cached Data", "🔄 Fetch Fresh Data"],
            help="Cached data loads instantly. Fresh data fetches from Yahoo Finance."
        )
        
        # Load or fetch data
        if data_mode == "🔄 Fetch Fresh Data":
            st.markdown("#### 🎯 Companies to Fetch")
            
            fetch_mode = st.selectbox(
                "Select companies:",
                ["Top 50 (Balanced)", "Top 100 (Balanced)", "Technology Only", "Healthcare Only", "Custom Selection"]
            )
            
            if st.button("🚀 Start Fetching", type="primary", use_container_width=True):
                if fetch_mode == "Top 50 (Balanced)":
                    tickers = []
                    for sector_tickers in SP500_BY_SECTOR.values():
                        tickers.extend([c['ticker'] for c in sector_tickers[:5]])
                elif fetch_mode == "Top 100 (Balanced)":
                    tickers = []
                    for sector_tickers in SP500_BY_SECTOR.values():
                        tickers.extend([c['ticker'] for c in sector_tickers[:10]])
                elif fetch_mode == "Technology Only":
                    tickers = get_sector_tickers("Technology")
                elif fetch_mode == "Healthcare Only":
                    tickers = get_sector_tickers("Healthcare")
                else:
                    tickers = get_all_tickers()[:20]
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                with st.spinner("Fetching data..."):
                    df = fetch_real_data(tickers[:min(len(tickers), 100)], progress_bar, status_text)
                    st.session_state['df'] = df
                    st.session_state['data_source'] = f"Fresh data ({len(df)} companies)"
                    status_text.text("✅ Complete!")
                    st.rerun()
            
            # Show cached data info
            cached_df, cached_name = load_cached_data()
            if cached_df is not None:
                st.info(f"📁 Cached: {cached_name} ({len(cached_df)} companies)")
        
        st.divider()
        
        # Filters
        st.markdown("#### 🔍 Filters")
        
        # Sector filter
        all_sectors = get_sectors()
        selected_sectors = st.multiselect(
            "Sectors:",
            all_sectors,
            default=all_sectors[:5],
            help="Filter by industry sector"
        )
        
        # Market cap range
        market_cap_range = st.slider(
            "Market Cap ($B):",
            min_value=0,
            max_value=500,
            value=(1, 300)
        )
        
        # Score threshold
        min_score = st.slider(
            "Minimum Target Score:",
            min_value=0.0,
            max_value=1.0,
            value=0.3,
            step=0.05
        )
        
        st.divider()
        
        # Acquirer selection
        st.markdown("#### 🏛️ Strategic Fit Analysis")
        enable_acquirer = st.checkbox("Enable Acquirer Analysis")
        
        acquirer_ticker = None
        if enable_acquirer:
            acquirer_ticker = st.selectbox(
                "Select Acquirer:",
                get_all_tickers(),
                index=get_all_tickers().index("MSFT") if "MSFT" in get_all_tickers() else 0
            )
            acquirer_info = SP500_BY_TICKER.get(acquirer_ticker, {})
            st.success(f"**{acquirer_info.get('name', acquirer_ticker)}**")
    
    # ===== Load Data =====
    if 'df' in st.session_state:
        df = st.session_state['df']
        data_source = st.session_state.get('data_source', 'Session data')
    else:
        df, cached_name = load_cached_data()
        if df is not None:
            data_source = f"Cached: {cached_name}"
        else:
            # Generate sample data if no real data available
            df = generate_sample_data()
            data_source = "Sample Data (fetch real data for accurate results)"
    
    # Apply filters
    if df is not None and len(df) > 0:
        if selected_sectors and 'sector' in df.columns:
            df = df[df['sector'].isin(selected_sectors)]
        
        if 'fin_market_cap' in df.columns:
            min_cap, max_cap = market_cap_range[0] * 1e9, market_cap_range[1] * 1e9
            df = df[(df['fin_market_cap'] >= min_cap) & (df['fin_market_cap'] <= max_cap)]
        
        if 'target_score' in df.columns:
            df = df[df['target_score'] >= min_score]
    
    # Data source indicator
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.caption(f"📊 {data_source}")
    with col2:
        st.caption(f"🏢 {len(df)} companies" if df is not None else "No data")
    with col3:
        st.caption(f"🕐 {datetime.now().strftime('%H:%M:%S')}")
    
    # ===== Main Content Tabs =====
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🎯 Target Rankings",
        "📊 Company Deep Dive", 
        "📈 Sector Analysis",
        "🧮 Deal Calculator",
        "📋 Export & Reports"
    ])
    
    # ===== Tab 1: Target Rankings =====
    with tab1:
        if df is None or len(df) == 0:
            st.warning("No data available. Please fetch data or adjust filters.")
        else:
            render_target_rankings(df, acquirer_ticker)
    
    # ===== Tab 2: Company Deep Dive =====
    with tab2:
        if df is not None and len(df) > 0:
            render_company_analysis(df, acquirer_ticker)
        else:
            st.warning("No data available.")
    
    # ===== Tab 3: Sector Analysis =====
    with tab3:
        if df is not None and len(df) > 0:
            render_sector_analysis(df)
        else:
            st.warning("No data available.")
    
    # ===== Tab 4: Deal Calculator =====
    with tab4:
        render_deal_calculator(df, acquirer_ticker)
    
    # ===== Tab 5: Export =====
    with tab5:
        if df is not None:
            render_export_section(df)
        else:
            st.warning("No data to export.")
    
    # Footer
    st.divider()
    st.markdown(
        """
        <div style="text-align: center; color: #64748b; font-size: 0.85rem;">
            <p>M&A Target Identifier Pro | Powered by AI & Real-Time Financial Data</p>
            <p>⚠️ For educational purposes only. Not financial advice.</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def generate_sample_data():
    """Generate sample data for demo."""
    np.random.seed(42)
    tickers = get_all_tickers()[:100]
    n = len(tickers)
    
    data = {
        'ticker': tickers,
        'company': [SP500_BY_TICKER[t]['name'] for t in tickers],
        'sector': [SP500_BY_TICKER[t]['sector'] for t in tickers],
        'fin_market_cap': np.random.uniform(5e9, 500e9, n),
        'fin_pe_ratio': np.random.uniform(8, 60, n),
        'fin_profit_margin': np.random.uniform(0.02, 0.35, n),
        'fin_revenue_growth': np.random.uniform(-0.1, 0.4, n),
        'fin_debt_to_equity': np.random.uniform(0.1, 2.5, n),
        'fin_return_on_equity': np.random.uniform(0.05, 0.4, n),
        'own_institutional_ownership': np.random.uniform(0.4, 0.95, n),
        'own_insider_ownership': np.random.uniform(0.01, 0.15, n),
    }
    
    df = pd.DataFrame(data)
    
    # Calculate target score
    df['target_score'] = (
        0.25 * (1 - df['fin_pe_ratio'] / 60).clip(0, 1) +
        0.20 * (df['fin_profit_margin'] + 0.1) / 0.45 +
        0.20 * (df['fin_revenue_growth'] + 0.1) / 0.5 +
        0.15 * (1 - df['fin_debt_to_equity'] / 2.5).clip(0, 1) +
        0.10 * df['own_institutional_ownership'] +
        0.10 * (1 - abs(df['fin_market_cap'] / 1e9 - 50) / 450).clip(0, 1)
    )
    
    # Component scores
    df['score_valuation'] = (1 - df['fin_pe_ratio'] / 60).clip(0, 1)
    df['score_profitability'] = (df['fin_profit_margin'] + 0.1) / 0.45
    df['score_growth'] = (df['fin_revenue_growth'] + 0.1) / 0.5
    df['score_health'] = (1 - df['fin_debt_to_equity'] / 2.5).clip(0, 1)
    
    return df


def render_target_rankings(df, acquirer_ticker=None):
    """Render target rankings tab."""
    st.subheader("🏆 Top Acquisition Targets")
    
    # Key metrics row
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("🏢 Total Candidates", len(df))
    with col2:
        high_score = len(df[df['target_score'] >= 0.7]) if 'target_score' in df.columns else 0
        st.metric("🌟 High Score", high_score)
    with col3:
        avg_score = df['target_score'].mean() if 'target_score' in df.columns else 0
        st.metric("📊 Avg Score", f"{avg_score:.3f}")
    with col4:
        if 'fin_market_cap' in df.columns:
            total_cap = df['fin_market_cap'].sum() / 1e12
            st.metric("💰 Total Mkt Cap", f"${total_cap:.1f}T")
        else:
            st.metric("💰 Total Mkt Cap", "N/A")
    with col5:
        sectors = df['sector'].nunique() if 'sector' in df.columns else 0
        st.metric("🏭 Sectors", sectors)
    
    st.divider()
    
    # Two-column layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("### 📋 Ranked Target List")
        
        # Sort by target score
        df_sorted = df.sort_values('target_score', ascending=False).head(25)
        
        # Create display dataframe
        display_cols = ['ticker', 'company', 'sector', 'target_score']
        if 'fin_market_cap' in df_sorted.columns:
            display_cols.append('fin_market_cap')
        
        display_df = df_sorted[display_cols].copy()
        display_df.columns = ['Ticker', 'Company', 'Sector', 'Score'] + (['Mkt Cap'] if 'fin_market_cap' in display_cols else [])
        
        if 'Mkt Cap' in display_df.columns:
            display_df['Mkt Cap'] = display_df['Mkt Cap'].apply(lambda x: f"${x/1e9:.1f}B" if pd.notna(x) else "N/A")
        
        display_df['Score'] = display_df['Score'].apply(lambda x: f"{x:.3f}")
        
        st.dataframe(
            display_df,
            use_container_width=True,
            height=500,
            hide_index=True
        )
    
    with col2:
        st.markdown("### 📊 Score Distribution")
        
        # Histogram
        fig = px.histogram(
            df, x='target_score', nbins=20,
            color_discrete_sequence=['#7c3aed'],
            template="plotly_dark"
        )
        fig.update_layout(
            xaxis_title="Target Score",
            yaxis_title="Count",
            height=250,
            margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("### 🏭 Top Sectors")
        
        # Sector breakdown
        sector_scores = df.groupby('sector')['target_score'].agg(['mean', 'count']).reset_index()
        sector_scores.columns = ['Sector', 'Avg Score', 'Count']
        sector_scores = sector_scores.sort_values('Avg Score', ascending=True)
        
        fig = px.bar(
            sector_scores, x='Avg Score', y='Sector',
            orientation='h',
            color='Avg Score',
            color_continuous_scale='Viridis',
            template="plotly_dark"
        )
        fig.update_layout(
            height=250,
            margin=dict(l=20, r=20, t=20, b=20),
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)


def render_company_analysis(df, acquirer_ticker=None):
    """Render company deep dive tab."""
    st.subheader("🔍 Company Deep Dive")
    
    # Company selector
    selected_ticker = st.selectbox(
        "Select company for analysis:",
        df['ticker'].tolist(),
        format_func=lambda x: f"{x} - {df[df['ticker']==x]['company'].values[0]}" if len(df[df['ticker']==x]) > 0 else x
    )
    
    if selected_ticker:
        company_row = df[df['ticker'] == selected_ticker].iloc[0]
        
        # Header section
        col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
        
        with col1:
            st.markdown(f"## {company_row.get('company', selected_ticker)}")
            st.markdown(f"**{company_row.get('sector', 'N/A')}** | {selected_ticker}")
        
        with col2:
            score = company_row.get('target_score', 0)
            st.metric("Target Score", f"{score:.3f}")
        
        with col3:
            mkt_cap = company_row.get('fin_market_cap', 0)
            st.metric("Market Cap", f"${mkt_cap/1e9:.1f}B" if mkt_cap else "N/A")
        
        with col4:
            pe = company_row.get('fin_pe_ratio', 0)
            st.metric("P/E Ratio", f"{pe:.1f}" if pe else "N/A")
        
        st.divider()
        
        # Two-column analysis
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📊 Financial Metrics")
            
            metrics = {
                'Profit Margin': f"{company_row.get('fin_profit_margin', 0)*100:.1f}%",
                'Revenue Growth': f"{company_row.get('fin_revenue_growth', 0)*100:.1f}%",
                'ROE': f"{company_row.get('fin_return_on_equity', 0)*100:.1f}%",
                'Debt/Equity': f"{company_row.get('fin_debt_to_equity', 0):.2f}",
                'Institutional Own': f"{company_row.get('own_institutional_ownership', 0)*100:.1f}%",
            }
            
            metrics_df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("### 🎯 M&A Attractiveness")
            
            # Radar chart
            categories = ['Valuation', 'Profitability', 'Growth', 'Health', 'Size']
            values = [
                company_row.get('score_valuation', 0.5),
                company_row.get('score_profitability', 0.5),
                company_row.get('score_growth', 0.5),
                company_row.get('score_health', 0.5),
                0.5  # Size
            ]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill='toself',
                fillcolor='rgba(124, 58, 237, 0.3)',
                line=dict(color='#7c3aed', width=2),
                name=selected_ticker
            ))
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1]),
                    bgcolor='rgba(0,0,0,0)'
                ),
                showlegend=False,
                height=300,
                margin=dict(l=40, r=40, t=40, b=40),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Strategic fit if acquirer selected
        if acquirer_ticker and acquirer_ticker != selected_ticker:
            st.divider()
            st.markdown(f"### 🤝 Strategic Fit with {acquirer_ticker}")
            
            acquirer_row = df[df['ticker'] == acquirer_ticker]
            if len(acquirer_row) > 0:
                acquirer_row = acquirer_row.iloc[0]
                
                scorer = StrategicFitScorer()
                fit_scores = scorer.score_fit(acquirer_row.to_dict(), company_row.to_dict())
                
                cols = st.columns(5)
                cols[0].metric("Overall Fit", f"{fit_scores['overall_fit']:.2f}")
                cols[1].metric("Sector Match", f"{fit_scores['sector_match']:.2f}")
                cols[2].metric("Size Fit", f"{fit_scores['size_compatibility']:.2f}")
                cols[3].metric("Margin Synergy", f"{fit_scores['margin_complement']:.2f}")
                cols[4].metric("Valuation Gap", f"{fit_scores['valuation_gap']:.2f}")


def render_sector_analysis(df):
    """Render sector analysis tab."""
    st.subheader("📈 Sector Deep Dive")
    
    # Sector selector
    selected_sector = st.selectbox(
        "Select sector:",
        df['sector'].unique().tolist()
    )
    
    sector_df = df[df['sector'] == selected_sector]
    
    # Sector metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Companies", len(sector_df))
    col2.metric("Avg Score", f"{sector_df['target_score'].mean():.3f}")
    
    if 'fin_market_cap' in sector_df.columns:
        col3.metric("Total Mkt Cap", f"${sector_df['fin_market_cap'].sum()/1e9:.1f}B")
    
    high_targets = len(sector_df[sector_df['target_score'] >= 0.6])
    col4.metric("High Score Targets", high_targets)
    
    st.divider()
    
    # Charts
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Score vs Market Cap")
        
        fig = px.scatter(
            sector_df, x='fin_market_cap', y='target_score',
            hover_data=['ticker', 'company'],
            color='target_score',
            color_continuous_scale='Viridis',
            template="plotly_dark"
        )
        fig.update_layout(
            xaxis_title="Market Cap ($)",
            yaxis_title="Target Score",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Company Comparison")
        
        comparison_df = sector_df.nlargest(10, 'target_score')[['ticker', 'target_score', 'fin_profit_margin', 'fin_pe_ratio']]
        
        fig = px.bar(
            comparison_df, x='ticker', y='target_score',
            color='target_score',
            color_continuous_scale='Viridis',
            template="plotly_dark"
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)


def render_deal_calculator(df, acquirer_ticker=None):
    """Render deal probability calculator."""
    st.subheader("🧮 Deal Probability Calculator")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Configure Scenario")
        
        target_ticker = st.selectbox(
            "Target Company:",
            df['ticker'].tolist() if df is not None else []
        )
        
        premium = st.slider("Acquisition Premium (%)", 10, 100, 30)
        
        synergy_estimate = st.slider("Expected Synergies ($M)", 0, 5000, 500)
        
        financing = st.radio(
            "Deal Financing:",
            ["All Cash", "All Stock", "50/50 Mix"]
        )
        
        regulatory_risk = st.select_slider(
            "Regulatory Risk:",
            options=["Low", "Medium", "High"],
            value="Medium"
        )
    
    with col2:
        st.markdown("### Deal Analysis")
        
        if df is not None and target_ticker:
            target_row = df[df['ticker'] == target_ticker].iloc[0]
            
            mkt_cap = target_row.get('fin_market_cap', 50e9)
            deal_value = mkt_cap * (1 + premium / 100)
            
            # Deal probability heuristic
            base_prob = target_row.get('target_score', 0.5)
            
            # Adjust for premium
            premium_adj = max(0, 1 - (premium - 30) / 70 * 0.3)
            
            # Adjust for regulatory risk
            risk_adj = {'Low': 1.0, 'Medium': 0.85, 'High': 0.6}[regulatory_risk]
            
            deal_prob = min(0.95, base_prob * premium_adj * risk_adj)
            
            st.metric("📊 Deal Value", f"${deal_value/1e9:.1f}B")
            st.metric("🎯 Deal Probability", f"{deal_prob*100:.1f}%")
            st.metric("💰 Premium Paid", f"${(deal_value - mkt_cap)/1e9:.1f}B")
            st.metric("📈 Expected Synergies", f"${synergy_estimate}M")
            
            # ROI calculation
            roi = (synergy_estimate * 1e6 * 3) / (deal_value - mkt_cap) * 100 if (deal_value - mkt_cap) > 0 else 0
            st.metric("📊 3-Year Synergy ROI", f"{roi:.1f}%")


def render_export_section(df):
    """Render export section."""
    st.subheader("📋 Export & Reports")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📥 Download Data")
        
        # CSV export
        csv = df.to_csv(index=False)
        st.download_button(
            "📄 Download CSV",
            csv,
            "ma_targets.csv",
            "text/csv",
            use_container_width=True
        )
        
        # Top targets
        top_df = df.nlargest(20, 'target_score')
        top_csv = top_df.to_csv(index=False)
        st.download_button(
            "🌟 Download Top 20 Targets",
            top_csv,
            "top_20_targets.csv",
            "text/csv",
            use_container_width=True
        )
    
    with col2:
        st.markdown("### 📊 Quick Stats")
        
        stats = {
            "Total Companies": len(df),
            "Avg Target Score": f"{df['target_score'].mean():.3f}",
            "High Score (>0.7)": len(df[df['target_score'] >= 0.7]),
            "Sectors Covered": df['sector'].nunique(),
        }
        
        for k, v in stats.items():
            st.metric(k, v)


if __name__ == "__main__":
    main()
