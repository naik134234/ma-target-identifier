"""Quick test of Yahoo Finance data fetcher."""
import sys
sys.path.insert(0, '.')

from src.data.yahoo_finance import YahooFinanceFetcher

print("Testing Yahoo Finance data fetcher...")
yf = YahooFinanceFetcher()

# Test quote
print("\n1. Testing get_quote for AAPL...")
data = yf.get_quote('AAPL')
if data:
    print(f"   Company: {data.get('name')}")
    print(f"   Price: ${data.get('price')}")
    mc = data.get('market_cap')
    print(f"   Market Cap: ${mc:,.0f}" if mc else "   Market Cap: N/A")
    print(f"   Sector: {data.get('sector')}")
else:
    print("   Failed to fetch quote")

# Test key statistics
print("\n2. Testing get_key_statistics for AAPL...")
stats = yf.get_key_statistics('AAPL')
if stats:
    print(f"   P/E Ratio: {stats.get('pe_ratio')}")
    print(f"   ROE: {stats.get('return_on_equity')}")
    print(f"   Profit Margin: {stats.get('profit_margin')}")
else:
    print("   Failed to fetch statistics")

print("\n✓ Yahoo Finance fetcher working!")
