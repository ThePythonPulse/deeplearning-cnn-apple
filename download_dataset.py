#!/usr/bin/env python3
"""
Download AAPL Stock Data from Yahoo Finance
Saves to CSV for submission
"""

import yfinance as yf

# Download AAPL stock data
print("Downloading AAPL stock data from Yahoo Finance...")
df = yf.download('AAPL', start='2015-01-01', end='2025-11-23', progress=True)

# Save to CSV
output_file = 'aapl_stock_data_2015_2025.csv'
df.to_csv(output_file)

# Display summary
print(f"\n✅ Dataset saved: {output_file}")
print(f"   Total rows: {len(df)}")
print(f"   Date range: {df.index.min()} to {df.index.max()}")
print(f"   Columns: {', '.join(df.columns)}")
print(f"\nFirst few rows:")
print(df.head())