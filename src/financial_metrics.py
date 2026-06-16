import pandas as pd
import numpy as np
import yfinance as yf

def load_and_clean_prices(folder_path=None):
    """
    Downloads historical market data cleanly via yfinance API.
    """
    tickers = ['AAPL', 'AMZN', 'GOOG', 'META', 'NVDA']
    print(f"Downloading live historical market tables for: {tickers}")
    
    combined_list = []
    
    for ticker in tickers:
        try:
            # Fetch data from Jan 1, 2020 to Mid-2026
            ticker_data = yf.download(ticker, start="2020-01-01", end="2026-06-01", progress=False)
            ticker_data = ticker_data.reset_index()
            ticker_data['stock'] = ticker
            
            # Clean up multi-index or nested column headers if yfinance created them
            if isinstance(ticker_data.columns, pd.MultiIndex):
                ticker_data.columns = [col[0] for col in ticker_data.columns]
            else:
                ticker_data.columns = [str(col) for col in ticker_data.columns]
                
            combined_list.append(ticker_data)
            print(f"✅ Successfully downloaded {ticker}")
        except Exception as e:
            print(f"⚠️ Could not pull data for {ticker}: {e}")
            
    if not combined_list:
        raise ValueError("API download failed. Please check your internet connection.")
        
    df = pd.concat(combined_list, ignore_index=True)
    
    # Standardize formats
    df['Date'] = pd.to_datetime(df['Date']).dt.tz_localize(None).dt.normalize()
    return df

def compute_technical_indicators(df):
    """
    Computes SMA, MACD, and RSI. Automatically detects whether to use 
    'Adj Close' or 'Close' to prevent KeyErrors.
    """
    # Auto-detect the closing price column name
    close_col = 'Adj Close' if 'Adj Close' in df.columns else 'Close'
    print(f"Calculating technical indicators using column: '{close_col}'...")
    
    # Ensure columns are purely numeric floats
    df[close_col] = pd.to_numeric(df[close_col], errors='coerce')
    
    # Simple Moving Average (SMA)
    df['SMA_20'] = df.groupby('stock')[close_col].transform(lambda x: x.rolling(window=20).mean())
    
    # MACD Calculation
    df['EMA_12'] = df.groupby('stock')[close_col].transform(lambda x: x.ewm(span=12, adjust=False).mean())
    df['EMA_26'] = df.groupby('stock')[close_col].transform(lambda x: x.ewm(span=26, adjust=False).mean())
    df['MACD'] = df['EMA_12'] - df['EMA_26']
    df['Signal_Line'] = df.groupby('stock')['MACD'].transform(lambda x: x.ewm(span=9, adjust=False).mean())
    
    # Relative Strength Index (RSI)
    def calculate_rsi(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))
        
    df['RSI'] = df.groupby('stock')[close_col].transform(calculate_rsi)
    
    # Daily Percentage Change Returns
    df['Daily_Return'] = df.groupby('stock')[close_col].pct_change() * 100
    
    return df