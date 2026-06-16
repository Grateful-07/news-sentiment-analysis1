import pandas as pd
import numpy as np
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Downloader guard for NLTK text processing assets
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon')

def load_and_score_news(file_path='../data/raw/raw_analyst_ratings.csv'):
    """Loads the raw text dataset and scores headline sentiment metrics using VADER."""
    print("Ingesting news dataset (processing 77MB data frame)...")
    
    # Keep only required text analytics arrays to save RAM
    df = pd.read_csv(file_path, usecols=['date', 'headline', 'stock'])
    
    # Strip spaces and cast string characters to uppercase
    df['stock'] = df['stock'].astype(str).str.upper().str.strip()
    
    print("Computing VADER polarity scores across news headlines...")
    sia = SentimentIntensityAnalyzer()
    df['sentiment_score'] = df['headline'].apply(lambda x: sia.polarity_scores(str(x))['compound'])
    return df

def realign_news_to_market_days(news_df):
    """
    Programs a date-forward shift to align weekend headlines with Monday market opens.
    Handles mixed timezone-aware and timezone-naive string formatting seamlessly.
    """
    print("Aligning publishing timelines to active market trading sessions...")
    
    df = news_df.copy()
    
    # FIX: Use format='mixed' and set utc=True to parse mixed strings safely
    df['Date'] = pd.to_datetime(df['date'], format='mixed', utc=True)
    
    # Strip timezones completely to match clean financial price timestamps
    df['Date'] = df['Date'].dt.tz_localize(None).dt.normalize()
    
    # Weekday array mapping (5 = Saturday, 6 = Sunday)
    df['day_of_week'] = df['Date'].dt.dayofweek
    
    # Move weekend rows forward to Monday trading sessions
    df.loc[df['day_of_week'] == 5, 'Date'] += pd.Timedelta(days=2)
    df.loc[df['day_of_week'] == 6, 'Date'] += pd.Timedelta(days=1)
    
    # Extract structural mean daily sentiment per stock asset symbol
    daily_sentiment = df.groupby(['Date', 'stock'])['sentiment_score'].mean().reset_index()
    return daily_sentiment