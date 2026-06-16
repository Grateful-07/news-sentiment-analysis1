import pandas as pd
import re

def load_and_clean_news(file_path):
    """Loads the news dataset and prepares text length metrics."""
    print("Reading news dataset...")
    df = pd.read_csv(file_path)
    
    # Extract baseline character metrics for descriptive stats
    df['headline_len'] = df['headline'].astype(str).str.len()
    return df

def analyze_publishers(df):
    """Identifies top publishers and extracts corporate email domains."""
    print("Analyzing publisher distributions...")
    top_publishers = df['publisher'].value_counts().head(10)
    
    # Extract email domains if publishers are stored as email addresses
    def extract_domain(publisher_name):
        email_match = re.search(r'@([\w\.]+)', str(publisher_name))
        return email_match.group(1) if email_match else publisher_name

    df['publisher_domain'] = df['publisher'].apply(extract_domain)
    top_domains = df['publisher_domain'].value_counts().head(10)
    
    return top_publishers, top_domains

def simple_keyword_extractor(df, text_col='headline'):
    """Identifies recurring keyword patterns without needing deep model libraries."""
    from sklearn.feature_extraction.text import CountVectorizer
    
    print("Extracting recurring phrases via CountVectorizer...")
    # Tokenizes phrases containing 2-3 words (bigrams/trigrams) while stripping common stop words
    vectorizer = CountVectorizer(ngram_range=(2, 3), stop_words='english', max_features=15)
    X = vectorizer.fit_transform(df[text_col].dropna().astype(str))
    
    counts = pd.DataFrame(X.sum(axis=0).T, index=vectorizer.get_feature_names_out(), columns=['frequency'])
    return counts.sort_values(by='frequency', ascending=False)