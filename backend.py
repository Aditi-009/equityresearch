import pandas as pd
import json
import openai
from typing import List, Dict, Any, Optional, Tuple
import logging
from datetime import datetime, timedelta
import os
from pathlib import Path
import time
from collections import Counter
from urllib.parse import urlparse
import numpy as np
import re
import warnings
warnings.filterwarnings('ignore')

# PDF generation imports
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import black, blue, red, green
from reportlab.lib import colors
from io import BytesIO
import base64

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import yfinance, make it optional
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    logger.warning("yfinance not available. Will use mock price data.")

# Try to import plotly for chart generation
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    import kaleido  # For image export
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.warning("Plotly not available. Charts will not be generated.")

class UnifiedSocialMediaAndNewsAnalysisBot:
    def __init__(self, api_key: str):
        """Initialize the unified social media and analysis bot with OpenAI API key"""
        self.client = openai.OpenAI(api_key=api_key)
        
    def load_file(self, file_path: str) -> Optional[pd.DataFrame]:
        """Load data from various file formats"""
        try:
            file_extension = Path(file_path).suffix.lower()
            
            if file_extension == '.csv':
                df = pd.read_csv(file_path)
            elif file_extension == '.xlsx':
                df = pd.read_excel(file_path)
            elif file_extension == '.json':
                df = pd.read_json(file_path)
            else:
                logger.error(f"Unsupported file format: {file_extension}")
                return None
                
            logger.info(f"Successfully loaded file with {len(df)} rows")
            return df
            
        except Exception as e:
            logger.error(f"Error loading file: {str(e)}")
            return None
    
    def identify_text_column(self, df: pd.DataFrame) -> Optional[str]:
        """Identify the text column from the dataframe"""
        text_column_candidates = [
            'text', 'content', 'news', 'article', 'description', 
            'summary', 'body', 'message', 'title', 'headline', 'headline_or_text'
        ]
        
        # Check for exact matches first
        for col in df.columns:
            if col.lower() in text_column_candidates:
                return col
        
        # Check for partial matches
        for col in df.columns:
            for candidate in text_column_candidates:
                if candidate in col.lower():
                    return col
        
        # Find column with longest average text length
        text_lengths = {}
        for col in df.columns:
            if df[col].dtype == 'object':
                avg_length = df[col].astype(str).str.len().mean()
                text_lengths[col] = avg_length
        
        if text_lengths:
            return max(text_lengths, key=text_lengths.get)
        
        logger.warning("Could not identify text column automatically")
        return None
    
    def identify_source_column(self, df: pd.DataFrame) -> Optional[str]:
        """Identify the source/publisher column from the dataframe"""
        source_column_candidates = [
            'source', 'publisher', 'publication', 'outlet', 'provider',
            'news_source', 'media_source', 'author', 'site', 'website'
        ]
        
        url_column_candidates = [
            'url', 'link', 'href', 'web_url', 'article_url', 'source_url'
        ]
        
        # Check for exact matches with traditional source columns first
        for col in df.columns:
            if col.lower() in source_column_candidates:
                return col
        
        # Check for partial matches with traditional source columns
        for col in df.columns:
            for candidate in source_column_candidates:
                if candidate in col.lower():
                    return col
        
        # Check for URL columns
        for col in df.columns:
            if col.lower() in url_column_candidates:
                logger.info(f"Found URL column '{col}' - will extract sources from URLs")
                return col
        
        logger.info("No source or URL column found")
        return None
    
    def identify_date_column(self, df: pd.DataFrame) -> Optional[str]:
        """Identify the date column from the dataframe"""
        date_column_candidates = [
            'date', 'time', 'timestamp', 'published', 'created',
            'pub_date', 'publish_date', 'datetime', 'created_at'
        ]
        
        # Check for exact matches first
        for col in df.columns:
            if col.lower() in date_column_candidates:
                return col
        
        # Check for partial matches
        for col in df.columns:
            for candidate in date_column_candidates:
                if candidate in col.lower():
                    return col
        
        # Check for datetime columns
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                return col
        
        logger.info("No date column found")
        return None
    
    def identify_sentiment_column(self, df: pd.DataFrame) -> Optional[str]:
        """Identify the sentiment score column from the dataframe"""
        sentiment_column_candidates = [
            'sentiment_score', 'sentiment', 'score', 'polarity', 'compound'
        ]
        
        # Check for exact matches first
        for col in df.columns:
            if col.lower() in sentiment_column_candidates:
                return col
        
        # Check for partial matches
        for col in df.columns:
            for candidate in sentiment_column_candidates:
                if candidate in col.lower():
                    return col
        
        logger.info("No sentiment column found")
        return None

    def get_company_name_from_ticker(self, ticker: str) -> str:
        """Map ticker symbols to proper company names"""
        ticker_to_company = {
            'AAPL': 'Apple Inc.',
            'MSFT': 'Microsoft Corporation',
            'GOOGL': 'Alphabet Inc.',
            'GOOG': 'Alphabet Inc.',
            'AMZN': 'Amazon.com Inc.',
            'TSLA': 'Tesla Inc.',
            'META': 'Meta Platforms Inc.',
            'NVDA': 'NVIDIA Corporation',
            'BRK.A': 'Berkshire Hathaway Inc.',
            'BRK.B': 'Berkshire Hathaway Inc.',
            'UNH': 'UnitedHealth Group Inc.',
            'JNJ': 'Johnson & Johnson',
            'XOM': 'Exxon Mobil Corporation',
            'JPM': 'JPMorgan Chase & Co.',
            'V': 'Visa Inc.',
            'LULU': 'Lululemon Athletica Inc.',
            'TTM': 'Tata Motors Ltd.',
            'NFLX': 'Netflix Inc.',
            'PYPL': 'PayPal Holdings Inc.',
            'ADBE': 'Adobe Inc.',
            'CRM': 'Salesforce Inc.',
            'ORCL': 'Oracle Corporation',
            'SAP': 'SAP SE',
            'INTU': 'Intuit Inc.',
            'CSCO': 'Cisco Systems Inc.',
            'PEP': 'PepsiCo Inc.',
            'KO': 'Coca-Cola Co.',
            'MCD': 'McDonald\'s Corp.',
            'NKE': 'Nike Inc.',
            'WMT': 'Walmart Inc.',
            'DIS': 'Walt Disney Co.',
            'VZ': 'Verizon Communications Inc.',
            'T': 'AT&T Inc.',
            'BA': 'Boeing Co.',
            'CAT': 'Caterpillar Inc.',
            'MMM': '3M Co.',
            'GE': 'General Electric Co.',
            'CVS': 'CVS Health Corp.',
            'WBA': 'Walgreens Boots Alliance Inc.',
            'PFE': 'Pfizer Inc.',
            'MRK': 'Merck & Co. Inc.',
            'ABT': 'Abbott Laboratories',
            'TMO': 'Thermo Fisher Scientific Inc.',
            'BMY': 'Bristol-Myers Squibb Co.',
            'GSK': 'GlaxoSmithKline Plc',
            'AZN': 'AstraZeneca Plc',
            'NVS': 'Novartis AG',
            'LLY': 'Eli Lilly and Company',
            'AMGN': 'Amgen Inc.',
            'PG': 'Procter & Gamble Co.',
            'MA': 'Mastercard Inc.',
            'HD': 'Home Depot Inc.',
            'CVX': 'Chevron Corporation',
            'LLY': 'Eli Lilly and Company',
            'ABBV': 'AbbVie Inc.',
            'BAC': 'Bank of America Corp.',
            'AVGO': 'Broadcom Inc.',
            'KO': 'Coca-Cola Co.',
            'WMT': 'Walmart Inc.',
            'COST': 'Costco Wholesale Corp.',
            'PEP': 'PepsiCo Inc.',
            'TMO': 'Thermo Fisher Scientific Inc.',
            'MRK': 'Merck & Co. Inc.',
            'ADBE': 'Adobe Inc.',
            'NFLX': 'Netflix Inc.',
            'DIS': 'Walt Disney Co.',
            'ABT': 'Abbott Laboratories',
            'ACN': 'Accenture Plc',
            'CRM': 'Salesforce Inc.',
            'NKE': 'Nike Inc.',
            'TXN': 'Texas Instruments Inc.',
            'QCOM': 'QUALCOMM Inc.',
            'VZ': 'Verizon Communications Inc.',
            'CMCSA': 'Comcast Corp.',
            'DHR': 'Danaher Corp.',
            'NEE': 'NextEra Energy Inc.',
            'INTC': 'Intel Corp.',
            'WFC': 'Wells Fargo & Co.',
            'IBM': 'International Business Machines Corp.',
            'AMD': 'Advanced Micro Devices Inc.',
            'T': 'AT&T Inc.',
            'COP': 'ConocoPhillips',
            'UNP': 'Union Pacific Corp.',
            'HON': 'Honeywell International Inc.',
            'RTX': 'RTX Corp.',
            'PM': 'Philip Morris International Inc.',
            'SPGI': 'S&P Global Inc.',
            'CAT': 'Caterpillar Inc.',
            'GS': 'Goldman Sachs Group Inc.',
            'SCHW': 'Charles Schwab Corp.',
            'AXP': 'American Express Co.',
            'NOW': 'ServiceNow Inc.',
            'ISRG': 'Intuitive Surgical Inc.',
            'BLK': 'BlackRock Inc.',
            'SYK': 'Stryker Corp.',
            'BKNG': 'Booking Holdings Inc.',
            'TJX': 'TJX Companies Inc.',
            'ADP': 'Automatic Data Processing Inc.',
            'GILD': 'Gilead Sciences Inc.',
            'MDLZ': 'Mondelez International Inc.',
            'VRTX': 'Vertex Pharmaceuticals Inc.',
            'MMC': 'Marsh & McLennan Companies Inc.',
            'C': 'Citigroup Inc.',
            'LRCX': 'Lam Research Corp.',
            'ZTS': 'Zoetis Inc.',
            'REGN': 'Regeneron Pharmaceuticals Inc.',
            'CB': 'Chubb Ltd.',
            'PGR': 'Progressive Corp.',
            'TMUS': 'T-Mobile US Inc.',
            'SO': 'Southern Co.',
            'BSX': 'Boston Scientific Corp.',
            'SHW': 'Sherwin-Williams Co.',
            'ETN': 'Eaton Corp. Plc',
            'MU': 'Micron Technology Inc.',
            'DUK': 'Duke Energy Corp.',
            'EQIX': 'Equinix Inc.',
            'AON': 'Aon Plc',
            'APD': 'Air Products and Chemicals Inc.',
            'ICE': 'Intercontinental Exchange Inc.',
            'CL': 'Colgate-Palmolive Co.',
            'CSX': 'CSX Corp.',
            'CME': 'CME Group Inc.',
            'USB': 'U.S. Bancorp',
            'ECL': 'Ecolab Inc.',
            'NSC': 'Norfolk Southern Corp.',
            'ITW': 'Illinois Tool Works Inc.',
            'FDX': 'FedEx Corp.',
            'WM': 'Waste Management Inc.',
            'GD': 'General Dynamics Corp.',
            'EOG': 'EOG Resources Inc.',
            'FCX': 'Freeport-McMoRan Inc.',
            'PYPL': 'PayPal Holdings Inc.',
            'PANW': 'Palo Alto Networks Inc.',
            'EL': 'Estee Lauder Companies Inc.',
            'PSA': 'Public Storage',
            'GM': 'General Motors Co.',
            'F': 'Ford Motor Co.',
            'RIVN': 'Rivian Automotive Inc.',
            'LCID': 'Lucid Group Inc.',
            'NIO': 'NIO Inc.',
            'XPEV': 'XPeng Inc.',
            'LI': 'Li Auto Inc.',
        }
        
        return ticker_to_company.get(ticker.upper(), '')

    def extract_source_from_url(self, url: str) -> str:
        """Extract and clean source name from URL"""
        if pd.isna(url) or not url:
            return ""
        
        url = str(url).strip()
        
        try:
            if not url.startswith(('http://', 'https://')):
                url = 'https://' + url
            
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            
            if domain.startswith('www.'):
                domain = domain[4:]
            
            domain_mapping = {
                # Financial News
                'reuters.com': 'Reuters',
                'bloomberg.com': 'Bloomberg',
                'wsj.com': 'Wall Street Journal',
                'ft.com': 'Financial Times',
                'cnbc.com': 'CNBC',
                'marketwatch.com': 'MarketWatch',
                'yahoo.com': 'Yahoo Finance',
                'finance.yahoo.com': 'Yahoo Finance',
                'fool.com': 'Motley Fool',
                'seekingalpha.com': 'Seeking Alpha',
                'benzinga.com': 'Benzinga',
                'zacks.com': 'Zacks',
                'morningstar.com': 'Morningstar',
                'barrons.com': 'Barrons',
                'investopedia.com': 'Investopedia',
                'thestreet.com': 'TheStreet',
                'forbes.com': 'Forbes',
                'fortune.com': 'Fortune',
                'businessinsider.com': 'Business Insider',
                
                # General News
                'cnn.com': 'CNN',
                'bbc.com': 'BBC',
                'npr.org': 'NPR',
                'apnews.com': 'Associated Press',
                'ap.org': 'Associated Press',
                'usatoday.com': 'USA Today',
                'nytimes.com': 'New York Times',
                'washingtonpost.com': 'Washington Post',
                'guardian.co.uk': 'The Guardian',
                'theguardian.com': 'The Guardian',
                'economist.com': 'The Economist',
                'axios.com': 'Axios',
                'politico.com': 'Politico',
                'abc.com': 'ABC News',
                'cbsnews.com': 'CBS News',
                'nbcnews.com': 'NBC News',
                'foxnews.com': 'Fox News',
                'reddit.com': 'Reddit',
                'slashdot.org': 'Slashdot',
                'zdnet.com': 'ZDNet',
                'biztoc.com': 'BizToc',
                'economictimes.indiatimes.com': 'Economic Times',
                'macobserver.com': 'Mac Observer',
                'ibtimes.com': 'International Business Times',
                'digitaljournal.com': 'Digital Journal',
                'japantoday.com': 'Japan Today',
                'globenewswire.com': 'GlobeNewswire',
                'timesofindia.indiatimes.com': 'Times of India',
                'variety.com': 'Variety',
                'finovate.com': 'Finovate',
                
                # Tech News
                'techcrunch.com': 'TechCrunch',
                'venturebeat.com': 'VentureBeat',
                'theverge.com': 'The Verge',
                'arstechnica.com': 'Ars Technica',
                'engadget.com': 'Engadget',
                'wired.com': 'Wired',
                'mashable.com': 'Mashable',
                'gizmodo.com': 'Gizmodo',
            }
            
            clean_name = domain_mapping.get(domain)
            if clean_name:
                return clean_name
            
            # Create clean name for unmapped domains
            name_parts = domain.split('.')
            if len(name_parts) >= 2:
                name_part = name_parts[0]
                
                if name_part in ['finance', 'money', 'news', 'business'] and len(name_parts) > 2:
                    name_part = name_parts[1]
                
                name_part = name_part.replace('-', ' ').replace('_', ' ')
                return name_part.title()
            
            return domain.replace('.com', '').replace('.org', '').replace('.net', '').title()
            
        except Exception as e:
            logger.warning(f"Failed to extract source from URL '{url}': {str(e)}")
            return "Unknown Source"

    def clean_source_name(self, source: str) -> str:
        """Clean and extract source name from URL or full name"""
        if pd.isna(source) or not source:
            return ""
        
        source = str(source).strip()
        
        if any(indicator in source.lower() for indicator in ['http://', 'https://', 'www.', '.com', '.org', '.net']):
            return self.extract_source_from_url(source)
        
        source_mapping = {
            'wsj': 'Wall Street Journal',
            'ft': 'Financial Times',
            'nyt': 'New York Times',
            'wapo': 'Washington Post',
            'wp': 'Washington Post',
            'lat': 'Los Angeles Times',
            'usat': 'USA Today',
            'ap': 'Associated Press',
            'reuters': 'Reuters',
            'bloomberg': 'Bloomberg',
            'cnbc': 'CNBC',
            'cnn': 'CNN',
            'bbc': 'BBC',
            'npr': 'NPR',
            'abc': 'ABC News',
            'cbs': 'CBS News',
            'nbc': 'NBC News',
            'fox': 'Fox News',
            'mw': 'MarketWatch',
            'yf': 'Yahoo Finance',
            'sa': 'Seeking Alpha',
            'tmf': 'Motley Fool',
            'bi': 'Business Insider',
            'tc': 'TechCrunch',
            'vb': 'VentureBeat'
        }
        
        source_lower = source.lower().strip()
        clean_name = source_mapping.get(source_lower)
        if clean_name:
            return clean_name
        
        return source.title()

    def extract_company_info(self, df: pd.DataFrame, text_column: str) -> Dict[str, str]:
        """Extract company name and ticker from the dataset"""
        company_info = {'company_name': '', 'ticker': ''}
        
        # Check column names for company/ticker info
        for col in df.columns:
            col_lower = col.lower()
            if 'company' in col_lower or 'firm' in col_lower or 'corp' in col_lower:
                if not df[col].isna().all():
                    company_info['company_name'] = str(df[col].iloc[0])
            elif 'ticker' in col_lower or 'symbol' in col_lower:
                if not df[col].isna().all():
                    company_info['ticker'] = str(df[col].iloc[0]).upper()
        
        # Check for 'Ticker' column specifically
        if 'Ticker' in df.columns and not df['Ticker'].isna().all():
            company_info['ticker'] = str(df['Ticker'].iloc[0]).upper()
        
        # If ticker found, get proper company name
        if company_info['ticker'] and not company_info['company_name']:
            mapped_name = self.get_company_name_from_ticker(company_info['ticker'])
            if mapped_name:
                company_info['company_name'] = mapped_name
        
        # If not found in columns, try to extract from text content
        if not company_info['company_name'] or not company_info['ticker']:
            sample_texts = df[text_column].dropna().head(3).tolist()
            if sample_texts:
                combined_sample = ' '.join([str(text)[:500] for text in sample_texts])
                extracted_info = self.extract_company_from_text(combined_sample)
                
                if not company_info['ticker'] and extracted_info['ticker']:
                    company_info['ticker'] = extracted_info['ticker'].upper()
                    mapped_name = self.get_company_name_from_ticker(company_info['ticker'])
                    if mapped_name:
                        company_info['company_name'] = mapped_name
                
                if not company_info['company_name'] and extracted_info['company_name']:
                    company_info['company_name'] = extracted_info['company_name']
        
        return company_info
    
    def extract_company_from_text(self, text: str) -> Dict[str, str]:
        """Use AI to extract company name and ticker from text"""
        prompt = f"""
        From the following text, extract the main company name and stock ticker symbol (if mentioned).
        Return only the company name and ticker, or "Not found" if not clearly identifiable.
        
        Text: {text}
        
        Please respond in this exact format:
        Company: [company name or "Not found"]
        Ticker: [ticker symbol or "Not found"]
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are an expert at extracting company information from financial text."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=100,
                temperature=0.1
            )
            
            content = response.choices[0].message.content.strip()
            
            company_name = "Not found"
            ticker = "Not found"
            
            for line in content.split('\n'):
                if line.strip().startswith('Company:'):
                    company_name = line.split(':', 1)[1].strip()
                elif line.strip().startswith('Ticker:'):
                    ticker = line.split(':', 1)[1].strip()
            
            return {
                'company_name': company_name if company_name != "Not found" else "",
                'ticker': ticker if ticker != "Not found" else ""
            }
            
        except Exception as e:
            logger.warning(f"Failed to extract company info from text: {str(e)}")
            return {'company_name': '', 'ticker': ''}
    
    def get_top_sources(self, df: pd.DataFrame, source_column: str, top_n: int = 5) -> List[Tuple[str, int]]:
        """Get top N news sources from the dataset with cleaned names"""
        if source_column not in df.columns:
            return []
        
        cleaned_sources = df[source_column].dropna().apply(self.clean_source_name)
        cleaned_sources = cleaned_sources[cleaned_sources != ""]
        source_counts = cleaned_sources.value_counts().head(top_n)
        return [(source, count) for source, count in source_counts.items()]
    
    def get_date_range(self, df: pd.DataFrame, date_column: str) -> Dict[str, str]:
        """Get date range from the dataset"""
        if date_column not in df.columns:
            return {'start_date': '', 'end_date': ''}
        
        try:
            dates = pd.to_datetime(df[date_column], errors='coerce').dropna()
            
            if dates.empty:
                return {'start_date': '', 'end_date': ''}
            
            start_date = dates.min().strftime('%Y-%m-%d')
            end_date = dates.max().strftime('%Y-%m-%d')
            
            return {'start_date': start_date, 'end_date': end_date}
            
        except Exception as e:
            logger.warning(f"Failed to extract date range: {str(e)}")
            return {'start_date': '', 'end_date': ''}
    
    def calculate_daily_sentiment(self, df: pd.DataFrame, sentiment_column: str, date_column: str) -> pd.DataFrame:
        """Calculate daily sentiment metrics for time series analysis"""
        if sentiment_column not in df.columns or date_column not in df.columns:
            return pd.DataFrame()
        
        try:
            # Create a clean dataframe with valid sentiment scores and dates
            clean_df = df[[date_column, sentiment_column]].copy()
            clean_df[sentiment_column] = pd.to_numeric(clean_df[sentiment_column], errors='coerce')
            clean_df[date_column] = pd.to_datetime(clean_df[date_column], errors='coerce')
            
            # Remove rows with invalid data
            clean_df = clean_df.dropna()
            
            if clean_df.empty:
                return pd.DataFrame()
            
            # Group by date and calculate metrics
            daily_stats = clean_df.groupby(clean_df[date_column].dt.date)[sentiment_column].agg([
                'mean', 'count', 'std'
            ]).reset_index()
            
            daily_stats.columns = ['date', 'avg_sentiment', 'volume', 'volatility']
            daily_stats['volatility'] = daily_stats['volatility'].fillna(0)
            
            return daily_stats
            
        except Exception as e:
            logger.warning(f"Failed to calculate daily sentiment: {str(e)}")
            return pd.DataFrame()
    
    def calculate_sentiment_metrics(self, df: pd.DataFrame, sentiment_column: str, source_column: str = None) -> Dict[str, Any]:
        """Calculate sentiment metrics for analysis"""
        if sentiment_column not in df.columns:
            return {
                'average_sentiment': 0,
                'total_mentions': len(df),
                'sentiment_distribution': {'positive': 0, 'neutral': 0, 'negative': 0},
                'news_vs_social': {'news': {'count': 0, 'avg_sentiment': 0}, 'social': {'count': 0, 'avg_sentiment': 0}}
            }
        
        try:
            sentiment_scores = pd.to_numeric(df[sentiment_column], errors='coerce').dropna()
            
            if sentiment_scores.empty:
                return {
                    'average_sentiment': 0,
                    'total_mentions': len(df),
                    'sentiment_distribution': {'positive': 0, 'neutral': 0, 'negative': 0},
                    'news_vs_social': {'news': {'count': 0, 'avg_sentiment': 0}, 'social': {'count': 0, 'avg_sentiment': 0}}
                }
            
            avg_sentiment = sentiment_scores.mean()
            total_mentions = len(sentiment_scores)
            
            # Sentiment distribution
            positive_count = len(sentiment_scores[sentiment_scores > 0.1])
            negative_count = len(sentiment_scores[sentiment_scores < -0.1])
            neutral_count = total_mentions - positive_count - negative_count
            
            sentiment_distribution = {
                'positive': positive_count,
                'neutral': neutral_count,
                'negative': negative_count
            }
            
            # News vs Social analysis
            news_vs_social = {'news': {'count': 0, 'avg_sentiment': 0}, 'social': {'count': 0, 'avg_sentiment': 0}}
            
            if source_column and source_column in df.columns:
                social_sources = ['reddit', 'twitter', 'facebook', 'social']
                
                df_with_sentiment = df[df[sentiment_column].notna()].copy()
                df_with_sentiment['clean_source'] = df_with_sentiment[source_column].apply(self.clean_source_name).str.lower()
                
                social_mask = df_with_sentiment['clean_source'].str.contains('|'.join(social_sources), case=False, na=False)
                
                social_data = df_with_sentiment[social_mask]
                news_data = df_with_sentiment[~social_mask]
                
                if len(social_data) > 0:
                    news_vs_social['social']['count'] = len(social_data)
                    news_vs_social['social']['avg_sentiment'] = pd.to_numeric(social_data[sentiment_column], errors='coerce').mean()
                
                if len(news_data) > 0:
                    news_vs_social['news']['count'] = len(news_data)
                    news_vs_social['news']['avg_sentiment'] = pd.to_numeric(news_data[sentiment_column], errors='coerce').mean()
            
            return {
                'average_sentiment': avg_sentiment,
                'total_mentions': total_mentions,
                'sentiment_distribution': sentiment_distribution,
                'news_vs_social': news_vs_social
            }
            
        except Exception as e:
            logger.warning(f"Failed to calculate sentiment metrics: {str(e)}")
            return {
                'average_sentiment': 0,
                'total_mentions': len(df),
                'sentiment_distribution': {'positive': 0, 'neutral': 0, 'negative': 0},
                'news_vs_social': {'news': {'count': 0, 'avg_sentiment': 0}, 'social': {'count': 0, 'avg_sentiment': 0}}
            }
    
    def extract_keywords_and_themes(self, df: pd.DataFrame, text_column: str, top_n: int = 10) -> List[Tuple[str, int]]:
        """Extract top keywords and themes from the text data"""
        try:
            all_text = ' '.join(df[text_column].dropna().astype(str))
            
            # Extract words
            words = re.findall(r'\b[a-zA-Z]{3,}\b', all_text.lower())
            
            # Enhanced stop words list
            stop_words = {
                'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can', 'had', 
                'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him', 'his', 'how', 
                'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who', 'boy', 'did', 'its', 
                'let', 'put', 'say', 'she', 'too', 'use', 'will', 'said', 'each', 'make', 
                'most', 'over', 'such', 'time', 'very', 'when', 'have', 'from', 'they', 'know', 
                'want', 'been', 'good', 'much', 'some', 'than', 'call', 'come', 'could', 'find', 
                'first', 'look', 'made', 'many', 'may', 'people', 'these', 'think', 'this', 
                'well', 'work', 'would', 'year', 'years', 'about', 'after', 'before', 'down', 
                'here', 'just', 'like', 'long', 'more', 'only', 'other', 'right', 'since', 
                'still', 'such', 'take', 'through', 'under', 'where', 'while', 'with', 'without',
                # Common business terms
                'company', 'business', 'market', 'stock', 'price', 'share', 'investor', 'investment',
                'report', 'news', 'article', 'today', 'yesterday', 'week', 'month', 'quarter'
            }
            
            filtered_words = [word for word in words if word not in stop_words and len(word) > 3]
            word_counts = Counter(filtered_words)
            
            return word_counts.most_common(top_n)
            
        except Exception as e:
            logger.warning(f"Failed to extract keywords: {str(e)}")
            return []
    
    def get_real_stock_data(self, ticker: str, start_date: str, end_date: str) -> Dict[str, Any]:
        """Get real stock price data using yfinance if available"""
        if not YFINANCE_AVAILABLE:
            return self.generate_mock_price_data()
        
        try:
            stock = yf.Ticker(ticker)
            hist = stock.download(start=start_date, end=end_date, progress=False)
            
            if hist.empty:
                logger.warning(f"No price data found for {ticker}")
                return self.generate_mock_price_data()
            
            # Get current price (latest available)
            current_price = hist['Close'].iloc[-1]
            
            # Calculate average price for the period
            avg_price = hist['Close'].mean()
            
            # Calculate volatility (std deviation of returns)
            returns = hist['Close'].pct_change().dropna()
            volatility = returns.std() * np.sqrt(252)  # Annualized volatility
            
            return {
                'current_price': round(current_price, 2),
                'avg_price_period': round(avg_price, 2),
                'volatility': volatility,
                'price_data_available': True
            }
            
        except Exception as e:
            logger.warning(f"Failed to get real price data for {ticker}: {str(e)}")
            return self.generate_mock_price_data()
    
    def generate_mock_price_data(self) -> Dict[str, Any]:
        """Generate mock price data when real data is not available"""
        mock_current_price = np.random.uniform(150, 200)
        return {
            'current_price': round(mock_current_price, 2),
            'avg_price_period': round(mock_current_price * np.random.uniform(0.98, 1.02), 2),
            'volatility': 0.25,  # 25% volatility assumption
            'price_data_available': False
        }
    
    def create_sentiment_charts(self, sentiment_metrics: Dict[str, Any], top_sources: List[Tuple[str, int]], 
                               daily_sentiment: pd.DataFrame = None, output_dir: str = "output") -> List[str]:
        """Create enhanced sentiment visualization charts and save as images"""
        if not PLOTLY_AVAILABLE:
            logger.warning("Plotly not available. Charts will not be generated.")
            return []
        
        chart_files = []
        
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            # Chart 1: Overall Sentiment - News vs Social + Equal-weight Overall
            fig1 = go.Figure()
            
            news_sentiment = sentiment_metrics.get('news_vs_social', {}).get('news', {}).get('avg_sentiment', 0)
            social_sentiment = sentiment_metrics.get('news_vs_social', {}).get('social', {}).get('avg_sentiment', 0)
            overall_sentiment = sentiment_metrics.get('average_sentiment', 0)
            
            categories = ['News', 'Social Media', 'Overall']
            sentiment_scores = [news_sentiment, social_sentiment, overall_sentiment]
            
            colors = ['#2E8B57' if score > 0 else '#DC143C' for score in sentiment_scores]
            
            fig1.add_trace(go.Bar(
                x=categories,
                y=sentiment_scores,
                marker_color=colors,
                text=[f'{score:+.2f}' for score in sentiment_scores],
                textposition='outside',
                name='Sentiment Score'
            ))
            
            fig1.update_layout(
                title={
                    'text': "Overall Sentiment - News vs Social + Equal-weight Overall",
                    'x': 0.5,
                    'font': {'size': 16, 'family': 'Arial Bold'}
                },
                yaxis_title="Sentiment Score",
                xaxis_title="Source Type",
                showlegend=False,
                height=450,
                font=dict(size=12),
                plot_bgcolor='white',
                paper_bgcolor='white',
                margin=dict(l=60, r=60, t=80, b=60)
            )
            
            # Add horizontal line at zero
            fig1.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            
            chart1_path = os.path.join(output_dir, "sentiment_overview_chart.png")
            fig1.write_image(chart1_path, width=800, height=450, scale=2)
            chart_files.append(chart1_path)
            
            # Chart 2: Daily Volume Breakout by Source (if daily data available)
            fig2 = go.Figure()
            
            if daily_sentiment is not None and not daily_sentiment.empty:
                fig2.add_trace(go.Scatter(
                    x=daily_sentiment['date'],
                    y=daily_sentiment['volume'],
                    mode='lines+markers',
                    name='Daily Volume',
                    line=dict(color='#1f77b4', width=2),
                    marker=dict(size=6)
                ))
                
                fig2.update_layout(
                    title={
                        'text': "Daily Volume - Breakout by Source",
                        'x': 0.5,
                        'font': {'size': 16, 'family': 'Arial Bold'}
                    },
                    yaxis_title="Number of Mentions",
                    xaxis_title="Date",
                    height=450,
                    font=dict(size=12),
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    margin=dict(l=60, r=60, t=80, b=60)
                )
            else:
                # If no daily data, show distribution
                distribution = sentiment_metrics.get('sentiment_distribution', {})
                news_count = sentiment_metrics.get('news_vs_social', {}).get('news', {}).get('count', 0)
                social_count = sentiment_metrics.get('news_vs_social', {}).get('social', {}).get('count', 0)
                
                fig2.add_trace(go.Bar(
                    x=['News Sources', 'Social Sources'],
                    y=[news_count, social_count],
                    marker_color=['#1f77b4', '#ff7f0e'],
                    text=[news_count, social_count],
                    textposition='outside'
                ))
                
                fig2.update_layout(
                    title={
                        'text': "Overall Daily Volume - Breakout by Source",
                        'x': 0.5,
                        'font': {'size': 16, 'family': 'Arial Bold'}
                    },
                    yaxis_title="Total Mentions",
                    xaxis_title="Source Type",
                    height=450,
                    font=dict(size=12),
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    margin=dict(l=60, r=60, t=80, b=60),
                    showlegend=False
                )
            
            chart2_path = os.path.join(output_dir, "daily_volume_chart.png")
            fig2.write_image(chart2_path, width=800, height=450, scale=2)
            chart_files.append(chart2_path)
            
            # Chart 3: Sentiment Mix - All Sources
            fig3 = go.Figure()
            
            distribution = sentiment_metrics.get('sentiment_distribution', {})
            labels = ['Positive', 'Neutral', 'Negative']
            values = [distribution.get('positive', 0), distribution.get('neutral', 0), distribution.get('negative', 0)]
            colors_pie = ['#2E8B57', '#FFA500', '#DC143C']
            
            fig3.add_trace(go.Pie(
                labels=labels,
                values=values,
                marker_colors=colors_pie,
                textinfo='label+percent+value',
                textfont=dict(size=14),
                hole=0.3
            ))
            
            fig3.update_layout(
                title={
                    'text': "Sentiment Mix - All Sources",
                    'x': 0.5,
                    'font': {'size': 16, 'family': 'Arial Bold'}
                },
                height=450,
                font=dict(size=12),
                plot_bgcolor='white',
                paper_bgcolor='white',
                margin=dict(l=60, r=60, t=80, b=60),
                showlegend=True,
                legend=dict(
                    orientation="v",
                    yanchor="middle",
                    y=0.5,
                    xanchor="left",
                    x=1.05
                )
            )
            
            chart3_path = os.path.join(output_dir, "sentiment_mix_chart.png")
            fig3.write_image(chart3_path, width=800, height=450, scale=2)
            chart_files.append(chart3_path)
            
            logger.info(f"Created {len(chart_files)} enhanced chart images")
            return chart_files
            
        except Exception as e:
            logger.warning(f"Failed to create charts: {str(e)}")
            return []
    
    # PDF Formatting Improvements for backend.py

def create_equity_research_pdf(self, df: pd.DataFrame, metadata: Dict[str, Any], 
                              sentiment_metrics: Dict[str, Any], keywords: List[Tuple[str, int]],
                              top_positive_news: List[Dict[str, Any]], top_negative_news: List[Dict[str, Any]],
                              price_data: Dict[str, Any], output_dir: str, timestamp: str) -> str:
    """Create a comprehensive equity research report as PDF with enhanced charts and improved formatting"""
    
    ticker = metadata.get('ticker', 'UNKNOWN')
    
    date_range = metadata.get('date_range', {})
    start_date = date_range.get('start_date', 'N/A')
    end_date = date_range.get('end_date', 'N/A')
    
    # Calculate daily sentiment for time series analysis
    date_column = metadata.get('date_column')
    sentiment_column = None
    for col in df.columns:
        if 'sentiment' in col.lower():
            sentiment_column = col
            break
    
    daily_sentiment = None
    if date_column and sentiment_column:
        daily_sentiment = self.calculate_daily_sentiment(df, sentiment_column, date_column)
    
    # Create enhanced charts first
    chart_files = self.create_sentiment_charts(sentiment_metrics, metadata.get('top_sources', []), daily_sentiment, output_dir)
    
    # Format dates for display
    def format_date_for_display(date_str: str) -> str:
        try:
            if date_str and date_str != 'N/A':
                date_obj = datetime.strptime(date_str, '%Y-%m-%d')
                day = date_obj.day
                if 4 <= day <= 20 or 24 <= day <= 30:
                    suffix = "th"
                else:
                    suffix = ["st", "nd", "rd"][day % 10 - 1]
                
                return date_obj.strftime(f'%d{suffix} %B %Y')
            return 'N/A'
        except:
            return date_str or 'N/A'
    
    start_date_formatted = format_date_for_display(start_date)
    end_date_formatted = format_date_for_display(end_date)
    
    # Create date range display
    if start_date_formatted == end_date_formatted:
        date_range_display = start_date_formatted
        date_range_short = start_date_formatted.split()[1][:3] + " " + start_date_formatted.split()[2]
    else:
        date_range_display = f"{start_date_formatted} – {end_date_formatted}"
        start_month = start_date_formatted.split()[1][:3]
        start_day = start_date_formatted.split()[0]
        end_day = end_date_formatted.split()[0]
        end_year = end_date_formatted.split()[2]
        date_range_short = f"{start_month} {start_day}–{end_day}, {end_year}"
    
    # Generate price recommendation
    avg_sentiment = sentiment_metrics.get('average_sentiment', 0)
    current_price = price_data['current_price']
    avg_price = price_data['avg_price_period']
    volatility = price_data.get('volatility', 0.25)
    
    # Calculate recommendation
    sentiment_multiplier = 1 + (avg_sentiment * 0.05)
    target_price = current_price * sentiment_multiplier
    
    price_momentum = (current_price - avg_price) / avg_price
    
    if avg_sentiment > 0.3 or (avg_sentiment > 0.1 and price_momentum > 0.02):
        recommendation = "BUY"
    elif avg_sentiment < -0.3 or (avg_sentiment < -0.1 and price_momentum < -0.02):
        recommendation = "SELL"
    else:
        recommendation = "HOLD"
    
    upper_range = target_price * (1 + volatility * 0.5)
    lower_range = target_price * (1 - volatility * 0.5)
    
    # Create PDF filename
    filename_parts = ["social_news_equity_research"]
    if company_name:
        clean_name = "".join(c for c in company_name if c.isalnum() or c in (' ', '-', '_')).rstrip()
        filename_parts.append(clean_name.replace(' ', '_'))
    if ticker:
        filename_parts.append(ticker)
    filename_parts.append(timestamp)
    
    pdf_filename = f"{'_'.join(filename_parts)}.pdf"
    pdf_path = os.path.join(output_dir, pdf_filename)
    
    # Create PDF document with proper margins
    doc = SimpleDocTemplate(
        pdf_path, 
        pagesize=A4, 
        topMargin=0.8*inch, 
        bottomMargin=0.8*inch,
        leftMargin=0.8*inch,
        rightMargin=0.8*inch
    )
    styles = getSampleStyleSheet()
    
    # Improved custom styles with proper spacing
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Title'],
        fontSize=18,
        spaceAfter=24,
        spaceBefore=0,
        textColor=colors.darkblue,
        alignment=1,  # Center alignment
        leading=22
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading1'],
        fontSize=13,
        spaceAfter=12,
        spaceBefore=18,
        textColor=colors.darkblue,
        borderWidth=1,
        borderColor=colors.darkblue,
        borderPadding=4,
        leading=16
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading2'],
        fontSize=11,
        spaceAfter=8,
        spaceBefore=12,
        textColor=colors.darkgreen,
        leading=14
    )
    
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['Normal'],
        fontSize=9,
        spaceAfter=6,
        spaceBefore=2,
        leading=11,
        leftIndent=0,
        rightIndent=0
    )
    
    # Build PDF content
    story = []
    
    # Title page
    story.append(Paragraph(f"Social Media & News Equity Research – {company_name.upper()} ({ticker})", title_style))
    story.append(Paragraph("SSi Query Analysis", styles['Heading2']))
    story.append(Spacer(1, 0.2*inch))
    
    # Query information with improved spacing
    query_data = [
        ['Ticker:', ticker],
        ['Start Date:', f'{start_date_formatted.split()[0]} {start_date_formatted.split()[1]} {start_date_formatted.split()[2]}'],
        ['End Date:', f'{end_date_formatted.split()[0]} {end_date_formatted.split()[1]} {end_date_formatted.split()[2]}'],
        ['Data Sources:', 'News Articles & Social Media Posts'],
        ['Rules:', 'None']
    ]
    
    query_table = Table(query_data, colWidths=[1.8*inch, 3.2*inch])
    query_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('TOPPADDING', (0, 0), (-1, -1), 3)
    ]))
    
    story.append(query_table)
    story.append(Spacer(1, 0.25*inch))
    
    # SSi-based analysis header
    story.append(Paragraph(f"SSi-based analysis for {date_range_short}", styles['Heading3']))
    story.append(Spacer(1, 0.15*inch))
    
    # Executive Summary with better spacing
    story.append(Paragraph("Executive Summary", heading_style))
    summary_text = f"""
    Overall (equal-weight) average sentiment: {avg_sentiment:+.2f} across {sentiment_metrics['total_mentions']} mentions from news and social media sources.
    News tone {'steadier' if sentiment_metrics['news_vs_social']['news']['avg_sentiment'] > sentiment_metrics['news_vs_social']['social']['avg_sentiment'] else 'more volatile'} vs. {'more volatile' if sentiment_metrics['news_vs_social']['news']['avg_sentiment'] > sentiment_metrics['news_vs_social']['social']['avg_sentiment'] else 'steadier'} social sentiment; notable volume patterns across platforms.
    """
    story.append(Paragraph(summary_text, body_style))
    story.append(Spacer(1, 0.15*inch))
    
    # Pricing & Recommendation with proper spacing
    story.append(Paragraph("Pricing & Recommendation (Tactical, 1-Month)", heading_style))
    
    pricing_data = [
        [f'Average close ({date_range_short}):', f'${avg_price:.2f}'],
        [f'Last close ({end_date_formatted.split()[0]} {end_date_formatted.split()[1]} {end_date_formatted.split()[2]}):', f'${current_price:.2f}'],
        ['Recommendation:', recommendation],
        ['1-month target (base case):', f'${target_price:.2f}'],
        ['1σ range:', f'${lower_range:.2f}–${upper_range:.2f}']
    ]
    
    pricing_table = Table(pricing_data, colWidths=[3.5*inch, 1.8*inch])
    pricing_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4)
    ]))
    
    story.append(pricing_table)
    story.append(Spacer(1, 0.2*inch))
    
    # SSi Charts Section Header
    story.append(Paragraph("SSi Charts (Social Media & News Analysis)", heading_style))
    story.append(Spacer(1, 0.1*inch))
    
    # Add chart labels with proper spacing
    chart_labels = [
        "1) Overall Sentiment – News vs Social + Equal-weight Overall",
        "2) Daily Volume – Breakout by Source Type", 
        "3) Sentiment Mix – All Sources Combined"
    ]
    
    for i, label in enumerate(chart_labels):
        story.append(Paragraph(label, body_style))
        story.append(Spacer(1, 0.05*inch))
        
        # Add corresponding chart if available
        if i < len(chart_files) and os.path.exists(chart_files[i]):
            try:
                img = Image(chart_files[i], width=5.8*inch, height=3.2*inch)
                story.append(img)
                story.append(Spacer(1, 0.15*inch))
            except Exception as e:
                logger.warning(f"Failed to add chart {chart_files[i]} to PDF: {str(e)}")
                story.append(Paragraph(f"Chart {i+1}: [Chart generation failed]", body_style))
                story.append(Spacer(1, 0.1*inch))
        else:
            story.append(Paragraph(f"Chart {i+1}: [Not available]", body_style))
            story.append(Spacer(1, 0.1*inch))
    
    story.append(PageBreak())
    
    # News Themes with improved table formatting
    story.append(Paragraph("News & Social Media Themes (Top 5, relevant)", heading_style))
    
    theme_data = [['Keyword', 'Frequency']]
    if keywords:
        for keyword, count in keywords[:5]:
            theme_data.append([keyword.capitalize(), str(count)])
    else:
        theme_data.append(['No significant themes identified', '0'])
    
    theme_table = Table(theme_data, colWidths=[3.5*inch, 1.2*inch])
    theme_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, 0), 'Helvetica-Bold'),
        ('FONTNAME', (1, 0), (1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
    ]))
    
    story.append(theme_table)
    story.append(Spacer(1, 0.2*inch))
    
    # Top News Sections with improved formatting
    if top_positive_news or top_negative_news:
        story.append(Paragraph(f"Top News & Social Posts ({ticker}-only)", subheading_style))
        story.append(Spacer(1, 0.1*inch))
        
        # Positive news
        if top_positive_news:
            story.append(Paragraph("Most Positive Content:", body_style))
            news_data = [['Date', 'Headline/Text', 'Sentiment']]
            for news in top_positive_news[:3]:  # Limit to 3 for space
                headline = news['text'][:80] + "..." if len(news['text']) > 80 else news['text']
                news_data.append([news['date'], headline, f"{news['sentiment_score']:.3f}"])
            
            news_table = Table(news_data, colWidths=[1*inch, 3.3*inch, 0.8*inch])
            news_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
            ]))
            
            story.append(news_table)
            story.append(Spacer(1, 0.15*inch))
        
        # Negative news
        if top_negative_news:
            story.append(Paragraph("Most Negative Content:", body_style))
            news_data = [['Date', 'Headline/Text', 'Sentiment']]
            for news in top_negative_news[:3]:  # Limit to 3 for space
                headline = news['text'][:80] + "..." if len(news['text']) > 80 else news['text']
                news_data.append([news['date'], headline, f"{news['sentiment_score']:.3f}"])
            
            news_table = Table(news_data, colWidths=[1*inch, 3.3*inch, 0.8*inch])
            news_table.setStyle(TableStyle([
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
            ]))
            
            story.append(news_table)
            story.append(Spacer(1, 0.15*inch))
    
    # Social Media specific analysis
    social_posts = [post for post in (top_positive_news + top_negative_news) 
                   if any(word in str(post.get('source', '')).lower() for word in ['reddit', 'social', 'twitter', 'facebook'])]
    
    if social_posts:
        story.append(Paragraph(f"Top Social Media Posts ({ticker}-only)", subheading_style))
        story.append(Spacer(1, 0.1*inch))
        
        # Show top social posts
        social_data = [['Date', 'Platform/Source', 'Content', 'Sentiment']]
        for post in social_posts[:3]:  # Limit to 3 for space
            content = post['text'][:60] + "..." if len(post['text']) > 60 else post['text']
            source = str(post.get('source', 'Unknown'))[:12]
            social_data.append([post['date'], source, content, f"{post['sentiment_score']:.3f}"])
        
        social_table = Table(social_data, colWidths=[0.8*inch, 1*inch, 2.5*inch, 0.8*inch])
        social_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 8),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
        ]))
        
        story.append(social_table)
        story.append(Spacer(1, 0.2*inch))
    
    # Risks & Catalysts
    story.append(Paragraph("Risks & Catalysts", heading_style))
    story.append(Paragraph("Catalysts: Earnings announcements, social media viral trends, influencer endorsements, community sentiment shifts.", body_style))
    story.append(Paragraph("Risks: Negative social media campaigns, viral misinformation, community backlash, platform algorithm changes.", body_style))
    story.append(Spacer(1, 0.2*inch))
    
    # Disclaimer
    story.append(Paragraph("Disclaimer", heading_style))
    disclaimer_text = f"""
    This report is for informational purposes only based on social media sentiment (SSi) data and historical prices for {ticker}. 
    Social media sentiment can be highly volatile and may not reflect fundamental company value. This analysis includes content from 
    social platforms (Reddit, X/Twitter, etc.) and traditional news sources. It is not investment advice, solicitation, or a recommendation. 
    Past performance and sentiment are not indicative of future results. Social media trends can change rapidly. 
    Consult a qualified financial advisor before making investment decisions.
    """
    story.append(Paragraph(disclaimer_text, body_style))
    
    # Build PDF
    try:
        doc.build(story)
        logger.info(f"Successfully created PDF report: {pdf_path}")
        return pdf_path
        
    except Exception as e:
        logger.error(f"Failed to create PDF: {str(e)}")
        # Clean up chart files if PDF creation failed
        for chart_file in chart_files:
            try:
                if os.path.exists(chart_file):
                    os.remove(chart_file)
            except:
                pass
        return ""
    
    def summarize_single_text(self, text: str, max_retries: int = 3) -> str:
        """Summarize a single news item using GPT-4"""
        if not text or pd.isna(text):
            return "No content to summarize"
        
        # Clean the text
        text = str(text).strip()
        if len(text) < 50:  # Skip very short texts
            return text
        
        prompt = f"""
        Please provide a concise summary of the following news article in 2-3 sentences, focusing on the key facts and implications:
        
        {text}
        
        Summary:
        """
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4",
                    messages=[
                        {"role": "system", "content": "You are a professional news summarizer. Provide clear, concise, and factual summaries."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=150,
                    temperature=0.3
                )
                
                summary = response.choices[0].message.content.strip()
                logger.info(f"Successfully summarized text (attempt {attempt + 1})")
                return summary
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    logger.error(f"Failed to summarize after {max_retries} attempts")
                    return f"Error summarizing: {str(e)}"
    
    def create_overall_summary(self, summaries: List[str], metadata: Dict[str, Any]) -> str:
        """Create an overall summary from individual summaries with enhanced metadata"""
        if not summaries:
            return "No summaries to process"
        
        # Filter out error messages and empty summaries
        valid_summaries = [s for s in summaries if s and not s.startswith("Error") and s != "No content to summarize"]
        
        if not valid_summaries:
            return "No valid summaries found"
        
        combined_text = " ".join(valid_summaries)
        
        # Build context from metadata
        context_parts = []
        if metadata.get('company_name'):
            context_parts.append(f"Company: {metadata['company_name']}")
        if metadata.get('ticker'):
            context_parts.append(f"Ticker: {metadata['ticker']}")
        if metadata.get('date_range', {}).get('start_date'):
            date_range = metadata['date_range']
            if date_range['start_date'] == date_range['end_date']:
                context_parts.append(f"Date: {date_range['start_date']}")
            else:
                context_parts.append(f"Date Range: {date_range['start_date']} to {date_range['end_date']}")
        
        context = " | ".join(context_parts) if context_parts else ""
        
        prompt = f"""
        Based on the following individual news summaries{f' about {context}' if context else ''}, create a comprehensive overview in 2-3 paragraphs that captures the main themes, trends, and key developments:
        
        {combined_text}
        
        Please provide:
        1. A brief overview of the main topics/themes
        2. Key developments and their implications
        3. Any notable trends or patterns
        
        Overall Summary:
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "You are a senior news analyst. Provide comprehensive yet concise analysis of multiple news items, identifying patterns and key themes."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.3
            )
            
            overall_summary = response.choices[0].message.content.strip()
            logger.info("Successfully created overall summary")
            return overall_summary
            
        except Exception as e:
            logger.error(f"Failed to create overall summary: {str(e)}")
            return f"Error creating overall summary: {str(e)}"
    
    def create_news_summary_pdf(self, df: pd.DataFrame, metadata: Dict[str, Any], 
                               individual_summaries: List[str], overall_summary: str,
                               output_dir: str, timestamp: str) -> str:
        """Create a comprehensive news summary report as PDF"""
        
        # Create PDF filename
        filename_parts = ["news_summary"]
        if metadata['company_name']:
            clean_name = "".join(c for c in metadata['company_name'] if c.isalnum() or c in (' ', '-', '_')).rstrip()
            filename_parts.append(clean_name.replace(' ', '_'))
        if metadata['ticker']:
            filename_parts.append(metadata['ticker'])
        filename_parts.append(timestamp)
        
        pdf_filename = f"{'_'.join(filename_parts)}.pdf"
        pdf_path = os.path.join(output_dir, pdf_filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(pdf_path, pagesize=A4, topMargin=0.5*inch, bottomMargin=0.5*inch)
        styles = getSampleStyleSheet()
        
        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Title'],
            fontSize=20,
            spaceAfter=30,
            textColor=colors.darkblue,
            alignment=1  # Center alignment
        )
        
        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading1'],
            fontSize=14,
            spaceAfter=12,
            textColor=colors.darkblue,
            borderWidth=1,
            borderColor=colors.darkblue,
            borderPadding=5
        )
        
        body_style = ParagraphStyle(
            'CustomBody',
            parent=styles['Normal'],
            fontSize=10,
            spaceAfter=6
        )
        
        summary_style = ParagraphStyle(
            'SummaryStyle',
            parent=styles['Normal'],
            fontSize=10,
            spaceAfter=6,
            leftIndent=20,
            backgroundColor=colors.lightgrey,
            borderWidth=1,
            borderColor=colors.grey,
            borderPadding=10
        )
        
        # Build PDF content
        story = []
        
        # Title
        document_title = f"News Analysis Report - {metadata.get('company_name', 'Analysis')}"
        if metadata.get('ticker'):
            document_title += f" ({metadata['ticker']})"
        
        story.append(Paragraph(document_title, title_style))
        story.append(Spacer(1, 0.3*inch))
        
        # Summary details table
        details_data = [
            ['Analysis Details', ''],
            ['Generated on', datetime.now().strftime('%B %d, %Y at %I:%M %p')],
            ['Company', metadata.get('company_name', 'Not identified')],
            ['Ticker Symbol', metadata.get('ticker', 'Not identified')],
            ['Total News Items', str(metadata.get('processed_items', 0))]
        ]
        
        # Add date range if available
        date_range = metadata.get('date_range', {})
        if date_range.get('start_date'):
            if date_range['start_date'] == date_range.get('end_date', ''):
                details_data.append(['Date', date_range['start_date']])
            else:
                details_data.append(['Date Range', f"{date_range['start_date']} to {date_range.get('end_date', '')}"])
        
        # Add top sources if available
        top_sources = metadata.get('top_sources', [])
        if top_sources:
            details_data.append(['', ''])  # Spacer row
            details_data.append(['Top News Sources', ''])
            for i, (source, count) in enumerate(top_sources[:5], 1):
                details_data.append([f'{i}. {source}', f'{count} articles'])
        
        details_table = Table(details_data, colWidths=[3*inch, 2.5*inch])
        details_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('VALIGN', (0, 0), (-1, -1), 'TOP')
        ]))
        
        story.append(details_table)
        story.append(PageBreak())
        
        # Overall Summary
        story.append(Paragraph("Overall Summary", heading_style))
        story.append(Paragraph(overall_summary, summary_style))
        story.append(Spacer(1, 0.3*inch))
        
        # Individual Summaries (sample of first 10)
        story.append(Paragraph("Individual Article Summaries (Sample)", heading_style))
        
        # Show first 10 summaries
        valid_summaries = [s for s in individual_summaries if s and not s.startswith("Error") and s != "No content to summarize"]
        sample_summaries = valid_summaries[:10] if len(valid_summaries) > 10 else valid_summaries
        
        for i, summary in enumerate(sample_summaries, 1):
            story.append(Paragraph(f"<b>Article {i}:</b>", body_style))
            story.append(Paragraph(summary, summary_style))
            story.append(Spacer(1, 0.1*inch))
            
            # Add page break every 5 summaries
            if i % 5 == 0 and i < len(sample_summaries):
                story.append(PageBreak())
        
        if len(valid_summaries) > 10:
            story.append(Paragraph(f"<i>Note: Showing first 10 of {len(valid_summaries)} article summaries. Complete data available in CSV file.</i>", body_style))
        
        story.append(Spacer(1, 0.3*inch))
        
        # Disclaimer
        story.append(Paragraph("Disclaimer", heading_style))
        disclaimer_text = """
        This report was generated automatically using AI-powered analysis. The summaries and analysis are based on 
        the provided data and should be used for informational purposes only. Please verify important information 
        from original sources before making any decisions based on this analysis.
        """
        story.append(Paragraph(disclaimer_text, body_style))
        
        # Build PDF
        try:
            doc.build(story)
            logger.info(f"Successfully created PDF summary report: {pdf_path}")
            return pdf_path
            
        except Exception as e:
            logger.error(f"Failed to create PDF: {str(e)}")
            return ""
    
    def get_top_news_by_sentiment(self, df: pd.DataFrame, text_column: str, date_column: str, 
                                 sentiment_column: str, top_n: int = 5, positive: bool = True) -> List[Dict[str, Any]]:
        """Get top news items by sentiment"""
        try:
            if sentiment_column not in df.columns:
                return []
            
            valid_df = df[df[sentiment_column].notna()].copy()
            valid_df[sentiment_column] = pd.to_numeric(valid_df[sentiment_column], errors='coerce')
            valid_df = valid_df[valid_df[sentiment_column].notna()]
            
            if len(valid_df) == 0:
                return []
            
            # Sort by sentiment
            if positive:
                sorted_df = valid_df.sort_values(sentiment_column, ascending=False).head(top_n)
            else:
                sorted_df = valid_df.sort_values(sentiment_column, ascending=True).head(top_n)
            
            results = []
            for _, row in sorted_df.iterrows():
                date_str = ""
                if date_column and date_column in df.columns and not pd.isna(row[date_column]):
                    try:
                        date_obj = pd.to_datetime(row[date_column])
                        date_str = date_obj.strftime('%Y-%m-%d')
                    except:
                        date_str = str(row[date_column])[:10]
                
                # Format text
                text = str(row[text_column])
                if len(text) > 200:
                    text = text[:200] + "... [+" + str(len(text) - 200) + " chars]"
                
                results.append({
                    'date': date_str,
                    'text': text,
                    'sentiment_score': round(float(row[sentiment_column]), 6)
                })
            
            return results
            
        except Exception as e:
            logger.warning(f"Failed to get top news by sentiment: {str(e)}")
            return []
    
    def create_document_title(self, metadata: Dict[str, Any]) -> str:
        """Create a formatted document title"""
        title_parts = ["News Analysis Report"]
        
        if metadata.get('company_name'):
            title_parts.append(f"- {metadata['company_name']}")
        
        if metadata.get('ticker'):
            title_parts.append(f"({metadata['ticker']})")
        
        date_range = metadata.get('date_range', {})
        if date_range.get('start_date'):
            if date_range['start_date'] == date_range.get('end_date', ''):
                title_parts.append(f"- {date_range['start_date']}")
            else:
                title_parts.append(f"- {date_range['start_date']} to {date_range.get('end_date', '')}")
        
        if metadata.get('processed_items'):
            title_parts.append(f"- {metadata['processed_items']} News Items")
        
        return " ".join(title_parts)
    
    def process_file(self, file_path: str, analysis_type: str = "auto", output_dir: str = "output") -> Dict[str, Any]:
        """
        Main method to process file and generate analysis
        analysis_type: "summarization", "equity_research", or "auto" (detect based on data)
        """
        logger.info(f"Starting processing of file: {file_path}")
        
        # Load the file
        df = self.load_file(file_path)
        if df is None:
            return {"error": "Failed to load file"}
        
        # Identify columns
        text_column = self.identify_text_column(df)
        if text_column is None:
            return {"error": "Could not identify text column"}
        
        source_column = self.identify_source_column(df)
        date_column = self.identify_date_column(df)
        sentiment_column = self.identify_sentiment_column(df)
        
        logger.info(f"Using column '{text_column}' as text source")
        if source_column:
            logger.info(f"Using column '{source_column}' as source")
        if date_column:
            logger.info(f"Using column '{date_column}' as date")
        if sentiment_column:
            logger.info(f"Using column '{sentiment_column}' as sentiment")
        
        # Extract metadata
        company_info = self.extract_company_info(df, text_column)
        top_sources = self.get_top_sources(df, source_column) if source_column else []
        date_range = self.get_date_range(df, date_column) if date_column else {}
        
        # Auto-detect analysis type if not specified
        if analysis_type == "auto":
            if sentiment_column and company_info.get('ticker'):
                analysis_type = "equity_research"
            else:
                analysis_type = "summarization"
        
        logger.info(f"Analysis type: {analysis_type}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Prepare metadata
        metadata = {
            'company_name': company_info['company_name'],
            'ticker': company_info['ticker'],
            'date_range': date_range,
            'top_sources': top_sources,
            'date_column': date_column,
            'processed_items': len(df)
        }
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if analysis_type == "equity_research":
            return self._process_equity_research(df, metadata, text_column, source_column, 
                                               date_column, sentiment_column, output_dir, timestamp)
        else:
            return self._process_summarization(df, metadata, text_column, source_column, 
                                             date_column, output_dir, timestamp)
    
    def _process_equity_research(self, df: pd.DataFrame, metadata: Dict[str, Any], 
                                text_column: str, source_column: str, date_column: str, 
                                sentiment_column: str, output_dir: str, timestamp: str) -> Dict[str, Any]:
        """Process file for equity research analysis"""
        logger.info("Generating equity research report...")
        
        # Calculate sentiment metrics
        sentiment_metrics = self.calculate_sentiment_metrics(df, sentiment_column, source_column)
        
        # Extract keywords and themes
        keywords = self.extract_keywords_and_themes(df, text_column)
        
        # Get top news by sentiment
        top_positive_news = self.get_top_news_by_sentiment(df, text_column, date_column, sentiment_column, positive=True)
        top_negative_news = self.get_top_news_by_sentiment(df, text_column, date_column, sentiment_column, positive=False)
        
        # Get stock price data
        if metadata['ticker'] and metadata['date_range'].get('start_date'):
            price_data = self.get_real_stock_data(
                metadata['ticker'], 
                metadata['date_range']['start_date'], 
                metadata['date_range'].get('end_date', metadata['date_range']['start_date'])
            )
        else:
            price_data = self.generate_mock_price_data()
        
        # Create equity research PDF report
        pdf_report_path = self.create_equity_research_pdf(
            df, metadata, sentiment_metrics, keywords, 
            top_positive_news, top_negative_news, price_data, output_dir, timestamp
        )
        
        return {
            "success": True,
            "analysis_type": "equity_research",
            "processed_items": len(df),
            "text_column_used": text_column,
            "source_column_used": source_column,
            "date_column_used": date_column,
            "sentiment_column_used": sentiment_column,
            "company_info": metadata,
            "top_sources": metadata['top_sources'],
            "date_range": metadata['date_range'],
            "equity_report_file": pdf_report_path,
            "has_sentiment_data": sentiment_column is not None,
            "price_data_source": "Real" if price_data.get('price_data_available') else "Mock",
            "sentiment_metrics": sentiment_metrics,
            "keywords": keywords
        }
    
    def _process_summarization(self, df: pd.DataFrame, metadata: Dict[str, Any], 
                              text_column: str, source_column: str, date_column: str, 
                              output_dir: str, timestamp: str) -> Dict[str, Any]:
        """Process file for news summarization"""
        logger.info("Generating news summaries...")
        
        # Summarize individual texts
        summaries = []
        original_texts = df[text_column].tolist()
        
        logger.info(f"Processing {len(original_texts)} news items...")
        
        for i, text in enumerate(original_texts):
            logger.info(f"Processing item {i+1}/{len(original_texts)}")
            summary = self.summarize_single_text(text)
            summaries.append(summary)
            time.sleep(0.5)  # Rate limiting
        
        # Create overall summary
        overall_summary = self.create_overall_summary(summaries, metadata)
        
        # Create document title
        document_title = self.create_document_title(metadata)
        
        # Create results dataframe
        results_df = df.copy()
        results_df['individual_summary'] = summaries
        
        # Save individual summaries to CSV
        filename_parts = ["news_summaries"]
        if metadata['company_name']:
            clean_name = "".join(c for c in metadata['company_name'] if c.isalnum() or c in (' ', '-', '_')).rstrip()
            filename_parts.append(clean_name.replace(' ', '_'))
        if metadata['ticker']:
            filename_parts.append(metadata['ticker'])
        filename_parts.append(timestamp)
        
        output_filename = f"{'_'.join(filename_parts)}.csv"
        output_path = os.path.join(output_dir, output_filename)
        results_df.to_csv(output_path, index=False)
        
        # Create PDF summary document
        pdf_summary_path = self.create_news_summary_pdf(df, metadata, summaries, overall_summary, output_dir, timestamp)
        
        return {
            "success": True,
            "analysis_type": "summarization",
            "processed_items": len(summaries),
            "text_column_used": text_column,
            "source_column_used": source_column,
            "date_column_used": date_column,
            "company_info": metadata,
            "top_sources": metadata['top_sources'],
            "date_range": metadata['date_range'],
            "document_title": document_title,
            "output_file": output_path,
            "overall_summary": overall_summary,
            "overall_summary_file": pdf_summary_path,
            "individual_summaries": summaries
        }


def get_available_columns(file_path: str) -> List[str]:
    """Helper function to get available columns from a file"""
    try:
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.csv':
            df = pd.read_csv(file_path, nrows=1)
        elif file_extension == '.xlsx':
            df = pd.read_excel(file_path, nrows=1)
        elif file_extension == '.json':
            df = pd.read_json(file_path)
        else:
            return []
            
        return df.columns.tolist()
    except Exception:
        return []


# Example usage functions
def generate_news_summary(file_path: str, openai_api_key: str, output_dir: str = "output"):
    """Generate news summaries from a file"""
    bot =UnifiedSocialMediaAndNewsAnalysisBot(openai_api_key)
    return bot.process_file(file_path, "summarization", output_dir)


def generate_equity_research_report(file_path: str, openai_api_key: str, output_dir: str = "output"):
    """Generate equity research report from a file"""
    bot = UnifiedSocialMediaAndNewsAnalysisBot(openai_api_key)
    return bot.process_file(file_path, "equity_research", output_dir)


def auto_analyze_file(file_path: str, openai_api_key: str, output_dir: str = "output"):
    """Automatically determine analysis type and process file"""
    bot = UnifiedSocialMediaAndNewsAnalysisBot(openai_api_key)
    return bot.process_file(file_path, "auto", output_dir)


# Legacy compatibility
class NewsSummarizerBot(UnifiedSocialMediaAndNewsAnalysisBot):
    """Legacy compatibility class for news summarization"""
    def process_news_file(self, file_path: str, output_dir: str = "output"):
        return self.process_file(file_path, "summarization", output_dir)


class EquityResearchBot(UnifiedSocialMediaAndNewsAnalysisBot):
    """Legacy compatibility class for equity research"""  
    def process_news_file(self, file_path: str, output_dir: str = "output"):
        return self.process_file(file_path, "equity_research", output_dir)