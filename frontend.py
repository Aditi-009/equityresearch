import streamlit as st
import pandas as pd
import json
import os
import tempfile
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.application import MIMEApplication
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import re
warnings.filterwarnings('ignore')

# Import the unified backend
try:
    from backend import UnifiedSocialMediaAndNewsAnalysisBot, get_available_columns
except ImportError:
    st.error("Please make sure 'backend.py' is in the same directory as this file.")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Unified Social Media & News Analysis Bot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #2e8b57);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .sub-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2e8b57;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #2e8b57;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f0f2f6, #ffffff);
        padding: 1.5rem;
        border-radius: 0.8rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
        margin: 1rem 0;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
        margin: 1rem 0;
    }
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #f5c6cb;
        margin: 1rem 0;
    }
    .report-container {
        background-color: #ffffff;
        padding: 2rem;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        font-family: 'Courier New', monospace;
        white-space: pre-wrap;
        margin-top: 1rem;
        max-height: 600px;
        overflow-y: auto;
    }
    .analysis-type-card {
        background: linear-gradient(135deg, #ffffff, #f8f9fa);
        padding: 1.5rem;
        border-radius: 0.8rem;
        border: 2px solid #e9ecef;
        margin: 1rem 0;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    .analysis-type-card:hover {
        border-color: #1f77b4;
        box-shadow: 0 4px 8px rgba(31, 119, 180, 0.2);
    }
    .analysis-type-card.selected {
        border-color: #1f77b4;
        background: linear-gradient(135deg, #e3f2fd, #f0f8ff);
    }
    .tab-content {
        padding: 1.5rem;
        background-color: #ffffff;
        border-radius: 0.5rem;
        border: 1px solid #dee2e6;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    if 'processing_complete' not in st.session_state:
        st.session_state.processing_complete = False
    if 'report_data' not in st.session_state:
        st.session_state.report_data = None
    if 'uploaded_file_processed' not in st.session_state:
        st.session_state.uploaded_file_processed = False
    if 'analysis_type' not in st.session_state:
        st.session_state.analysis_type = "auto"
    if 'email_sent' not in st.session_state:
        st.session_state.email_sent = False

def validate_email(email: str) -> bool:
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    return re.match(pattern, email) is not None

def validate_api_key(api_key: str) -> bool:
    """Validate OpenAI API key format"""
    return api_key.startswith('sk-') and len(api_key) > 20

def send_results_via_email(email_address: str, results: dict, sender_email: str, sender_password: str) -> bool:
    """Send analysis results via email"""
    try:
        smtp_server = "smtp.gmail.com"
        smtp_port = 587
        
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = email_address
        
        # Determine subject based on analysis type
        analysis_type = results.get('analysis_type', 'analysis')
        if analysis_type == 'equity_research':
            subject = f"Equity Research Report - {results.get('company_info', {}).get('company_name', 'Analysis')}"
        else:
            subject = f"News Summary Report - {results.get('document_title', 'Analysis')}"
        
        msg['Subject'] = subject
        
        # Create email body based on analysis type
        if analysis_type == 'equity_research':
            html_body = create_equity_email_body(results)
        else:
            html_body = create_summary_email_body(results)
        
        msg.attach(MIMEText(html_body, 'html'))
        
        # Attach files if they exist
        if "equity_report_file" in results and os.path.exists(results["equity_report_file"]):
            with open(results["equity_report_file"], "rb") as f:
                attachment = MIMEApplication(f.read(), _subtype="pdf")
                attachment.add_header('Content-Disposition', 'attachment', 
                                    filename=os.path.basename(results["equity_report_file"]))
                msg.attach(attachment)
        
        if "output_file" in results and os.path.exists(results["output_file"]):
            with open(results["output_file"], "rb") as f:
                attachment = MIMEApplication(f.read(), _subtype="csv")
                attachment.add_header('Content-Disposition', 'attachment', 
                                    filename=os.path.basename(results["output_file"]))
                msg.attach(attachment)
        
        if "overall_summary_file" in results and os.path.exists(results["overall_summary_file"]):
            with open(results["overall_summary_file"], "rb") as f:
                attachment = MIMEApplication(f.read(), _subtype="pdf")
                attachment.add_header('Content-Disposition', 'attachment', 
                                    filename=os.path.basename(results["overall_summary_file"]))
                msg.attach(attachment)
        
        # Send email
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()
        
        return True
        
    except Exception as e:
        st.error(f"Failed to send email: {str(e)}")
        return False

def create_equity_email_body(results: dict) -> str:
    """Create HTML email body for equity research report"""
    company_info = results.get("company_info", {})
    sentiment_metrics = results.get("sentiment_metrics", {})
    
    return f"""
    <html>
    <head>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .header {{ background: linear-gradient(90deg, #1f77b4, #2e8b57); color: white; padding: 20px; border-radius: 10px; text-align: center; }}
            .section {{ margin: 20px 0; padding: 15px; border-left: 4px solid #1f77b4; background-color: #f8f9fa; }}
            .metric {{ background: #e9ecef; padding: 10px; border-radius: 5px; margin: 10px 0; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Equity Research Report</h1>
            <h2>{company_info.get('company_name', 'Company Analysis')} ({company_info.get('ticker', 'N/A')})</h2>
            <p>Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
        </div>
        
        <div class="section">
            <h2>Executive Summary</h2>
            <div class="metric"><strong>Overall Sentiment:</strong> {sentiment_metrics.get('average_sentiment', 0):+.2f}</div>
            <div class="metric"><strong>Total Mentions:</strong> {sentiment_metrics.get('total_mentions', 0)}</div>
            <div class="metric"><strong>Items Processed:</strong> {results.get('processed_items', 0)}</div>
        </div>
        
        <div class="section">
            <h2>Analysis Details</h2>
            <p><strong>Data Source:</strong> {results.get('price_data_source', 'N/A')} price data</p>
            <p><strong>Sentiment Data:</strong> {'Available' if results.get('has_sentiment_data') else 'Not Available'}</p>
        </div>
        
        <div class="section" style="text-align: center; color: #666;">
            <p>This report was generated automatically by the Unified Social Media And News Analysis Bot</p>
            <p>Powered by AI | Delivered to your inbox</p>
        </div>
    </body>
    </html>
    """

def create_summary_email_body(results: dict) -> str:
    """Create HTML email body for news summary report"""
    company_info = results.get("company_info", {})
    date_range = results.get("date_range", {})
    
    return f"""
    <html>
    <head>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .header {{ background: linear-gradient(90deg, #1f77b4, #2e8b57); color: white; padding: 20px; border-radius: 10px; text-align: center; }}
            .section {{ margin: 20px 0; padding: 15px; border-left: 4px solid #1f77b4; background-color: #f8f9fa; }}
            .summary-box {{ background-color: #ffffff; padding: 20px; border-radius: 8px; border: 1px solid #ddd; margin: 15px 0; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>{results.get('document_title', 'News Summary Report')}</h1>
            <p>Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
        </div>
        
        <div class="section">
            <h2>Summary Details</h2>
            {'<p><strong>Company:</strong> ' + company_info.get('company_name', '') + '</p>' if company_info.get('company_name') else ''}
            {'<p><strong>Ticker:</strong> ' + company_info.get('ticker', '') + '</p>' if company_info.get('ticker') else ''}
            <p><strong>Items Processed:</strong> {results.get('processed_items', 0)}</p>
        </div>
        
        <div class="section">
            <h2>Overall Summary</h2>
            <div class="summary-box">
                {results.get('overall_summary', 'No summary available').replace(chr(10), '<br>')}
            </div>
        </div>
        
        <div class="section" style="text-align: center; color: #666;">
            <p>This summary was generated automatically by the Unified Social Media And News Analysis Bot</p>
            <p>Powered by AI | Delivered to your inbox</p>
        </div>
    </body>
    </html>
    """

def create_sentiment_charts(result_data):
    """Create sentiment visualization charts for equity research"""
    if not result_data or 'success' not in result_data or not result_data['success']:
        return None, None, None
    
    sentiment_metrics = result_data.get('sentiment_metrics', {})
    
    # Chart 1: Overall Sentiment - News vs Social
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
        textposition='outside'
    ))
    
    fig1.update_layout(
        title="Overall Sentiment - News vs Social + Equal-weight Overall",
        yaxis_title="Sentiment Score",
        xaxis_title="Source Type",
        showlegend=False,
        height=400
    )
    
    # Chart 2: Sentiment Distribution
    fig2 = go.Figure()
    
    distribution = sentiment_metrics.get('sentiment_distribution', {})
    labels = ['Positive', 'Neutral', 'Negative']
    values = [distribution.get('positive', 0), distribution.get('neutral', 0), distribution.get('negative', 0)]
    colors = ['#2E8B57', '#FFA500', '#DC143C']
    
    fig2.add_trace(go.Pie(
        labels=labels,
        values=values,
        marker_colors=colors,
        textinfo='label+percent'
    ))
    
    fig2.update_layout(
        title="Sentiment Distribution",
        height=400
    )
    
    # Chart 3: Top Sources (if available)
    fig3 = go.Figure()
    
    top_sources = result_data.get('top_sources', [])
    if top_sources:
        sources = [source[0] for source in top_sources]
        counts = [source[1] for source in top_sources]
        
        fig3.add_trace(go.Bar(
            x=sources,
            y=counts,
            marker_color='#1f77b4',
            text=counts,
            textposition='outside'
        ))
        
        fig3.update_layout(
            title="Top News Sources",
            yaxis_title="Mention Count",
            xaxis_title="Source",
            height=400,
            xaxis_tickangle=-45
        )
    else:
        fig3.add_annotation(
            text="No source data available",
            x=0.5, y=0.5,
            xref="paper", yref="paper",
            showarrow=False,
            font=dict(size=20)
        )
        fig3.update_layout(title="Top News Sources", height=400)
    
    return fig1, fig2, fig3

def display_file_preview(df, max_rows=5):
    """Display a preview of the uploaded file"""
    st.markdown('<div class="sub-header">File Preview</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rows", len(df))
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        st.metric("File Size", f"{df.memory_usage(deep=True).sum() / 1024:.1f} KB")
    
    st.markdown("**Column Information:**")
    col_info = pd.DataFrame({
        'Column': df.columns,
        'Data Type': [str(dtype) for dtype in df.dtypes],
        'Non-Null Count': [df[col].notna().sum() for col in df.columns],
        'Sample Value': [str(df[col].iloc[0]) if len(df) > 0 and df[col].notna().any() else 'N/A' for col in df.columns]
    })
    st.dataframe(col_info, use_container_width=True)
    
    st.markdown("**Data Preview:**")
    st.dataframe(df.head(max_rows), use_container_width=True)

def display_analysis_type_selector():
    """Display analysis type selection interface"""
    st.markdown('<div class="sub-header">Analysis Type</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Auto-Detect", key="auto_btn", 
                    help="Automatically determine the best analysis type based on your data",
                    use_container_width=True):
            st.session_state.analysis_type = "auto"
        
        if st.session_state.analysis_type == "auto":
            st.markdown("""
            <div class="analysis-type-card selected">
                <h4>Auto-Detect</h4>
                <p>Automatically chooses between summarization and equity research based on your data structure.</p>
                <ul>
                    <li>Detects sentiment columns for equity analysis</li>
                    <li>Identifies ticker/company information</li>
                    <li>Optimizes processing approach</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        if st.button("News Summarization", key="summary_btn",
                    help="Generate individual and overall summaries of news articles",
                    use_container_width=True):
            st.session_state.analysis_type = "summarization"
        
        if st.session_state.analysis_type == "summarization":
            st.markdown("""
            <div class="analysis-type-card selected">
                <h4>News Summarization</h4>
                <p>Creates individual summaries and overall analysis of news articles with company insights.</p>
                <ul>
                    <li>Individual article summaries using AI</li>
                    <li>Overall thematic analysis</li>
                    <li>Source and trend identification</li>
                    <li>PDF and CSV outputs</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    
    with col3:
        if st.button("Equity Research", key="equity_btn",
                    help="Generate comprehensive equity research reports with sentiment analysis",
                    use_container_width=True):
            st.session_state.analysis_type = "equity_research"
        
        if st.session_state.analysis_type == "equity_research":
            st.markdown("""
            <div class="analysis-type-card selected">
                <h4>Equity Research</h4>
                <p>Professional equity research reports with sentiment analysis, price targets, and recommendations.</p>
                <ul>
                    <li>Sentiment analysis and scoring</li>
                    <li>Price targets and recommendations</li>
                    <li>Professional PDF reports</li>
                    <li>Chart generation and visualizations</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

def display_results(results: dict):
    """Display processing results based on analysis type"""
    if results.get("error"):
        st.error(f"Error: {results['error']}")
        return
    
    analysis_type = results.get('analysis_type', 'analysis')
    
    st.markdown("""
    <div class="success-message">
        <strong>Processing Complete!</strong><br>
        Your analysis has been generated successfully.
    </div>
    """, unsafe_allow_html=True)
    
    # Display results based on analysis type
    if analysis_type == 'equity_research':
        display_equity_research_results(results)
    else:
        display_summarization_results(results)
    
    # Email delivery section (common to both)
    display_email_section(results)
    
    # Reset button
    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Process Another File", type="secondary", use_container_width=True):
            st.session_state.processing_complete = False
            st.session_state.report_data = None
            st.session_state.uploaded_file_processed = False
            st.session_state.email_sent = False
            st.rerun()
    
    with col2:
        if st.button("Share Results", type="secondary", use_container_width=True):
            st.info("Configure email settings below to receive results in your inbox!")

def display_equity_research_results(results: dict):
    """Display equity research specific results"""
    # Display summary metrics
    st.markdown('<div class="sub-header">Analysis Summary</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    company_info = results.get('company_info', {})
    sentiment_metrics = results.get('sentiment_metrics', {})
    
    with col1:
        st.metric("Items Processed", results.get("processed_items", 0))
    
    with col2:
        st.metric("Company", company_info.get('company_name', 'Not Found')[:15] + "..." if len(company_info.get('company_name', '')) > 15 else company_info.get('company_name', 'Not Found'))
    
    with col3:
        st.metric("Ticker", company_info.get('ticker', 'N/A'))
    
    with col4:
        st.metric("Avg Sentiment", f"{sentiment_metrics.get('average_sentiment', 0):+.3f}")
    
    with col5:
        st.metric("Price Data", results.get('price_data_source', 'Mock'))
    
    # Company Information
    if company_info:
        st.markdown('<div class="sub-header">Company Information</div>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Company Name:** {company_info.get('company_name', 'Not identified')}")
            st.write(f"**Ticker Symbol:** {company_info.get('ticker', 'Not identified')}")
        
        with col2:
            date_range = results.get('date_range', {})
            st.write(f"**Date Range:** {date_range.get('start_date', 'N/A')} to {date_range.get('end_date', 'N/A')}")
            st.write(f"**Sentiment Available:** {'Yes' if results.get('has_sentiment_data') else 'No'}")
    
    # Sentiment Breakdown
    if sentiment_metrics:
        st.markdown('<div class="sub-header">Sentiment Breakdown</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("News Sentiment", 
                     f"{sentiment_metrics.get('news_vs_social', {}).get('news', {}).get('avg_sentiment', 0):+.3f}",
                     help=f"{sentiment_metrics.get('news_vs_social', {}).get('news', {}).get('count', 0)} articles")
        
        with col2:
            st.metric("Social Sentiment", 
                     f"{sentiment_metrics.get('news_vs_social', {}).get('social', {}).get('avg_sentiment', 0):+.3f}",
                     help=f"{sentiment_metrics.get('news_vs_social', {}).get('social', {}).get('count', 0)} posts")
        
        with col3:
            distribution = sentiment_metrics.get('sentiment_distribution', {})
            positive_pct = (distribution.get('positive', 0) / sentiment_metrics.get('total_mentions', 1)) * 100
            st.metric("Positive %", f"{positive_pct:.1f}%")
    
    # Visualization Charts
    st.markdown('<div class="sub-header">Sentiment Analysis Charts</div>', unsafe_allow_html=True)
    
    fig1, fig2, fig3 = create_sentiment_charts(results)
    
    if fig1 and fig2 and fig3:
        tab1, tab2, tab3 = st.tabs(["Overall Sentiment", "Sentiment Distribution", "Top Sources"])
        
        with tab1:
            st.plotly_chart(fig1, use_container_width=True)
        
        with tab2:
            st.plotly_chart(fig2, use_container_width=True)
        
        with tab3:
            st.plotly_chart(fig3, use_container_width=True)
    
    # Keywords and Themes
    keywords = results.get('keywords', [])
    if keywords:
        st.markdown('<div class="sub-header">Key Themes</div>', unsafe_allow_html=True)
        
        # Display top keywords in a nice format
        keyword_cols = st.columns(min(len(keywords), 5))
        for i, (keyword, count) in enumerate(keywords[:5]):
            with keyword_cols[i]:
                st.metric(keyword.title(), count)
        
        # Show remaining keywords if any
        if len(keywords) > 5:
            with st.expander("View All Keywords"):
                remaining_keywords = keywords[5:]
                for keyword, count in remaining_keywords:
                    st.write(f"**{keyword.title()}:** {count}")
    
    # Download section
    st.markdown('<div class="sub-header">Download Report</div>', unsafe_allow_html=True)
    
    if 'equity_report_file' in results and os.path.exists(results['equity_report_file']):
        with open(results['equity_report_file'], "rb") as file:
            st.download_button(
                label="Download Complete Equity Research Report (PDF)",
                data=file.read(),
                file_name=os.path.basename(results['equity_report_file']),
                mime="application/pdf",
                use_container_width=True
            )

def display_summarization_results(results: dict):
    """Display news summarization specific results"""
    # Display document title prominently
    document_title = results.get("document_title", "News Summary Report")
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(90deg, #1f77b4, #2e8b57);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin: 20px 0;
            text-align: center;
        ">
            <h2 style="margin: 0; color: white;">{document_title}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Display summary statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Items Processed", results.get("processed_items", 0))
    
    with col2:
        st.metric("Text Column Used", results.get("text_column_used", "N/A"))
    
    with col3:
        source_col = results.get("source_column_used", "Not found")
        st.metric("Source Column", source_col if source_col else "Not found")
    
    with col4:
        if "output_file" in results and os.path.exists(results["output_file"]):
            file_size = os.path.getsize(results["output_file"]) / 1024
            st.metric("Output File Size", f"{file_size:.1f} KB")
    
    st.divider()
    
    # Display company information
    company_info = results.get("company_info", {})
    if company_info and (company_info.get('company_name') or company_info.get('ticker')):
        st.markdown('<div class="sub-header">Company Information</div>', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if company_info.get('company_name'):
                st.info(f"**Company:** {company_info['company_name']}")
            else:
                st.info("**Company:** Not identified")
        
        with col2:
            if company_info.get('ticker'):
                st.info(f"**Ticker:** {company_info['ticker']}")
            else:
                st.info("**Ticker:** Not identified")
        
        with col3:
            date_range = results.get('date_range', {})
            if date_range.get('start_date'):
                if date_range['start_date'] == date_range.get('end_date', ''):
                    st.info(f"**Date:** {date_range['start_date']}")
                else:
                    st.info(f"**Date Range:** {date_range['start_date']} to {date_range.get('end_date', '')}")
            else:
                st.info("**Date:** Not identified")
    
    # Display top sources
    top_sources = results.get("top_sources", [])
    if top_sources:
        st.markdown('<div class="sub-header">Top News Sources</div>', unsafe_allow_html=True)
        
        for i, (source, count) in enumerate(top_sources, 1):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**{i}. {source}**")
            with col2:
                st.metric("Articles", count)
    
    # Display overall summary
    st.markdown('<div class="sub-header">Overall News Summary</div>', unsafe_allow_html=True)
    overall_summary = results.get("overall_summary", "No summary available")
    
    st.markdown(
        f"""
        <div style="
            background-color: #f8f9fa;
            padding: 25px;
            border-radius: 10px;
            border-left: 5px solid #1f77b4;
            margin: 15px 0;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        ">
            <div style="line-height: 1.6; color: #333;">
                {overall_summary.replace(chr(10), '<br>')}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    # Download section
    st.markdown('<div class="sub-header">Download Results</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if "output_file" in results and os.path.exists(results["output_file"]):
            with open(results["output_file"], "rb") as file:
                filename = os.path.basename(results["output_file"])
                st.download_button(
                    label="Download Detailed CSV",
                    data=file.read(),
                    file_name=filename,
                    mime="text/csv",
                    help="Contains original data with individual summaries",
                    use_container_width=True
                )
    
    with col2:
        if "overall_summary_file" in results and os.path.exists(results["overall_summary_file"]):
            with open(results["overall_summary_file"], "rb") as file:
                filename = os.path.basename(results["overall_summary_file"])
                st.download_button(
                    label="Download Complete Report (PDF)",
                    data=file.read(),
                    file_name=filename,
                    mime="application/pdf",
                    help="Complete report with metadata, sources, and summary",
                    use_container_width=True
                )
    
    # Display individual summaries
    with st.expander("View Individual Summaries", expanded=False):
        individual_summaries = results.get("individual_summaries", [])
        
        if individual_summaries:
            search_term = st.text_input("Search summaries:", placeholder="Enter keywords to filter summaries...")
            
            filtered_summaries = individual_summaries
            if search_term:
                filtered_summaries = [s for s in individual_summaries if search_term.lower() in s.lower()]
                st.info(f"Found {len(filtered_summaries)} summaries matching '{search_term}'")
            
            for i, summary in enumerate(filtered_summaries, 1):
                with st.container():
                    st.markdown(f"**Item {i}:**")
                    st.markdown(
                        f"""
                        <div style="
                            background-color: #fafafa;
                            padding: 15px;
                            border-radius: 8px;
                            border-left: 3px solid #28a745;
                            margin: 10px 0;
                        ">
                            {summary}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
        else:
            st.write("No individual summaries available.")

def display_email_section(results: dict):
    """Display email delivery section"""
    st.markdown('<div class="sub-header">Email Delivery</div>', unsafe_allow_html=True)
    
    with st.expander("Email Configuration (Required for sending)", expanded=not st.session_state.email_sent):
        st.markdown("""
        **To send emails, you need to configure SMTP settings:**
        
        **For Gmail users:**
        1. Enable 2-Factor Authentication on your Google account
        2. Generate an App Password: [Google App Passwords](https://myaccount.google.com/apppasswords)
        3. Use your Gmail address and the generated App Password below
        
        **For other email providers:**
        - Use your email provider's SMTP settings
        """)
        
        email_col1, email_col2 = st.columns(2)
        
        with email_col1:
            sender_email = st.text_input(
                "Email Address (sender):",
                placeholder="your-email@gmail.com",
                help="The email address that will send the results"
            )
        
        with email_col2:
            sender_password = st.text_input(
                "Email App Password:",
                type="password",
                placeholder="App Password (not your regular password)",
                help="For Gmail: Use App Password, not your regular password"
            )
    
    if not st.session_state.email_sent:
        if sender_email and sender_password:
            email_col1, email_col2 = st.columns([2, 1])
            
            with email_col1:
                user_email = st.text_input(
                    "Recipient Email Address:",
                    placeholder="recipient@example.com",
                    help="Where to send the analysis results"
                )
            
            with email_col2:
                st.write("")  # Spacer
                st.write("")  # Spacer
                if st.button("Send Results", type="primary", disabled=not user_email or not validate_email(user_email)):
                    if validate_email(user_email):
                        with st.spinner("Sending email..."):
                            if send_results_via_email(user_email, results, sender_email, sender_password):
                                st.success(f"Results sent successfully to {user_email}!")
                                st.session_state.email_sent = True
                                st.rerun()
                            else:
                                st.error("Failed to send email. Please check your credentials and try again.")
                    else:
                        st.error("Please enter a valid recipient email address")
        else:
            st.info("Please configure your email settings above to send results via email.")
    else:
        st.success("Results have been sent via email!")
        if st.button("Send to Different Email", type="secondary"):
            st.session_state.email_sent = False
            st.rerun()

def main():
    """Main Streamlit application"""
    initialize_session_state()
    
    # Main header
    st.markdown('<div class="main-header">Unified Social Media And News Analysis Bot</div>', unsafe_allow_html=True)
    st.markdown("**AI-powered analysis tool that processes news data for summarization or equity research with automatic detection of optimal analysis type.**")
    
    st.divider()
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # OpenAI API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            help="Enter your OpenAI API key. Get one from https://platform.openai.com/api-keys"
        )
        
        if api_key and not validate_api_key(api_key):
            st.error("Invalid API key format. Should start with 'sk-'")
        
        st.divider()
        
        # File upload section
        st.header("Upload File")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'json'],
            help="Supported formats: CSV, Excel (.xlsx), JSON"
        )
        
        if uploaded_file:
            st.success(f"File uploaded: {uploaded_file.name}")
        
        st.divider()
        
        # About section
        with st.expander("About"):
            st.write("""
            **Unified Features:**
            - Auto-detects optimal analysis type
            - News Summarization: Individual and overall summaries from news articles and social media posts
            - Equity Research: Professional reports with sentiment analysis from multiple sources
            - Company and ticker identification
            - Source analysis including social media platforms (Reddit, X/Twitter)
            - Date range analysis
            - Email delivery of results
            - Multiple output formats (PDF, CSV)
            
            **Supported Sources:**
            - Traditional news outlets (Reuters, Bloomberg, CNN, etc.)
            - Social media platforms (Reddit, X/Twitter, Facebook)
            - Financial news sites (Yahoo Finance, Seeking Alpha, etc.)
            - Tech news sites (TechCrunch, The Verge, etc.)
            
            **Analysis Types:**
            1. **Auto-Detect**: Automatically chooses based on data
            2. **News Summarization**: Focus on content summarization
            3. **Equity Research**: Professional financial analysis
            """)

        # Update file format guide
        with st.expander("File Format Guide"):
            st.write("""
            **Required:**
            - At least one column with text content (article, headline, text, content, post, etc.)
            
            **Optional but recommended:**
            - Source/Publisher column (source, publisher, outlet, url, platform)
            - Date/Timestamp column (date, timestamp, published, posted_at)
            - Company/Ticker columns (company, ticker, symbol)
            - Sentiment scores (sentiment_score, sentiment, polarity)
            
            **Supported Sources:**
            - News articles from major outlets
            - Reddit posts and comments
            - X/Twitter posts (formerly Twitter)
            - Facebook posts and comments
            - Blog posts and press releases
            
            **Common column names:**
            - Text: text, content, article, news, headline, headline_or_text, post, comment
            - Source: source, publisher, outlet, url, source_url, platform
            - Date: date, timestamp, published, pub_date, created_at, posted_at
            - Company: company, ticker, symbol
            - Sentiment: sentiment_score, sentiment, polarity, compound
            """)

    
    # Main content area
    if not api_key or not validate_api_key(api_key):
        st.info("Please enter your OpenAI API key in the sidebar to get started.")
        
        with st.expander("How to get an OpenAI API Key"):
            st.write("""
            1. Go to [OpenAI Platform](https://platform.openai.com/api-keys)
            2. Sign up or log in to your account
            3. Navigate to API Keys section
            4. Click "Create new secret key"
            5. Copy the key and paste it in the sidebar
            
            **Note:** You'll need credits in your OpenAI account to use the API.
            """)
        return
    
    if not uploaded_file:
        st.info("Please upload a file to begin processing.")
        
        # Show example of expected file formats
        with st.expander("Expected File Format Examples"):
            st.write("Your file should contain text data and optionally source/date/sentiment information:")
            
            # News summarization example
            st.write("**Example 1: News Summarization Data**")
            example_data_1 = {
                'date': ['2024-01-15', '2024-01-15', '2024-01-16'],
                'source': ['Reuters', 'Bloomberg', 'Financial Times'],
                'headline': ['Company reports strong Q4', 'Growth in services division', 'Sales surge beats expectations'],
                'text': [
                    'Company announced strong fourth quarter results with revenue up 15%...',
                    'The company reported impressive growth in its services division during Q4...',
                    'Sales surged 20% year-over-year, beating analyst expectations...'
                ],
                'company': ['Apple Inc', 'Apple Inc', 'Apple Inc'],
                'ticker': ['AAPL', 'AAPL', 'AAPL']
            }
            st.dataframe(pd.DataFrame(example_data_1))
            
            st.write("**Example 2: Equity Research Data (with sentiment)**")
            example_data_2 = {
                'date': ['2024-01-15', '2024-01-15', '2024-01-16'],
                'source': ['Reddit', 'Yahoo Finance', 'Seeking Alpha'],
                'headline_or_text': ['Great earnings beat!', 'Strong quarter results', 'Concerns about guidance'],
                'sentiment_score': [0.8, 0.6, -0.2],
                'ticker': ['AAPL', 'AAPL', 'AAPL']
            }
            st.dataframe(pd.DataFrame(example_data_2))
            st.caption("The bot will automatically detect the optimal analysis type based on your data structure.")
        
        return
    
    # Process the uploaded file
    if uploaded_file and not st.session_state.processing_complete:
        try:
            # Save uploaded file
            with tempfile.NamedTemporaryFile(delete=False, suffix=f'.{uploaded_file.name.split(".")[-1]}') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Load and preview file
            file_extension = uploaded_file.name.split('.')[-1].lower()
            
            if file_extension == 'csv':
                df = pd.read_csv(tmp_file_path)
            elif file_extension == 'xlsx':
                df = pd.read_excel(tmp_file_path)
            elif file_extension == 'json':
                df = pd.read_json(tmp_file_path)
            
            # Display file preview
            with st.expander("File Preview & Information", expanded=True):
                display_file_preview(df)
            
            # Display analysis type selector
            display_analysis_type_selector()
            
            # Show detected metadata
            with st.expander("Detected Metadata", expanded=False):
                # Create temporary bot instance to detect columns
                bot = UnifiedSocialMediaAndNewsAnalysisBot(api_key)
                text_col = bot.identify_text_column(df)
                source_col = bot.identify_source_column(df)
                date_col = bot.identify_date_column(df)
                sentiment_col = bot.identify_sentiment_column(df)
                company_info = bot.extract_company_info(df, text_col) if text_col else {'company_name': '', 'ticker': ''}
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.write(f"**Text Column:** {text_col or 'Not found'}")
                with col2:
                    st.write(f"**Source Column:** {source_col or 'Not found'}")
                with col3:
                    st.write(f"**Date Column:** {date_col or 'Not found'}")
                with col4:
                    st.write(f"**Sentiment Column:** {sentiment_col or 'Not found'}")
                
                if company_info['company_name'] or company_info['ticker']:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Company:** {company_info['company_name'] or 'Not found'}")
                    with col2:
                        st.write(f"**Ticker:** {company_info['ticker'] or 'Not found'}")
                
                # Predict analysis type
                if st.session_state.analysis_type == "auto":
                    if sentiment_col and text_col:
                        predicted_type = "Equity Research (sentiment data detected)"
                    elif text_col:
                        predicted_type = "News Summarization (no sentiment data)"
                    else:
                        predicted_type = "Unable to determine"
                    
                    st.info(f"**Predicted Analysis Type:** {predicted_type}")
            
            # Processing section
            st.markdown('<div class="sub-header">Processing Options</div>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.markdown("**Ready to process your data**")
                st.markdown(f"File: `{uploaded_file.name}` ({len(df)} rows, {len(df.columns)} columns)")
                st.markdown(f"Analysis Type: **{st.session_state.analysis_type.replace('_', ' ').title()}**")
            
            with col2:
                process_button = st.button(
                    "Start Processing",
                    type="primary",
                    use_container_width=True
                )
            
            # Process the file when button is clicked
            if process_button:
                if not st.session_state.uploaded_file_processed:
                    with st.spinner("Analyzing data and generating results..."):
                        try:
                            # Initialize the bot and process the file
                            bot = UnifiedSocialMediaAndNewsAnalysisBot(api_key)
                            result = bot.process_file(tmp_file_path, st.session_state.analysis_type)
                            
                            # Store results in session state
                            st.session_state.report_data = result
                            st.session_state.processing_complete = True
                            st.session_state.uploaded_file_processed = True
                            
                            # Clean up temporary file
                            os.unlink(tmp_file_path)
                            
                        except Exception as e:
                            st.error(f"Error processing file: {str(e)}")
                            return
            
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
    
    # Display results if processing is complete
    if st.session_state.processing_complete and st.session_state.report_data:
        display_results(st.session_state.report_data)

if __name__ == "__main__":
    main()