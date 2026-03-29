import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
from collections import Counter
import io
import base64
from datetime import datetime
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI-Powered Customer Feedback Analysis",
    page_icon="🌱🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for responsive design and bottom navigation
st.markdown("""
<style>
/* Responsive Design */
@media (max-width: 768px) {
    .stColumns {
        flex-direction: column !important;
    }
    .stButton > button {
        width: 100% !important;
    }
}

/* Bottom Navigation - Fixed at bottom */
.bottom-nav {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background-color: #ffffff;
    padding: 10px;
    border-top: 2px solid #e1e5e9;
    z-index: 99999;
    display: flex;
    justify-content: space-around;
    align-items: center;
    box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
}

.bottom-nav button {
    background: none;
    border: none;
    padding: 8px 12px;
    cursor: pointer;
    border-radius: 8px;
    transition: all 0.3s;
    font-size: 14px;
    min-width: 80px;
}

.bottom-nav button:hover {
    background-color: #f0f2f6;
}

.bottom-nav button.active {
    background-color: #1f77b4;
    color: white;
}

/* Main content padding to avoid overlap with fixed nav */
.main-content {
    padding-bottom: 80px;
    min-height: calc(100vh - 60px);
}

/* Remove extra white space */
.stApp > div {
    padding-top: 0 !important;
}

.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}

/* Fixed bottom navigation for Streamlit */
.stApp > div > div > div > div > div {
    padding-bottom: 80px !important;
}

/* Ensure bottom navigation stays fixed */
.css-1d391kg {
    position: fixed !important;
    bottom: 0 !important;
    left: 0 !important;
    right: 0 !important;
    z-index: 99999 !important;
    background: white !important;
    border-top: 2px solid #e1e5e9 !important;
    padding: 10px !important;
}

/* Sentiment colors */
.sentiment-positive {
    color: #2ecc71;
    background-color: #d4edda;
    padding: 10px;
    border-radius: 5px;
    border-left: 5px solid #2ecc71;
}

.sentiment-negative {
    color: #e74c3c;
    background-color: #f8d7da;
    padding: 10px;
    border-radius: 5px;
    border-left: 5px solid #e74c3c;
}

.sentiment-neutral {
    color: #f39c12;
    background-color: #fff3cd;
    padding: 10px;
    border-radius: 5px;
    border-left: 5px solid #f39c12;
}

/* Algorithm info */
.algorithm-info {
    background-color: #e8f4f8;
    padding: 15px;
    border-radius: 10px;
    border-left: 5px solid #17a2b8;
    margin: 10px 0;
}
</style>
""", unsafe_allow_html=True)

# Initialize session state variables
def init_session_state():
    """Initialize all session state variables"""
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'Home'
    if 'analysis_history' not in st.session_state:
        st.session_state.analysis_history = []
    if 'algorithm_used' not in st.session_state:
        st.session_state.algorithm_used = 'TextBlob'
    if 'dark_theme' not in st.session_state:
        st.session_state.dark_theme = False

# Text preprocessing function
def preprocess_text(text):
    """
    Preprocess text for sentiment analysis
    - Lowercasing
    - Removing special characters
    - Tokenization
    - Stopword removal
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    agricultural_stopwords = {'seed', 'crop', 'fertilizer', 'pesticide', 'soil', 'water', 'harvest', 'plant', 'farm', 'organic', 'quality', 'fresh', 'price', 'delivery', 'packaging', 'service'}
    stop_words.update(agricultural_stopwords)
    
    filtered_tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    
    return ' '.join(filtered_tokens)

# Enhanced sentiment analysis using TextBlob
def analyze_sentiment(text):
    """
    Analyze sentiment using TextBlob
    Returns: sentiment label, confidence score, and detailed scores
    """
    # Preprocess text
    processed_text = preprocess_text(text)
    
    # Use TextBlob for sentiment analysis
    blob = TextBlob(processed_text)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    # Determine sentiment based on polarity
    if polarity > 0.1:
        sentiment = 'Positive'
        confidence = min(0.95, 0.5 + polarity)
    elif polarity < -0.1:
        sentiment = 'Negative'
        confidence = min(0.95, 0.5 + abs(polarity))
    else:
        sentiment = 'Neutral'
        confidence = 0.5 + (1 - subjectivity) * 0.3
        confidence = min(confidence, 0.70)
    
    return sentiment, confidence, {
        'polarity': polarity,
        'subjectivity': subjectivity,
        'processed_text': processed_text
    }

# Load data from uploaded file
def load_data(uploaded_file):
    """Load and process uploaded file"""
    try:
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
            if 'feedback' in df.columns:
                return df, ['feedback']
            elif df.shape[1] == 1:
                return df, [df.columns[0]]
            elif 'product' in df.columns and 'feedback' in df.columns:
                return df, ['product', 'feedback']
            else:
                st.error("CSV file must have a 'feedback' column or 'product' and 'feedback' columns")
                return None, []
        elif uploaded_file.name.endswith('.txt'):
            content = uploaded_file.read().decode('utf-8')
            lines = [line.strip() for line in content.split('\n') if line.strip()]
            df = pd.DataFrame({'feedback': lines})
            return df, ['feedback']
        else:
            st.error("Unsupported file format. Please upload CSV or TXT files.")
            return None, []
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")
        return None, []

# Display sentiment charts
def display_charts(sentiment_data):
    """Display sentiment distribution charts"""
    if not sentiment_data:
        return
    
    # Count sentiments
    sentiment_counts = Counter(sentiment_data)
    
    # Create subplots
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "bar"}]],
        subplot_titles=("Sentiment Distribution", "Sentiment Counts"),
        horizontal_spacing=0.1
    )
    
    # Pie chart
    colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#f39c12'}
    pie_colors = [colors.get(sentiment, '#95a5a6') for sentiment in sentiment_counts.keys()]
    
    fig.add_trace(
        go.Pie(
            labels=list(sentiment_counts.keys()),
            values=list(sentiment_counts.values()),
            name="Sentiment",
            marker_colors=pie_colors,
            hole=0.3
        ),
        row=1, col=1
    )
    
    # Bar chart
    fig.add_trace(
        go.Bar(
            x=list(sentiment_counts.keys()),
            y=list(sentiment_counts.values()),
            marker_color=[colors.get(sentiment, '#95a5a6') for sentiment in sentiment_counts.keys()],
            name="Count"
        ),
        row=1, col=2
    )
    
    fig.update_layout(
        title_text="Sentiment Analysis Dashboard",
        showlegend=True,
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)

# Extract keywords from feedback
def extract_keywords(feedback_list, sentiment_filter=None):
    """Extract most common keywords from feedback"""
    all_words = []
    agricultural_terms = ['seed', 'crop', 'fertilizer', 'pesticide', 'soil', 'water', 'harvest', 'plant', 'farm', 'organic', 'quality', 'fresh', 'price', 'delivery', 'packaging', 'service', 'product', 'customer', 'order', 'shipping']
    
    for feedback_data in feedback_list:
        if sentiment_filter and feedback_data['sentiment'] != sentiment_filter:
            continue
        
        text = feedback_data['feedback'].lower()
        words = re.findall(r'\b\w+\b', text)
        
        # Filter agricultural terms and common words
        filtered_words = [word for word in words if word in agricultural_terms or len(word) > 4]
        all_words.extend(filtered_words)
    
    return Counter(all_words).most_common(10)

# Bottom navigation component
def bottom_navigation():
    """Navigation component - removed"""
    # No bottom navigation - removed completely
    pass

# Display sentiment result with colors
def display_sentiment_result(sentiment, confidence, feedback, details=None):
    """Display sentiment analysis result with enhanced UI"""
    st.markdown("---")
    st.markdown("### 🎯 Analysis Result")
    
    # Sentiment display with colors
    sentiment_classes = {
        'Positive': 'sentiment-positive',
        'Negative': 'sentiment-negative', 
        'Neutral': 'sentiment-neutral'
    }
    
    sentiment_emojis = {
        'Positive': '🟢',
        'Negative': '🔴',
        'Neutral': '🟡'
    }
    
    css_class = sentiment_classes.get(sentiment, '')
    emoji = sentiment_emojis.get(sentiment, '')
    
    # Main result display
    st.markdown(f"""
    <div class="{css_class}">
        <h3>{emoji} {sentiment}</h3>
        <p><strong>Confidence:</strong> {confidence:.1%}</p>
        {f'<p><strong>Polarity:</strong> {details["polarity"]:.3f}</p>' if details else ''}
        {f'<p><strong>Subjectivity:</strong> {details["subjectivity"]:.3f}</p>' if details else ''}
    </div>
    """, unsafe_allow_html=True)
    
    # Feedback text
    with st.expander("📄 View Feedback Text", expanded=True):
        st.write(feedback)
    
    # Confidence meter
    st.markdown("### 📊 Confidence Level")
    confidence_percentage = confidence * 100
    st.progress(confidence, text=f"Confidence: {confidence_percentage:.1f}%")
    
    # Processed text (if available)
    if details and 'processed_text' in details:
        with st.expander("🔧 Processed Text", expanded=False):
            st.write(details['processed_text'])

# Home Page
def home_page():
    """Minimal home page"""
    # Main container for responsive design
    with st.container():
        # Center content
        st.markdown("""
        <div style="text-align: center; padding: 30px 20px;">
            <h1 style="font-size: 2.5em; margin-bottom: 10px;">🌱🤖</h1>
            <h1 style="font-size: 2em; margin-bottom: 15px;">AI-Powered Customer Feedback Analysis</h1>
            <h2 style="font-size: 1.2em; color: #666; margin-bottom: 30px;">for Agricultural Products</h2>
            <p style="font-size: 1.1em; color: #888; margin-bottom: 25px;">
                Transform customer feedback into actionable insights with advanced sentiment analysis
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Get Started button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("🚀 Get Started", type="primary", use_container_width=True):
                st.session_state.current_page = 'Analyze'
                st.rerun()
        
        # Quick stats (if available)
        if st.session_state.analysis_history:
            st.markdown("---")
            st.markdown("### 📊 Quick Overview")
            
            total_analyses = len(st.session_state.analysis_history)
            sentiment_counts = Counter(item['sentiment'] for item in st.session_state.analysis_history)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Analyses", total_analyses)
            with col2:
                st.metric("Positive", sentiment_counts.get('Positive', 0))
            with col3:
                st.metric("Negative", sentiment_counts.get('Negative', 0))
            with col4:
                st.metric("Neutral", sentiment_counts.get('Neutral', 0))

# Analyze Page
def analyze_page():
    """Enhanced analyze feedback page"""
    st.markdown("# 🔍 Analyze Customer Feedback")
    st.markdown("Enter your feedback or upload a file to analyze sentiment")
    
    st.markdown("---")
    
    # Responsive layout
    with st.container():
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("### 📄 Text Input")
            feedback_text = st.text_area(
                "Enter customer feedback:",
                placeholder="Type or paste customer feedback here...",
                height=150
            )
            
            if st.button("🔍 Analyze Text", type="primary", use_container_width=True):
                if feedback_text.strip():
                    with st.spinner("🔄 Analyzing sentiment..."):
                        sentiment, confidence, details = analyze_sentiment(feedback_text)
                        
                        # Store in history
                        analysis_result = {
                            'feedback': feedback_text,
                            'sentiment': sentiment,
                            'confidence': confidence,
                            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            'details': details
                        }
                        st.session_state.analysis_history.append(analysis_result)
                        
                        # Display results
                        display_sentiment_result(sentiment, confidence, feedback_text, details)
                else:
                    st.error("Please enter some feedback text")
        
        with col2:
            st.markdown("### 📁 File Upload")
            uploaded_file = st.file_uploader(
                "Upload CSV or TXT file:",
                type=['csv', 'txt'],
                help="Upload a file containing customer feedback"
            )
            
            if uploaded_file is not None:
                st.success(f"✅ File uploaded: {uploaded_file.name}")
                
                if st.button("📊 Analyze File", type="primary", use_container_width=True):
                    with st.spinner("🔄 Loading and analyzing file..."):
                        df, feedback_columns = load_data(uploaded_file)
                        
                        if df is not None:
                            results = []
                            sentiments = []
                            
                            # Progress bar for batch analysis
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            for i, row in df.iterrows():
                                feedback_text = row['feedback']
                                if pd.notna(feedback_text) and str(feedback_text).strip():
                                    sentiment, confidence, details = analyze_sentiment(str(feedback_text))
                                    
                                    # Create result with all columns
                                    result = {
                                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                        'sentiment': sentiment,
                                        'confidence': confidence,
                                        'details': details,
                                        'feedback': str(feedback_text)
                                    }
                                    
                                    # Add product column if it exists
                                    if 'product' in row and pd.notna(row['product']):
                                        result['product'] = str(row['product'])
                                    
                                    # Add any other columns from original dataframe
                                    for col in df.columns:
                                        if col not in ['feedback', 'product'] and pd.notna(row[col]):
                                            result[col] = str(row[col])
                                    
                                    results.append(result)
                                    sentiments.append(sentiment)
                                    
                                # Update progress
                                progress = (i + 1) / len(df)
                                progress_bar.progress(progress)
                                status_text.text(f"Analyzing... {i+1}/{len(df)}")
                            
                            # Add to history
                            st.session_state.analysis_history.extend(results)
                            
                            st.success(f"✅ Analyzed {len(results)} feedback entries!")
                            
                            # Display charts
                            st.markdown("### 📊 Sentiment Distribution")
                            display_charts(sentiments)
                            
                            # Display sample results
                            st.markdown("### 📋 Sample Results")
                            sample_df = pd.DataFrame(results[:5])
                            st.dataframe(sample_df, use_container_width=True)

# History Page
def history_page():
    """Enhanced history page"""
    st.markdown("# 📚 Analysis History")
    st.markdown("View and search through all previous sentiment analyses")
    
    st.markdown("---")
    
    if not st.session_state.analysis_history:
        st.info("📝 No analysis history available. Go to 'Analyze' to get started!")
        return
    
    # Search and filter options
    with st.container():
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            search_term = st.text_input("🔍 Search feedback:", placeholder="Enter keywords...")
        
        with col2:
            sentiment_filter = st.selectbox(
                "Filter by sentiment:",
                ["All", "Positive", "Negative", "Neutral"]
            )
        
        with col3:
            sort_by = st.selectbox(
                "Sort by:",
                ["Latest First", "Oldest First", "Highest Confidence", "Lowest Confidence"]
            )
    
    # Filter and sort data
    filtered_history = st.session_state.analysis_history.copy()
    
    # Apply search filter
    if search_term:
        filtered_history = [
            item for item in filtered_history 
            if search_term.lower() in item['feedback'].lower()
        ]
    
    # Apply sentiment filter
    if sentiment_filter != "All":
        filtered_history = [
            item for item in filtered_history 
            if item['sentiment'] == sentiment_filter
        ]
    
    # Apply sorting
    if sort_by == "Latest First":
        filtered_history.sort(key=lambda x: x['timestamp'], reverse=True)
    elif sort_by == "Oldest First":
        filtered_history.sort(key=lambda x: x['timestamp'])
    elif sort_by == "Highest Confidence":
        filtered_history.sort(key=lambda x: x['confidence'], reverse=True)
    elif sort_by == "Lowest Confidence":
        filtered_history.sort(key=lambda x: x['confidence'])
    
    # Display results
    st.markdown(f"### 📊 Results ({len(filtered_history)} entries)")
    
    if filtered_history:
        # Create DataFrame for display
        df = pd.DataFrame(filtered_history)
        
        # Add sentiment colors
        def color_sentiment(val):
            if val == 'Positive':
                return 'background-color: #d4edda; color: #155724'
            elif val == 'Negative':
                return 'background-color: #f8d7da; color: #721c24'
            else:
                return 'background-color: #fff3cd; color: #856404'
        
        # Display styled dataframe
        styled_df = df.style.applymap(color_sentiment, subset=['sentiment'])
        st.dataframe(styled_df, use_container_width=True)
        
        # Download option
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download History as CSV",
            data=csv,
            file_name=f"sentiment_analysis_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.warning("⚠️ No results match your filters. Try adjusting your search criteria.")

# Insights Page
def insights_page():
    """Enhanced insights page"""
    st.markdown("# 💡 Insights & Analytics")
    st.markdown("Discover trends and patterns in customer feedback")
    
    st.markdown("---")
    
    if not st.session_state.analysis_history:
        st.info("📊 No data available for insights. Perform some analyses first!")
        return
    
    # Overall statistics
    st.markdown("### 📈 Overall Statistics")
    
    total_analyses = len(st.session_state.analysis_history)
    sentiment_counts = Counter(item['sentiment'] for item in st.session_state.analysis_history)
    
    # Responsive metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Feedback", total_analyses)
    
    with col2:
        positive_count = sentiment_counts.get('Positive', 0)
        st.metric("Positive", positive_count, f"{positive_count/total_analyses:.1%}")
    
    with col3:
        negative_count = sentiment_counts.get('Negative', 0)
        st.metric("Negative", negative_count, f"{negative_count/total_analyses:.1%}")
    
    with col4:
        neutral_count = sentiment_counts.get('Neutral', 0)
        st.metric("Neutral", neutral_count, f"{neutral_count/total_analyses:.1%}")
    
    st.markdown("---")
    
    # Keywords analysis
    st.markdown("### 🔍 Most Mentioned Keywords")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🟢 Positive Feedback Keywords")
        positive_keywords = extract_keywords(st.session_state.analysis_history, 'Positive')
        if positive_keywords:
            pos_df = pd.DataFrame(positive_keywords, columns=['Keyword', 'Count'])
            st.bar_chart(pos_df.set_index('Keyword'))
        else:
            st.info("No positive feedback keywords found")
    
    with col2:
        st.markdown("#### 🔴 Negative Feedback Keywords")
        negative_keywords = extract_keywords(st.session_state.analysis_history, 'Negative')
        if negative_keywords:
            neg_df = pd.DataFrame(negative_keywords, columns=['Keyword', 'Count'])
            st.bar_chart(neg_df.set_index('Keyword'))
        else:
            st.info("No negative feedback keywords found")

# About Page
def about_page():
    """Comprehensive about page"""
    st.markdown("# ℹ️ About AgriFeedback AI")
    
    # About section
    with st.container():
        st.markdown("### 🌱 About the Application")
        st.markdown("""
        Welcome to our advanced **Sentiment Analysis** platform designed specifically for the **agricultural industry**. 
        This tool helps farmers, suppliers, and agricultural businesses understand customer feedback through 
        cutting-edge Natural Language Processing (NLP) technology.
        """)
    
    st.markdown("---")
    
    # Key Features
    with st.container():
        st.markdown("### 🎯 Key Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            - **📊 Real-time sentiment analysis** of customer feedback
            - **📁 Multi-format support** (text input, CSV, TXT files)
            - **📈 Interactive visualizations** with charts and graphs
            - **📚 Historical tracking** of all analyses
            """)
        
        with col2:
            st.markdown("""
            - **💡 Insight generation** for business decisions
            - **🔍 Keyword extraction** for trend identification
            - **📱 Responsive design** for all devices
            - **🎨 Modern UI** with intuitive navigation
            """)
    
    st.markdown("---")
    
    # Algorithm Information
    with st.container():
        st.markdown("### 🔬 Algorithm Information")
        
        st.markdown(f"""
        <div class="algorithm-info">
            <h4>Model Used: {st.session_state.algorithm_used} Sentiment Analysis</h4>
            <p><strong>How it works:</strong></p>
            <ul>
                <li><strong>Text Preprocessing:</strong> Text is cleaned, tokenized, and stopwords are removed</li>
                <li><strong>Polarity Analysis:</strong> {st.session_state.algorithm_used} analyzes text polarity (-1 to +1)</li>
                <li><strong>Classification:</strong>
                    <br>• Positive: polarity > 0.1
                    <br>• Negative: polarity < -0.1
                    <br>• Neutral: -0.1 ≤ polarity ≤ 0.1
                </li>
                <li><strong>Confidence Score:</strong> Calculated based on polarity strength and subjectivity</li>
            </ul>
            <p><strong>Agricultural Focus:</strong> Optimized for farming and agricultural product feedback</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Statistics
    if st.session_state.analysis_history:
        with st.container():
            st.markdown("### 📊 Current Statistics")
            
            total_analyses = len(st.session_state.analysis_history)
            sentiment_counts = Counter(item['sentiment'] for item in st.session_state.analysis_history)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Analyses", total_analyses)
            with col2:
                st.metric("Positive", sentiment_counts.get('Positive', 0))
            with col3:
                st.metric("Negative", sentiment_counts.get('Negative', 0))
            with col4:
                st.metric("Neutral", sentiment_counts.get('Neutral', 0))
    
    st.markdown("---")
    
  

# Main application
def main():
    """Main application function"""
    # Initialize session state
    init_session_state()
    
    # Sidebar navigation
    st.sidebar.markdown("## 🧭 Navigation")
    
    if st.sidebar.button("🏠 Home", key="nav_home_sidebar", use_container_width=True):
        st.session_state.current_page = 'Home'
        st.rerun()
    
    if st.sidebar.button("🔍 Analyze", key="nav_analyze_sidebar", use_container_width=True):
        st.session_state.current_page = 'Analyze'
        st.rerun()
    
    if st.sidebar.button("📊 History", key="nav_history_sidebar", use_container_width=True):
        st.session_state.current_page = 'History'
        st.rerun()
    
    if st.sidebar.button("💡 Insights", key="nav_insights_sidebar", use_container_width=True):
        st.session_state.current_page = 'Insights'
        st.rerun()
    
    if st.sidebar.button("ℹ️ About", key="nav_about_sidebar", use_container_width=True):
        st.session_state.current_page = 'About'
        st.rerun()
    
    st.sidebar.markdown("---")
    
    # Display current page
    if st.session_state.current_page == 'Home':
        home_page()
    elif st.session_state.current_page == 'Analyze':
        analyze_page()
    elif st.session_state.current_page == 'History':
        history_page()
    elif st.session_state.current_page == 'Insights':
        insights_page()
    elif st.session_state.current_page == 'About':
        about_page()

if __name__ == "__main__":
    main()
