# 🌱🤖 AI-Powered Customer Feedback Analysis for Agricultural Products

A modern, interactive Streamlit web application that uses Natural Language Processing (NLP) to analyze customer sentiment for agricultural products. This tool helps farmers, suppliers, and agricultural businesses understand customer feedback through cutting-edge sentiment analysis technology.

## 🚀 Features

### Core Functionality
- **Real-time Sentiment Analysis**: Analyze customer feedback instantly with confidence scores
- **Multi-format Support**: Accept text input, CSV files, and TXT files
- **Interactive Visualizations**: Beautiful pie charts and bar charts for sentiment distribution
- **Historical Tracking**: Complete analysis history with search and filter capabilities
- **Insight Generation**: Automated business recommendations based on sentiment patterns
- **Keyword Extraction**: Identify trending topics and common themes in feedback

### User Interface
- **Modern Design**: Clean, intuitive interface with agriculture-themed emojis and icons
- **Dark/Light Theme**: Toggle between light and dark themes for comfortable viewing
- **Responsive Layout**: Wide layout optimized for desktop and tablet viewing
- **Loading States**: Professional loading spinners and progress indicators
- **Color-coded Results**: Green for positive, red for negative, yellow for neutral sentiments

## 📋 Pages

### 1. Home 🏠
- Project overview and description
- Quick statistics dashboard
- Easy navigation to main features
- Get Started button for quick access

### 2. Analyze Feedback 📝
- **Text Input**: Direct text entry for individual feedback analysis
- **File Upload**: Bulk analysis with CSV/TXT file support
- **Real-time Results**: Immediate sentiment classification with confidence scores
- **Visual Feedback**: Color-coded sentiment display with confidence meters

### 3. History 📚
- Complete analysis history table
- **Search Functionality**: Find specific feedback entries
- **Filter Options**: Filter by sentiment type
- **Sorting Options**: Sort by date, confidence, or sentiment
- **Export Feature**: Download history as CSV

### 4. Insights 💡
- **Overall Statistics**: Comprehensive sentiment overview
- **Keyword Analysis**: Most mentioned terms in positive/negative feedback
- **Common Complaints**: Identified patterns in negative feedback
- **Common Praises**: Frequently mentioned positive aspects
- **Business Recommendations**: AI-generated actionable insights

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone or Download** the project files to your local machine

2. **Navigate to the project directory**:
   ```bash
   cd "d:/Mini Project/CascadeProjects/windsurf-project"
   ```

3. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```
   
   - **Windows**: `venv\Scripts\activate`
   - **Mac/Linux**: `source venv/bin/activate`

4. **Install the required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

5. **Run the Streamlit application**:
   ```bash
   streamlit run app.py
   ```

6. **Open your web browser** and navigate to the URL provided (usually `http://localhost:8501`)

## 📊 Usage Guide

### Analyzing Single Feedback
1. Navigate to **"Analyze Feedback"** page
2. Enter customer feedback in the text area
3. Click **"Analyze Text"** button
4. View results with sentiment classification and confidence score

### Bulk Analysis with Files
1. Prepare a CSV file with feedback data (column name: 'feedback') or a TXT file
2. Navigate to **"Analyze Feedback"** page
3. Upload your file using the file uploader
4. Click **"Analyze File"** button
5. View comprehensive results with visualizations

### Viewing History
1. Go to **"History"** page
2. Use search bar to find specific feedback
3. Filter by sentiment type if needed
4. Sort results using dropdown options
5. Download history for external analysis

### Getting Insights
1. Navigate to **"Insights"** page
2. Review overall statistics
3. Examine keyword frequency charts
4. Read business recommendations
5. Use insights for decision-making

## 🎯 Sentiment Analysis Logic

The application uses a rule-based sentiment analysis approach with the following features:

### Sentiment Classification
- **Positive**: Words like 'good', 'excellent', 'amazing', 'great', 'quality', 'fresh'
- **Negative**: Words like 'bad', 'terrible', 'awful', 'poor', 'disappointed', 'rotten'
- **Neutral**: Balanced or unclear sentiment

### Confidence Scoring
- **Base confidence**: 60% for clear sentiments
- **Adjustment**: ±10% per sentiment word difference
- **Maximum confidence**: 95%
- **Neutral feedback**: 50-70% based on text length

### Agricultural Focus
The system is optimized for agricultural terminology and includes common farming-related keywords in its analysis.

## 🔧 Technical Architecture

### Frontend
- **Streamlit**: Web framework for Python
- **Plotly**: Interactive charts and visualizations
- **HTML/CSS**: Custom styling and theming

### Backend
- **Python 3.8+**: Core programming language
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Regex**: Text processing and pattern matching

### Data Processing
- **Session State**: In-memory data storage
- **File Handling**: CSV and TXT file processing
- **Text Analysis**: Keyword extraction and frequency analysis

## 📁 Project Structure

```
windsurf-project/
├── app.py              # Main Streamlit application
├── requirements.txt     # Python dependencies
├── README.md          # Project documentation
└── venv/              # Virtual environment (if created)
```

## 🎨 Customization Options

### Adding New Sentiment Words
Edit the `analyze_sentiment()` function in `app.py`:
```python
positive_words = ['good', 'excellent', ...]  # Add your words here
negative_words = ['bad', 'terrible', ...]    # Add your words here
```

### Modifying Agricultural Keywords
Update the `agricultural_terms` list in the `extract_keywords()` function to include industry-specific terms.

### Custom Styling
Modify the CSS in the `apply_theme()` function to change colors, fonts, and layout.

## 🐛 Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Ensure all dependencies are installed with `pip install -r requirements.txt`
2. **File Upload Issues**: Check that CSV files have a 'feedback' column or single column format
3. **Port Already in Use**: Change Streamlit port with `streamlit run app.py --server.port 8502`
4. **Slow Performance**: For large files, consider processing in smaller batches

### Performance Tips
- Limit file uploads to 1000 feedback entries for optimal performance
- Use specific search terms in the History page for faster filtering
- Clear browser cache if UI elements don't display correctly

## 🚀 Future Enhancements

### Planned Features
- **Machine Learning Integration**: Replace rule-based system with trained ML models
- **Multi-language Support**: Add support for different languages
- **Real-time Collaboration**: Multiple users analyzing feedback simultaneously
- **Advanced Analytics**: Time-series analysis and trend prediction
- **Integration APIs**: Connect with CRM systems and databases

### Potential Improvements
- **Voice Input**: Speech-to-text for feedback entry
- **Mobile App**: Native mobile application
- **Export Options**: Additional formats (PDF, Excel)
- **Custom Reports**: Automated report generation

## 📞 Support

For issues, questions, or feature requests:
1. Check the troubleshooting section above
2. Review the code comments in `app.py`
3. Test with the sample data provided
4. Ensure all dependencies are correctly installed

## 📄 License

This project is open-source and available under the MIT License.

---

**🌱 Happy Analyzing! Transform your agricultural customer feedback into actionable insights with AI-powered sentiment analysis! 🤖**
