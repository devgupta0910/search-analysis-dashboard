# 🔍 Sparky vs Prod Search Analysis Dashboard

A comprehensive Streamlit dashboard for analyzing search evaluation data comparing Prod vs Sparky systems.

## Features

- **Data Summary**: Overview of NDCG calculations, intent/issue bucket distributions
- **Intent Analysis**: Win/loss analysis by intent type with differential attribution
- **Issue Analysis**: Breakdown of issues causing each system to lose
- **Tail Rescue Analysis**: How each system performs across NDCG bands
- **Routing Recommendations**: Data-driven recommendations for query routing
- **Q&A with Claude**: AI-powered analysis using Anthropic's Claude API

## 🚀 Quick Start (Local)

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/search-analysis-dashboard.git
   cd search-analysis-dashboard
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Place your CSV files** in `~/Downloads/`:
   - `search_eval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv` (Prod)
   - `sparkyeval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv` (Sparky)

4. **Run the dashboard**:
   ```bash
   streamlit run app.py
   ```

## ☁️ Streamlit Cloud Deployment

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repository and `app.py`
5. Click Deploy!

**Note**: Since CSV files are too large for GitHub, users will upload them via the sidebar when accessing the cloud version.

### Setting up Secrets (for Claude API)

In Streamlit Cloud, go to your app's settings and add secrets:

```toml
ANTHROPIC_API_KEY = "your-api-key-here"
```

## 📊 Required Data Format

Both CSV files should have these columns:
- `query` - Search query
- `ndcg` - NDCG score
- `issue_bucket` - Issue classification
- `intent_buckets` - Intent classification
- `Relevance` - Rating (Bad/Embarrassing/Okay/Good/Excellent)

## 🔑 API Keys

For the Q&A with Claude feature, you need an Anthropic API key:
1. Get one at [console.anthropic.com](https://console.anthropic.com)
2. Set it as environment variable: `export ANTHROPIC_API_KEY=your-key`
3. Or enter it in the dashboard when prompted

## License

Internal use only.
