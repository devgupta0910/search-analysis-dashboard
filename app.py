import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path
import os
import io
from anthropic import Anthropic
import json
import hashlib
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Prod vs Sparky Search Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .win-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        margin: 0.5rem 0;
    }
    .lose-card {
        background: linear-gradient(135deg, #eb3349 0%, #f45c43 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        margin: 0.5rem 0;
    }
    .neutral-card {
        background: linear-gradient(135deg, #bdc3c7 0%, #95a5a6 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to parse intent buckets - KEEP ORIGINAL VALUES FROM CSV
def parse_intent_buckets(x):
    """Parse intent_buckets field, keeping original values from CSV classifier"""
    if pd.isna(x):
        return None  # Keep as None, don't create artificial category
    if isinstance(x, str):
        try:
            import ast
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                # Return first item only to match classifier output
                # or return as comma-joined if multiple intents
                return parsed[0] if len(parsed) == 1 else ', '.join(parsed)
        except:
            pass
    return str(x) if x else None

# ============================================================================
# NAVIGATION + DATA LOADING
# ============================================================================

# Sidebar navigation (always available)
st.sidebar.title("📊 Navigation")
sections = [
    "Welcome",
    "Data Summary",
    "Intent Buckets Analysis",
    "Issue Bucket Winners & Losers",
    "Tail Rescue Analysis",
    "Executive Summary",
    "Q&A with Claude",
]
selected_section = st.sidebar.radio("Select Section", sections, index=0)

# Default local file locations (useful for local development)
default_prod_path = Path.home() / "Downloads" / "search_eval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv"
default_sparky_path = Path.home() / "Downloads" / "sparkyeval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv"

# Initialize session state for uploaded data
if 'prod_df' not in st.session_state:
    st.session_state.prod_df = None
if 'sparky_df' not in st.session_state:
    st.session_state.sparky_df = None

if "data_source_mode" not in st.session_state:
    st.session_state.data_source_mode = "Upload CSVs"
if "prod_path_str" not in st.session_state:
    st.session_state.prod_path_str = str(default_prod_path)
if "sparky_path_str" not in st.session_state:
    st.session_state.sparky_path_str = str(default_sparky_path)


@st.cache_data(show_spinner="Loading CSV…")
def _read_csv_bytes(data: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(data))


@st.cache_data(show_spinner="Loading CSV…")
def _read_csv_path(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

st.sidebar.markdown("## 📁 Data")
st.sidebar.caption("Choose how to provide the two CSVs to compare.")

data_loaded = False
prod_df = None
sparky_df = None

# If already loaded in this session, prefer that (avoids re-uploading / re-reading)
if st.session_state.prod_df is not None and st.session_state.sparky_df is not None:
    prod_df = st.session_state.prod_df
    sparky_df = st.session_state.sparky_df
    data_loaded = True
    st.sidebar.success(f"✅ **Data already loaded** ({len(prod_df):,} Prod rows, {len(sparky_df):,} Sparky rows)\n\n*Data persists across page refreshes. Use 'Clear data' below to reload.*")
    
    if st.sidebar.button("🗑️ Clear data", help="Clear loaded data to upload new files"):
        st.session_state.prod_df = None
        st.session_state.sparky_df = None
        st.rerun()

# Data source selection (Upload always works; local paths only work when running on a machine that has the files)
mode_options = ["Upload CSVs", "Select local files"]
default_mode_index = mode_options.index(st.session_state.data_source_mode) if st.session_state.data_source_mode in mode_options else 0
data_source_mode = st.sidebar.radio(
    "Data source",
    mode_options,
    index=default_mode_index,
    key="data_source_mode",
    help="Upload works everywhere. Local file selection only works if the files exist on the machine running Streamlit."
)

if data_source_mode == "Upload CSVs":
    if data_loaded:
        st.sidebar.info("💡 **Data is already loaded.** You can upload new files to replace the current data, or use 'Clear data' above.")
    else:
        st.sidebar.info("Upload your CSV files to get started. Files persist in this session (no need to re-upload on refresh).")

    prod_file = st.sidebar.file_uploader(
        "Prod CSV",
        type=["csv"],
        key="prod_upload",
        help="Example: search_eval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv",
    )
    sparky_file = st.sidebar.file_uploader(
        "Sparky CSV",
        type=["csv"],
        key="sparky_upload",
        help="Example: sparkyeval__data_with_issue_bucket__cqc__intent_classification__ndcg.csv",
    )

    if prod_file is not None and sparky_file is not None:
        try:
            prod_df = _read_csv_bytes(prod_file.getvalue())
            sparky_df = _read_csv_bytes(sparky_file.getvalue())
            st.session_state.prod_df = prod_df
            st.session_state.sparky_df = sparky_df
            data_loaded = True
            st.sidebar.success("✅ Data loaded")
        except Exception as e:
            st.sidebar.error(f"Error loading uploaded data: {e}")

else:
    if data_loaded:
        st.sidebar.info("💡 **Data is already loaded.** You can select new files to replace the current data, or use 'Clear data' above.")
    else:
        st.sidebar.info("Choose local file paths (works when running Streamlit locally / on a server with access to the files).")

    # Convenience: quick-pick from ~/Downloads if present
    downloads_dir = Path.home() / "Downloads"
    downloads_csvs: list[str] = []
    try:
        if downloads_dir.exists():
            downloads_csvs = [str(p) for p in sorted(downloads_dir.glob("*.csv"))]
    except Exception:
        downloads_csvs = []

    if downloads_csvs:
        st.sidebar.caption("Quick pick from `~/Downloads`")
        prod_pick = st.sidebar.selectbox(
            "Prod (from Downloads)",
            options=["(use path input)"] + downloads_csvs,
            index=0,
            key="prod_downloads_pick",
        )
        sparky_pick = st.sidebar.selectbox(
            "Sparky (from Downloads)",
            options=["(use path input)"] + downloads_csvs,
            index=0,
            key="sparky_downloads_pick",
        )
        picked_any = False
        if prod_pick != "(use path input)" and prod_pick != st.session_state.prod_path_str:
            st.session_state.prod_path_str = prod_pick
            picked_any = True
        if sparky_pick != "(use path input)" and sparky_pick != st.session_state.sparky_path_str:
            st.session_state.sparky_path_str = sparky_pick
            picked_any = True
        if picked_any:
            st.rerun()

    st.sidebar.text_input(
        "Prod CSV path",
        value=st.session_state.prod_path_str,
        key="prod_path_str",
    )
    st.sidebar.text_input(
        "Sparky CSV path",
        value=st.session_state.sparky_path_str,
        key="sparky_path_str",
    )

    prod_path = Path(st.session_state.prod_path_str).expanduser()
    sparky_path = Path(st.session_state.sparky_path_str).expanduser()

    cols = st.sidebar.columns(2)
    with cols[0]:
        use_defaults = st.button("Use defaults", use_container_width=True)
    with cols[1]:
        load_local = st.button("Load files", type="primary", use_container_width=True)

    if use_defaults:
        st.session_state.prod_path_str = str(default_prod_path)
        st.session_state.sparky_path_str = str(default_sparky_path)
        st.rerun()

    if load_local:
        if not prod_path.exists():
            st.sidebar.error(f"Prod file not found: {prod_path}")
        if not sparky_path.exists():
            st.sidebar.error(f"Sparky file not found: {sparky_path}")
        if prod_path.exists() and sparky_path.exists():
            try:
                prod_df = _read_csv_path(str(prod_path))
                sparky_df = _read_csv_path(str(sparky_path))
                st.session_state.prod_df = prod_df
                st.session_state.sparky_df = sparky_df
                data_loaded = True
                st.sidebar.success("✅ Data loaded")
            except Exception as e:
                st.sidebar.error(f"Error loading local data: {e}")

# Welcome screen is available even without data; analysis sections require data.
if not data_loaded:
    if selected_section == "Welcome":
        st.markdown('<div class="main-header">🔎 Search File Comparison Dashboard</div>', unsafe_allow_html=True)
        st.markdown(
            """
This app helps you **compare two search-eval CSV exports** (for example: a *baseline/prod* run vs a *candidate* run) and understand performance differences.

### What you can do here
- **High-level trends**: overall NDCG deltas, distributions, and where changes concentrate
- **Bucket deep dives**: slice by **intent buckets** and **issue buckets**
- **Query-level investigation**: drill into specific queries inside any bucket, export lists, and inspect tails

### Get started
Use the **Data** panel in the sidebar to either:
- **Upload CSVs** (works locally and on Streamlit Cloud), or
- **Select local files** (only works if the Streamlit server can access those paths)

Once both files are loaded, pick a section in the sidebar to begin the analysis.
            """
        )
        st.stop()

    st.warning("👈 Please load both CSV files from the sidebar (Upload CSVs or Select local files) to continue.")
    st.stop()

# If data is loaded but the user is on Welcome, avoid running heavy analysis computations.
if selected_section == "Welcome":
    st.markdown('<div class="main-header">🔎 Search File Comparison Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        """
This app helps you **compare two search-eval CSV exports** and understand performance differences.

### What you can do here
- **High-level trends**: overall deltas, distributions, and where changes concentrate
- **Bucket deep dives**: slice by **intent buckets** and **issue buckets**
- **Query-level investigation**: drill into specific queries inside any bucket and export results
        """
    )
    st.markdown("### Current data")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Prod rows", f"{len(prod_df):,}")
    with c2:
        st.metric("Sparky rows", f"{len(sparky_df):,}")
    with c3:
        st.metric("Prod queries", f"{prod_df['query'].nunique():,}")
    with c4:
        st.metric("Sparky queries", f"{sparky_df['query'].nunique():,}")
    st.info("Pick a section in the sidebar to begin.")
    st.stop()

# ============================================================================
# CANONICAL NDCG CALCULATION PROCEDURE
# ============================================================================
# 1. Group by query → Take first row per query
# 2. Drop null NDCG queries  
# 3. Compute macro-average over queries (each query counts equally)
# 4. NO weighting by row counts, traffic, or impressions
# 5. NO row-level means
# ============================================================================

# STEP 1: Group by query, take first row (deduplication)
prod_query_level = prod_df.groupby('query').first().reset_index()
sparky_query_level = sparky_df.groupby('query').first().reset_index()

# Store original row counts for reference
prod_original_rows = len(prod_df)
sparky_original_rows = len(sparky_df)
prod_unique_queries = len(prod_query_level)
sparky_unique_queries = len(sparky_query_level)

# Prepare query-level data for merging
prod_df_clean = prod_query_level[['query', 'ndcg', 'issue_bucket', 'intent_buckets']].copy()
prod_df_clean.columns = ['query', 'ndcg_prod', 'issue_bucket_prod', 'intent_buckets_prod']

sparky_df_clean = sparky_query_level[['query', 'ndcg', 'issue_bucket', 'intent_buckets']].copy()
sparky_df_clean.columns = ['query', 'ndcg_sparky', 'issue_bucket_sparky', 'intent_buckets_sparky']

# Merge on query (inner join for intersection)
merged_df = pd.merge(
    prod_df_clean,
    sparky_df_clean,
    on='query',
    how='outer',
    suffixes=('_prod', '_sparky')
)

# Calculate deltas
merged_df['ndcg_delta'] = merged_df['ndcg_sparky'] - merged_df['ndcg_prod']
merged_df['ndcg_delta_pct'] = ((merged_df['ndcg_sparky'] - merged_df['ndcg_prod']) / merged_df['ndcg_prod'] * 100)
merged_df['ndcg_delta_pct'] = merged_df['ndcg_delta_pct'].replace([np.inf, -np.inf], np.nan).fillna(0)

# Clean issue buckets and intent buckets - USE ORIGINAL VALUES FROM CSV (no artificial categories)
# Use prod value if available, otherwise sparky value. Keep None if both are missing.
merged_df['issue_bucket_clean'] = merged_df['issue_bucket_prod'].fillna(merged_df['issue_bucket_sparky'])
merged_df['intent_buckets_clean'] = merged_df['intent_buckets_prod'].apply(parse_intent_buckets)
# Fill from sparky if prod is None
mask_intent_none = merged_df['intent_buckets_clean'].isna()
merged_df.loc[mask_intent_none, 'intent_buckets_clean'] = merged_df.loc[mask_intent_none, 'intent_buckets_sparky'].apply(parse_intent_buckets)

# STEP 2 & 3: Filter to queries with valid NDCG in BOTH (clean intersection for fair comparison)
merged_df_clean = merged_df[merged_df['ndcg_prod'].notna() & merged_df['ndcg_sparky'].notna()].copy()

# Store canonical metrics for display
canonical_prod_ndcg = merged_df_clean['ndcg_prod'].mean()  # Macro-average
canonical_sparky_ndcg = merged_df_clean['ndcg_sparky'].mean()  # Macro-average
canonical_lift = canonical_sparky_ndcg - canonical_prod_ndcg
canonical_macro_delta = merged_df_clean['ndcg_delta'].mean()  # Avg of per-query deltas
canonical_query_count = len(merged_df_clean)

# Main header
st.markdown('<div class="main-header">🔍 Prod vs Sparky Search Performance Dashboard</div>', unsafe_allow_html=True)

# Initialize session state for interactive elements
if 'kpi_detail' not in st.session_state:
    st.session_state.kpi_detail = None

# KPI Cards at top - Using CANONICAL macro-average calculations
prod_mean = canonical_prod_ndcg
sparky_mean = canonical_sparky_ndcg
lift = canonical_lift
lift_pct = (lift / prod_mean * 100) if prod_mean > 0 else 0
improved = (merged_df_clean['ndcg_delta'] > 0).sum()
improved_pct = (improved / canonical_query_count * 100) if canonical_query_count > 0 else 0
regressed = (merged_df_clean['ndcg_delta'] < 0).sum()
regressed_pct = (regressed / canonical_query_count * 100) if canonical_query_count > 0 else 0
unchanged = (merged_df_clean['ndcg_delta'] == 0).sum()

st.caption(f"💡 **Canonical Method**: {canonical_query_count:,} unique queries | Grouped by query → First row → Null removed → Macro-average")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    if st.button(f"📊 Prod NDCG\n**{prod_mean:.4f}**", key="kpi_prod", use_container_width=True):
        st.session_state.kpi_detail = 'prod'
with col2:
    if st.button(f"⚡ Sparky NDCG\n**{sparky_mean:.4f}**", key="kpi_sparky", use_container_width=True):
        st.session_state.kpi_detail = 'sparky'
with col3:
    color = "🟢" if lift > 0 else "🔴"
    if st.button(f"{color} Lift\n**{lift:+.4f}** ({lift_pct:+.1f}%)", key="kpi_lift", use_container_width=True):
        st.session_state.kpi_detail = 'lift'
with col4:
    if st.button(f"✅ Improved\n**{improved_pct:.1f}%** ({improved:,})", key="kpi_improved", use_container_width=True):
        st.session_state.kpi_detail = 'improved'
with col5:
    if st.button(f"❌ Regressed\n**{regressed_pct:.1f}%** ({regressed:,})", key="kpi_regressed", use_container_width=True):
        st.session_state.kpi_detail = 'regressed'

# Show KPI details based on click
if st.session_state.kpi_detail:
    with st.container():
        st.markdown("---")
        if st.session_state.kpi_detail == 'prod':
            st.markdown("### 📊 Prod NDCG Details")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Mean", f"{prod_mean:.4f}")
                st.metric("Median", f"{merged_df_clean['ndcg_prod'].median():.4f}")
            with col_b:
                st.metric("Min", f"{merged_df_clean['ndcg_prod'].min():.4f}")
                st.metric("Max", f"{merged_df_clean['ndcg_prod'].max():.4f}")
            with col_c:
                st.metric("Std Dev", f"{merged_df_clean['ndcg_prod'].std():.4f}")
                st.metric("Total Queries", f"{len(merged_df_clean):,}")
            
            # Distribution histogram
            fig = px.histogram(merged_df_clean, x='ndcg_prod', nbins=50, title="Prod NDCG Distribution")
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
        elif st.session_state.kpi_detail == 'sparky':
            st.markdown("### ⚡ Sparky NDCG Details")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Mean", f"{sparky_mean:.4f}")
                st.metric("Median", f"{merged_df_clean['ndcg_sparky'].median():.4f}")
            with col_b:
                st.metric("Min", f"{merged_df_clean['ndcg_sparky'].min():.4f}")
                st.metric("Max", f"{merged_df_clean['ndcg_sparky'].max():.4f}")
            with col_c:
                st.metric("Std Dev", f"{merged_df_clean['ndcg_sparky'].std():.4f}")
                st.metric("Total Queries", f"{len(merged_df_clean):,}")
            
            # Distribution histogram
            fig = px.histogram(merged_df_clean, x='ndcg_sparky', nbins=50, title="Sparky NDCG Distribution")
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
        elif st.session_state.kpi_detail == 'lift':
            st.markdown("### 🔄 Lift Analysis (Sparky - Prod)")
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric("Average Lift", f"{lift:+.4f}")
                st.metric("Lift %", f"{lift_pct:+.2f}%")
            with col_b:
                st.metric("Max Improvement", f"{merged_df_clean['ndcg_delta'].max():+.4f}")
                st.metric("Max Regression", f"{merged_df_clean['ndcg_delta'].min():+.4f}")
            with col_c:
                st.metric("Median Lift", f"{merged_df_clean['ndcg_delta'].median():+.4f}")
                st.metric("Std Dev", f"{merged_df_clean['ndcg_delta'].std():.4f}")
            
            # Distribution histogram
            fig = px.histogram(merged_df_clean, x='ndcg_delta', nbins=50, title="Lift Distribution (Sparky - Prod)")
            fig.add_vline(x=0, line_dash="dash", line_color="red")
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
        elif st.session_state.kpi_detail == 'improved':
            st.markdown("### ✅ Improved Queries Details")
            improved_df = merged_df_clean[merged_df_clean['ndcg_delta'] > 0].sort_values('ndcg_delta', ascending=False)
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Total Improved", f"{len(improved_df):,}")
                st.metric("Avg Improvement", f"{improved_df['ndcg_delta'].mean():+.4f}")
            with col_b:
                st.metric("Max Improvement", f"{improved_df['ndcg_delta'].max():+.4f}")
                st.metric("% of Total", f"{len(improved_df)/len(merged_df_clean)*100:.1f}%")
            
            st.markdown("**Top 10 Most Improved Queries:**")
            top_improved = improved_df.head(10)[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']]
            st.dataframe(top_improved, use_container_width=True, hide_index=True)
            
            # Download all improved
            csv_improved = improved_df[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].to_csv(index=False)
            st.download_button("📥 Download All Improved Queries", csv_improved, "improved_queries.csv", "text/csv")
            
        elif st.session_state.kpi_detail == 'regressed':
            st.markdown("### ❌ Regressed Queries Details")
            regressed_df = merged_df_clean[merged_df_clean['ndcg_delta'] < 0].sort_values('ndcg_delta', ascending=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.metric("Total Regressed", f"{len(regressed_df):,}")
                st.metric("Avg Regression", f"{regressed_df['ndcg_delta'].mean():+.4f}")
            with col_b:
                st.metric("Max Regression", f"{regressed_df['ndcg_delta'].min():+.4f}")
                st.metric("% of Total", f"{len(regressed_df)/len(merged_df_clean)*100:.1f}%")
            
            st.markdown("**Top 10 Most Regressed Queries:**")
            top_regressed = regressed_df.head(10)[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']]
            st.dataframe(top_regressed, use_container_width=True, hide_index=True)
            
            # Download all regressed
            csv_regressed = regressed_df[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].to_csv(index=False)
            st.download_button("📥 Download All Regressed Queries", csv_regressed, "regressed_queries.csv", "text/csv")
        
        if st.button("❌ Close Details", key="close_kpi_detail"):
            st.session_state.kpi_detail = None
            st.rerun()

st.markdown("---")

# Helper function for NDCG bands (defined first so it can be used in caching)
def get_ndcg_band_static(ndcg):
    """Static version for use in caching"""
    if pd.isna(ndcg):
        return 'Unknown'
    if ndcg < 0.2:
        return '[0.0-0.2]'
    elif ndcg < 0.4:
        return '[0.2-0.4]'
    elif ndcg < 0.6:
        return '[0.4-0.6]'
    elif ndcg < 0.8:
        return '[0.6-0.8]'
    else:
        return '[0.8-1.0]'

# Pre-allocate unique queries for each section using caching
# This ensures NO duplicates across entire dashboard
@st.cache_data
def allocate_unique_queries(_merged_df, _prod_df, _sparky_df):
    """Pre-allocate unique queries for all sections - runs once and caches"""
    used_queries = set()
    allocated = {}
    
    def get_unique(df, key, n):
        """Get n unique queries not already used"""
        nonlocal used_queries
        available = df[~df['query'].isin(used_queries)]['query'].unique()
        selected = list(available[:n])
        used_queries.update(selected)
        return selected
    
    # Allocate for Intent Buckets - ONLY use categories from CSV classifier (exclude None)
    allocated['intent_buckets'] = {}
    valid_intents = _merged_df['intent_buckets_clean'].dropna().unique()
    for intent in valid_intents:
        intent_df = _merged_df[_merged_df['intent_buckets_clean'] == intent]
        allocated['intent_buckets'][intent] = get_unique(intent_df, f'intent_{intent}', 5)
    
    # Allocate for Issue Buckets - ONLY use categories from CSV classifier (exclude None)
    allocated['issue_buckets_improved'] = {}
    allocated['issue_buckets_regressed'] = {}
    valid_issues = _merged_df['issue_bucket_clean'].dropna().unique()
    for issue in valid_issues:
        issue_df = _merged_df[_merged_df['issue_bucket_clean'] == issue]
        improved_df = issue_df[issue_df['ndcg_delta'] > 0].sort_values('ndcg_delta', ascending=False)
        regressed_df = issue_df[issue_df['ndcg_delta'] < 0].sort_values('ndcg_delta', ascending=True)
        allocated['issue_buckets_improved'][issue] = get_unique(improved_df, f'issue_imp_{issue}', 5)
        allocated['issue_buckets_regressed'][issue] = get_unique(regressed_df, f'issue_reg_{issue}', 5)
    
    # Allocate for Tail Rescue bands
    allocated['tail_rescue'] = {}
    for band in ['[0.0-0.2]', '[0.2-0.4]', '[0.4-0.6]', '[0.6-0.8]', '[0.8-1.0]']:
        band_df = _merged_df[_merged_df['ndcg_prod'].apply(lambda x: get_ndcg_band_static(x)) == band]
        improved_band = band_df[band_df['ndcg_delta'] > 0].sort_values('ndcg_delta', ascending=False)
        allocated['tail_rescue'][band] = get_unique(improved_band, f'tail_{band}', 5)
    
    # Allocate for Query Overlap
    prod_queries = set(_prod_df['query'])
    sparky_queries = set(_sparky_df['query'])
    intersection = prod_queries & sparky_queries
    prod_only = prod_queries - sparky_queries
    sparky_only = sparky_queries - prod_queries
    
    intersection_df = _merged_df[_merged_df['query'].isin(intersection)]
    prod_only_df = _merged_df[_merged_df['query'].isin(prod_only)]
    sparky_only_df = _merged_df[_merged_df['query'].isin(sparky_only)]
    
    allocated['query_overlap'] = {
        'intersection': get_unique(intersection_df, 'overlap_int', 5),
        'prod_only': get_unique(prod_only_df, 'overlap_prod', 5),
        'sparky_only': get_unique(sparky_only_df, 'overlap_sparky', 5)
    }
    
    # Allocate for Routing Recommendations - ONLY use categories from CSV classifier
    allocated['routing'] = {}
    
    # Top winning issue buckets - only valid categories
    valid_issue_df = _merged_df[_merged_df['issue_bucket_clean'].notna()]
    issue_analysis = valid_issue_df.groupby('issue_bucket_clean')['ndcg_delta'].mean().sort_values(ascending=False)
    for i, issue in enumerate(issue_analysis.head(5).index):
        issue_df = valid_issue_df[(valid_issue_df['issue_bucket_clean'] == issue) & (valid_issue_df['ndcg_delta'] > 0)]
        allocated['routing'][f'win_issue_{i}'] = get_unique(issue_df, f'route_issue_{i}', 5)
    
    # Top winning intent buckets - only valid categories
    valid_intent_df = _merged_df[_merged_df['intent_buckets_clean'].notna()]
    intent_analysis = valid_intent_df.groupby('intent_buckets_clean')['ndcg_delta'].mean().sort_values(ascending=False)
    for i, intent in enumerate(intent_analysis.head(5).index):
        intent_df = valid_intent_df[(valid_intent_df['intent_buckets_clean'] == intent) & (valid_intent_df['ndcg_delta'] > 0)]
        allocated['routing'][f'win_intent_{i}'] = get_unique(intent_df, f'route_intent_{i}', 5)
    
    # Worst performers rescued
    worst_df = _merged_df[_merged_df['ndcg_prod'] < 0.4].sort_values('ndcg_delta', ascending=False)
    allocated['routing']['worst_rescued'] = get_unique(worst_df, 'route_worst', 5)
    
    # Negation queries
    negation_df = _merged_df[_merged_df['intent_buckets_clean'].str.contains('Negation', case=False, na=False)]
    allocated['routing']['negation'] = get_unique(negation_df, 'route_negation', 5)
    
    # Brand mismatch
    brand_df = _merged_df[_merged_df['issue_bucket_clean'].str.contains('Brand', case=False, na=False)]
    allocated['routing']['brand'] = get_unique(brand_df, 'route_brand', 5)
    
    # High performers at risk
    high_perf_df = _merged_df[_merged_df['ndcg_prod'] > 0.8].sort_values('ndcg_delta', ascending=True)
    allocated['routing']['high_perf'] = get_unique(high_perf_df, 'route_high', 5)
    
    return allocated

# Pre-allocate all queries (cached - runs once)
allocated_queries = allocate_unique_queries(merged_df_clean, prod_df, sparky_df)

# SECTION 0: DATA SUMMARY
if selected_section == "Data Summary":
    st.header("📋 Data Summary")
    
    st.markdown("""
    This section provides an overview of the data, including the categories present in the Intent and Issue buckets.
    """)
    
    # ====== NDCG CALCULATION EXPLANATION ======
    st.markdown("### 📐 How NDCG is Calculated")
    
    with st.expander("Click to see NDCG calculation details", expanded=True):
        st.markdown("""
        **Rating Scale (Relevance Scores):**
        | Rating | Relevance Score |
        |--------|-----------------|
        | Bad | 0 |
        | Embarrassing | 0 |
        | Okay | 0 |
        | Good | 1 |
        | Excellent | 2 |
        
        **NDCG Calculation (Equal-Weighted, No Position Discounting):**
        
        1. **CG (Cumulative Gain)** = Sum of all relevance scores
           - Every item is **equally weighted** (no position penalty)
        
        2. **ICG (Ideal CG)** = Maximum possible CG if all items were Excellent
           - ICG = 2 × number_of_items
        
        3. **NDCG = CG / ICG** (ranges 0 to 1)
        
        **Example - Query with 3 results:**
        | Item | Rating | Relevance Score |
        |------|--------|-----------------|
        | 1 | Good | 1 |
        | 2 | Excellent | 2 |
        | 3 | Bad | 0 |
        
        - **CG = 1 + 2 + 0 = 3**
        - **ICG = 2 + 2 + 2 = 6** (if all were Excellent)
        - **NDCG = 3 / 6 = 0.50**
        
        **Key Insights:**
        - NDCG = 1.0 means **all results are Excellent**
        - NDCG = 0.5 means **average relevance is 1** (like all Good)
        - NDCG = 0 means **all results are Bad/Embarrassing/Okay** (rel=0)
        - A single Bad rating among Excellent ones **pulls down the average**
        - Position does NOT matter - a Bad result at position 1 hurts the same as at position 10
        
        **Impact of Ratings:**
        | Scenario | NDCG |
        |----------|------|
        | All Excellent | 1.00 |
        | All Good | 0.50 |
        | Half Excellent, Half Bad | 0.50 |
        | All Bad/Okay/Embarrassing | 0.00 |
        """)
    
    st.markdown("---")
    
    # ====== IMPORTANT METHODOLOGY NOTE ======
    st.info("""
    📋 **Methodology**
    
    **NDCG** is calculated at the **query level**:
    - Aggregates ALL result rows for a query (equal-weighted, no position penalty)
    - A query with 3 Excellent + 1 Bad = NDCG of (2+2+2+0)/(2×4) = 6/8 = **0.75**
    - A single Bad rating among otherwise Excellent results **lowers the NDCG**
    
    **Issue/Intent buckets** are taken from the **first row** for each query (consistent with canonical procedure).
    """)
    
    # ====== CANONICAL NDCG SUMMARY ======
    st.success(f"""
    ### ✅ CANONICAL NDCG RESULTS (Macro-Average)
    
    | Metric | Value |
    |--------|-------|
    | **Prod NDCG** | **{canonical_prod_ndcg:.4f}** |
    | **Sparky NDCG** | **{canonical_sparky_ndcg:.4f}** |
    | **Lift** | **{canonical_lift:+.4f}** ({canonical_lift/canonical_prod_ndcg*100:+.2f}%) |
    | **Clean Queries** | **{canonical_query_count:,}** |
    """)
    
    st.markdown("---")
    
    # ====== RATING DISTRIBUTION ======
    st.markdown("### 📊 Rating Distribution (Row-Level)")
    st.info("This shows how ratings are distributed across all result rows in the raw data.")
    
    # Check if Relevance column exists
    if 'Relevance' in prod_df.columns:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Prod Ratings**")
            prod_ratings = prod_df['Relevance'].value_counts()
            prod_rating_df = prod_ratings.reset_index()
            prod_rating_df.columns = ['Rating', 'Count']
            prod_rating_df['%'] = (prod_rating_df['Count'] / prod_rating_df['Count'].sum() * 100).round(1)
            prod_rating_df['Rel Score'] = prod_rating_df['Rating'].map({
                'Bad': 0, 'Embarrassing': 0, 'Okay': 0, 'Good': 1, 'Excellent': 2
            }).fillna('?')
            st.dataframe(prod_rating_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.markdown("**Sparky Ratings**")
            if 'Relevance' in sparky_df.columns:
                sparky_ratings = sparky_df['Relevance'].value_counts()
                sparky_rating_df = sparky_ratings.reset_index()
                sparky_rating_df.columns = ['Rating', 'Count']
                sparky_rating_df['%'] = (sparky_rating_df['Count'] / sparky_rating_df['Count'].sum() * 100).round(1)
                sparky_rating_df['Rel Score'] = sparky_rating_df['Rating'].map({
                    'Bad': 0, 'Embarrassing': 0, 'Okay': 0, 'Good': 1, 'Excellent': 2
                }).fillna('?')
                st.dataframe(sparky_rating_df, use_container_width=True, hide_index=True)
        
        # Calculate quality metrics
        def calc_quality(df):
            if 'Relevance' not in df.columns:
                return None, None
            total = len(df)
            good_excellent = df['Relevance'].isin(['Good', 'Excellent']).sum()
            excellent = (df['Relevance'] == 'Excellent').sum()
            return good_excellent / total * 100, excellent / total * 100
        
        prod_ge_pct, prod_e_pct = calc_quality(prod_df)
        sparky_ge_pct, sparky_e_pct = calc_quality(sparky_df)
        
        if prod_ge_pct is not None and sparky_ge_pct is not None:
            st.markdown("**Quality Comparison (Row-Level):**")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Prod Good+Excellent", f"{prod_ge_pct:.1f}%")
            with col2:
                st.metric("Sparky Good+Excellent", f"{sparky_ge_pct:.1f}%", f"{sparky_ge_pct - prod_ge_pct:+.1f}%")
            with col3:
                st.metric("Prod Excellent", f"{prod_e_pct:.1f}%")
            with col4:
                st.metric("Sparky Excellent", f"{sparky_e_pct:.1f}%", f"{sparky_e_pct - prod_e_pct:+.1f}%")
    else:
        st.caption("Rating distribution not available (Relevance column not found)")
    
    st.markdown("---")
    
    # ====== DATA OVERVIEW ======
    st.markdown("### 📊 Data Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Prod Original Rows", f"{prod_original_rows:,}")
        st.metric("Prod Unique Queries", f"{prod_unique_queries:,}")
    with col2:
        st.metric("Sparky Original Rows", f"{sparky_original_rows:,}")
        st.metric("Sparky Unique Queries", f"{sparky_unique_queries:,}")
    with col3:
        st.metric("Clean Intersection", f"{canonical_query_count:,}")
        improved_count = (merged_df_clean['ndcg_delta'] > 0).sum()
        st.metric("Queries Improved", f"{improved_count:,} ({improved_count/canonical_query_count*100:.1f}%)")
    
    st.markdown("---")
    
    # ====== QUERY ENTRY DISTRIBUTION ======
    st.markdown("### 📊 Query Entry Distribution")
    st.info("""
    **Not all queries have 5 result entries.** This shows how many result rows each query has.
    This matters because NDCG is calculated across ALL rows for a query.
    """)
    
    # Count entries per query for Prod
    prod_entries_per_query = prod_df.groupby('query').size()
    prod_entry_dist = prod_entries_per_query.value_counts().sort_index()
    
    # Count entries per query for Sparky
    sparky_entries_per_query = sparky_df.groupby('query').size()
    sparky_entry_dist = sparky_entries_per_query.value_counts().sort_index()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Prod: Queries by Number of Entries**")
        prod_entry_data = []
        for entries, count in prod_entry_dist.items():
            pct = count / prod_unique_queries * 100
            prod_entry_data.append({
                'Entries': entries,
                'Queries': count,
                '%': f"{pct:.1f}%"
            })
        prod_entry_df = pd.DataFrame(prod_entry_data)
        st.dataframe(prod_entry_df, use_container_width=True, hide_index=True)
        
        # Key stat
        queries_with_5 = prod_entry_dist.get(5, 0)
        st.caption(f"📌 Only **{queries_with_5:,}** queries ({queries_with_5/prod_unique_queries*100:.1f}%) have exactly 5 entries")
    
    with col2:
        st.markdown("**Sparky: Queries by Number of Entries**")
        sparky_entry_data = []
        for entries, count in sparky_entry_dist.items():
            pct = count / sparky_unique_queries * 100
            sparky_entry_data.append({
                'Entries': entries,
                'Queries': count,
                '%': f"{pct:.1f}%"
            })
        sparky_entry_df = pd.DataFrame(sparky_entry_data)
        st.dataframe(sparky_entry_df, use_container_width=True, hide_index=True)
        
        # Key stat
        queries_with_5_sparky = sparky_entry_dist.get(5, 0)
        st.caption(f"📌 Only **{queries_with_5_sparky:,}** queries ({queries_with_5_sparky/sparky_unique_queries*100:.1f}%) have exactly 5 entries")
    
    st.markdown("---")
    
    # ====== INTENT BUCKETS ======
    st.markdown("### 🎯 Intent Buckets")
    st.info("Intent classifications from the classifier. Numbers and percentages only - see Intent Buckets Analysis section for routing recommendations.")
    
    # Get unique intent buckets
    intent_values = merged_df_clean['intent_buckets_clean'].dropna().unique()
    intent_counts = merged_df_clean['intent_buckets_clean'].value_counts()
    
    # Create intent summary table (without verdicts)
    intent_summary = []
    for intent in intent_counts.index:  # Sort by count (descending)
        count = intent_counts.get(intent, 0)
        pct = count / canonical_query_count * 100
        avg_lift = merged_df_clean[merged_df_clean['intent_buckets_clean'] == intent]['ndcg_delta'].mean()
        intent_summary.append({
            'Intent Bucket': intent,
            'Query Count': count,
            '% of Total': f"{pct:.1f}%",
            'Avg Lift': f"{avg_lift:+.4f}"
        })
    
    intent_df = pd.DataFrame(intent_summary)
    
    # Show top 10 in chart
    top_10_intent = intent_df.head(10)
    
    st.markdown(f"**Top 10 Intent Buckets** (of {len(intent_values)} total)")
    
    # Visual: Intent bucket distribution - TOP 10 only
    fig_intent = px.bar(
        top_10_intent, 
        x='Intent Bucket', 
        y='Query Count',
        title="Query Distribution by Intent Bucket (Top 10)",
        color_discrete_sequence=['#4A90D9']
    )
    fig_intent.update_layout(height=400, xaxis_tickangle=-45)
    st.plotly_chart(fig_intent, use_container_width=True)
    
    # Button to see all in table
    with st.expander(f"📋 View All {len(intent_values)} Intent Buckets", expanded=False):
        st.dataframe(intent_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # ====== ISSUE BUCKETS ======
    st.markdown("### ⚠️ Issue Buckets")
    st.info("Issue classifications from the classifier. Numbers and percentages only - see Issue Bucket section for routing recommendations.")
    
    # Get unique issue buckets
    issue_values = merged_df_clean['issue_bucket_clean'].dropna().unique()
    issue_counts = merged_df_clean['issue_bucket_clean'].value_counts()
    
    # Create issue summary table (without verdicts)
    issue_summary = []
    for issue in issue_counts.index:  # Sort by count (descending)
        count = issue_counts.get(issue, 0)
        pct = count / canonical_query_count * 100
        avg_lift = merged_df_clean[merged_df_clean['issue_bucket_clean'] == issue]['ndcg_delta'].mean()
        issue_summary.append({
            'Issue Bucket': issue,
            'Query Count': count,
            '% of Total': f"{pct:.1f}%",
            'Avg Lift': f"{avg_lift:+.4f}"
        })
    
    issue_df = pd.DataFrame(issue_summary)
    
    # Show top 10 in chart
    top_10_issue = issue_df.head(10)
    
    st.markdown(f"**Top 10 Issue Buckets** (of {len(issue_values)} total)")
    
    # Visual: Issue bucket distribution - TOP 10 only
    fig_issue = px.bar(
        top_10_issue, 
        x='Issue Bucket', 
        y='Query Count',
        title="Query Distribution by Issue Bucket (Top 10)",
        color_discrete_sequence=['#E67E22']
    )
    fig_issue.update_layout(height=400, xaxis_tickangle=-45)
    st.plotly_chart(fig_issue, use_container_width=True)
    
    # Button to see all in table
    with st.expander(f"📋 View All {len(issue_values)} Issue Buckets", expanded=False):
        st.dataframe(issue_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # ====== RAW INTENT BUCKET VALUES ======
    st.markdown("### 🔍 Raw Intent Bucket Values (from CSV)")
    st.info("These are the EXACT values in the intent_buckets column from the original CSV files.")
    
    with st.expander("View all unique intent_buckets values in Prod data", expanded=True):
        prod_intent_raw = prod_df['intent_buckets'].value_counts()
        st.write(f"**Total unique RAW values: {len(prod_intent_raw)}**")
        
        # Show raw values
        st.markdown("**Raw Values (as stored in CSV):**")
        raw_intent_df = prod_intent_raw.reset_index()
        raw_intent_df.columns = ['Raw Intent Value', 'Row Count']
        st.dataframe(raw_intent_df, use_container_width=True, hide_index=True)
        
        # Show parsed values (what the dashboard uses)
        st.markdown("---")
        st.markdown("**Parsed Values (what dashboard uses after `parse_intent_buckets()`):**")
        prod_df_temp = prod_df.copy()
        prod_df_temp['parsed_intent'] = prod_df_temp['intent_buckets'].apply(parse_intent_buckets)
        parsed_intent_counts = prod_df_temp['parsed_intent'].value_counts()
        parsed_intent_df = parsed_intent_counts.reset_index()
        parsed_intent_df.columns = ['Parsed Intent Value', 'Row Count']
        st.dataframe(parsed_intent_df, use_container_width=True, hide_index=True)
        st.write(f"**Total unique PARSED values: {len(parsed_intent_counts)}**")
        
        # Check for Multi-Attribute variants
        st.markdown("---")
        multi_variants = [v for v in prod_df['intent_buckets'].dropna().unique() if 'Multi' in str(v)]
        if multi_variants:
            st.markdown("**🔍 Multi-Attribute Variants in RAW data:**")
            for v in sorted(multi_variants, key=lambda x: str(x)):
                count = (prod_df['intent_buckets'] == v).sum()
                parsed = parse_intent_buckets(v)
                st.write(f"- RAW: `{v}` → PARSED: `{parsed}` ({count:,} rows)")
        
        # Show if parsing loses information
        if len(prod_intent_raw) != len(parsed_intent_counts):
            st.warning(f"⚠️ **Data Loss in Parsing**: {len(prod_intent_raw)} raw values → {len(parsed_intent_counts)} parsed values")
    
    with st.expander("View all unique issue_bucket values in Prod data", expanded=False):
        prod_issue_raw = prod_df['issue_bucket'].value_counts()
        st.write(f"**Total unique values: {len(prod_issue_raw)}**")
        
        raw_issue_df = prod_issue_raw.reset_index()
        raw_issue_df.columns = ['Raw Issue Value', 'Row Count']
        st.dataframe(raw_issue_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # ====== MISSING DATA ======
    st.markdown("### ❓ Missing Data Summary")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Intent Buckets**")
        intent_null = merged_df_clean['intent_buckets_clean'].isna().sum()
        st.write(f"- Queries with intent: **{canonical_query_count - intent_null:,}**")
        st.write(f"- Queries without intent: **{intent_null:,}** ({intent_null/canonical_query_count*100:.1f}%)")
    
    with col2:
        st.markdown("**Issue Buckets**")
        issue_null = merged_df_clean['issue_bucket_clean'].isna().sum()
        st.write(f"- Queries with issue: **{canonical_query_count - issue_null:,}**")
        st.write(f"- Queries without issue: **{issue_null:,}** ({issue_null/canonical_query_count*100:.1f}%)")
    
    st.markdown("---")
    
    # ====== MULTI-CLASSIFICATION ANALYSIS ======
    st.markdown("### 🔄 Multi-Classification Analysis (Raw Data)")
    st.info("""
    **Why this matters**: The dashboard uses the first row's issue/intent bucket for each query. 
    This analysis shows how many queries have MULTIPLE different classifications across their rows.
    """)
    
    # Analyze Prod data for multi-issue queries
    prod_issue_per_query = prod_df.groupby('query')['issue_bucket'].nunique()
    prod_multi_issue = (prod_issue_per_query > 1).sum()
    prod_single_issue = (prod_issue_per_query == 1).sum()
    prod_no_issue = (prod_issue_per_query == 0).sum()
    
    prod_intent_per_query = prod_df.groupby('query')['intent_buckets'].nunique()
    prod_multi_intent = (prod_intent_per_query > 1).sum()
    
    # Analyze Sparky data
    sparky_issue_per_query = sparky_df.groupby('query')['issue_bucket'].nunique()
    sparky_multi_issue = (sparky_issue_per_query > 1).sum()
    
    sparky_intent_per_query = sparky_df.groupby('query')['intent_buckets'].nunique()
    sparky_multi_intent = (sparky_intent_per_query > 1).sum()
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Prod Data (Row-Level Analysis)**")
        st.write(f"- Queries with **single** issue bucket: **{prod_single_issue:,}**")
        st.write(f"- Queries with **multiple** issue buckets: **{prod_multi_issue:,}** ({prod_multi_issue/prod_unique_queries*100:.1f}%)")
        st.write(f"- Queries with **multiple** intent buckets: **{prod_multi_intent:,}** ({prod_multi_intent/prod_unique_queries*100:.1f}%)")
    
    with col2:
        st.markdown("**Sparky Data (Row-Level Analysis)**")
        st.write(f"- Queries with **multiple** issue buckets: **{sparky_multi_issue:,}** ({sparky_multi_issue/sparky_unique_queries*100:.1f}%)")
        st.write(f"- Queries with **multiple** intent buckets: **{sparky_multi_intent:,}** ({sparky_multi_intent/sparky_unique_queries*100:.1f}%)")
    
    if prod_multi_issue > 0 or sparky_multi_issue > 0:
        st.warning(f"""
        ⚠️ **{prod_multi_issue:,}** Prod queries and **{sparky_multi_issue:,}** Sparky queries have multiple different issue 
        classifications across their result rows. The dashboard uses only the **first row's classification** for these queries.
        
        **Impact**: Issue bucket analysis may not fully represent all issues affecting a query.
        """)
    else:
        st.success("✅ All queries have consistent issue classifications across rows.")

# SECTION 2: INTENT BUCKETS ANALYSIS
elif selected_section == "Intent Buckets Analysis":
    st.header("📋 Intent Buckets Analysis")
    
    # ====== METHODOLOGY SELECTOR ======
    intent_methodology = st.radio(
        "Analysis Methodology:",
        options=["Standard Analysis", "Differential Attribution"],
        horizontal=True,
        help="Differential Attribution only counts intents from the LOSING system"
    )
    
    st.markdown("---")
    
    if intent_methodology == "Differential Attribution":
        st.success("""
        📋 **Intent Win/Loss Analysis**
        
        **Key Insight**: Intent is a property of the **QUERY** (not the results), so it's the same regardless of which system serves it.
        
        For each intent type, we count:
        - How many queries with this intent did **Sparky win**?
        - How many queries with this intent did **Prod win**?
        
        Then we determine: Should queries with this intent be routed to Sparky or kept on Prod?
        """)
        
        # Get intent for each query (use the parsed intent from merged_df_clean)
        intent_win_loss = {}
        
        for _, row in merged_df_clean.iterrows():
            intent = row['intent_buckets_clean']
            if pd.isna(intent):
                continue
            
            delta = row['ndcg_delta']
            
            if intent not in intent_win_loss:
                intent_win_loss[intent] = {
                    'sparky_wins': 0,
                    'prod_wins': 0,
                    'ties': 0,
                    'total_lift': 0,
                    'sparky_win_queries': [],
                    'prod_win_queries': []
                }
            
            if delta > 0:
                intent_win_loss[intent]['sparky_wins'] += 1
                intent_win_loss[intent]['total_lift'] += delta
                intent_win_loss[intent]['sparky_win_queries'].append(row['query'])
            elif delta < 0:
                intent_win_loss[intent]['prod_wins'] += 1
                intent_win_loss[intent]['total_lift'] += delta  # negative, so subtracts
                intent_win_loss[intent]['prod_win_queries'].append(row['query'])
            else:
                intent_win_loss[intent]['ties'] += 1
        
        # Build summary table
        intent_summary = []
        for intent, data in intent_win_loss.items():
            total = data['sparky_wins'] + data['prod_wins'] + data['ties']
            sparky_win_rate = data['sparky_wins'] / total * 100 if total > 0 else 0
            net_lift = data['total_lift']
            
            if data['sparky_wins'] > data['prod_wins']:
                recommendation = '✅ ROUTE TO SPARKY'
                color = 'green'
            elif data['prod_wins'] > data['sparky_wins']:
                recommendation = '❌ KEEP ON PROD'
                color = 'red'
            else:
                recommendation = '⚪ NEUTRAL'
                color = 'gray'
            
            intent_summary.append({
                'Intent': intent,
                'Total Queries': total,
                'Sparky Wins': data['sparky_wins'],
                'Prod Wins': data['prod_wins'],
                'Ties': data['ties'],
                'Sparky Win Rate': f"{sparky_win_rate:.1f}%",
                'Net Lift': net_lift,
                'Recommendation': recommendation
            })
        
        intent_summary_df = pd.DataFrame(intent_summary).sort_values('Net Lift', ascending=False)
        
        # Display summary
        st.markdown("### 📊 Intent Type Win/Loss Summary")
        st.dataframe(intent_summary_df, use_container_width=True, hide_index=True)
        
        # Visualization - Net Lift by Intent
        st.markdown("### 📈 Net NDCG Lift by Intent Type")
        
        colors = ['#28a745' if x > 0 else '#dc3545' for x in intent_summary_df['Net Lift']]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=intent_summary_df['Intent'],
            x=intent_summary_df['Net Lift'],
            orientation='h',
            marker_color=colors,
            text=[f"{l:+.2f} | {sw}W-{pw}L" for l, sw, pw in zip(
                intent_summary_df['Net Lift'], 
                intent_summary_df['Sparky Wins'], 
                intent_summary_df['Prod Wins']
            )],
            textposition='outside'
        ))
        fig.update_layout(
            title="Net NDCG Lift by Intent Type (Green = Route to Sparky, Red = Keep on Prod)",
            xaxis_title="Net NDCG Lift (Sparky - Prod)",
            height=400
        )
        fig.add_vline(x=0, line_dash="solid", line_color="black", line_width=2)
        st.plotly_chart(fig, use_container_width=True)
        
        # Separate into Route vs Keep
        st.markdown("---")
        route_to_sparky = intent_summary_df[intent_summary_df['Net Lift'] > 0].sort_values('Net Lift', ascending=False)
        keep_on_prod = intent_summary_df[intent_summary_df['Net Lift'] < 0].sort_values('Net Lift', ascending=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### ✅ Route to Sparky")
            st.write(f"**{len(route_to_sparky)} intent types** where Sparky performs better")
            if len(route_to_sparky) > 0:
                for _, row in route_to_sparky.iterrows():
                    st.markdown(f"- **{row['Intent']}**: +{row['Net Lift']:.3f} lift ({row['Sparky Wins']}W-{row['Prod Wins']}L)")
        
        with col2:
            st.markdown("### ❌ Keep on Prod")
            st.write(f"**{len(keep_on_prod)} intent types** where Prod performs better")
            if len(keep_on_prod) > 0:
                for _, row in keep_on_prod.iterrows():
                    st.markdown(f"- **{row['Intent']}**: {row['Net Lift']:.3f} lift ({row['Sparky Wins']}W-{row['Prod Wins']}L)")

        # Differential attribution is a self-contained view; avoid rendering the standard-analysis visuals below.
        st.stop()

    else:
        # Standard Analysis
        # Group by intent buckets - ONLY show categories from CSV classifier
        valid_intent_data = merged_df_clean[merged_df_clean['intent_buckets_clean'].notna()]
        intent_analysis = valid_intent_data.groupby('intent_buckets_clean').agg({
            'query': 'count',
            'ndcg_prod': 'mean',
            'ndcg_sparky': 'mean',
            'ndcg_delta': 'mean'
        }).reset_index()
        intent_analysis.columns = ['Intent Type', 'Query Count', 'Prod Mean NDCG', 'Sparky Mean NDCG', 'Lift']
        intent_analysis['Lift %'] = ((intent_analysis['Sparky Mean NDCG'] - intent_analysis['Prod Mean NDCG']) / intent_analysis['Prod Mean NDCG'] * 100).fillna(0)
        intent_analysis['% of Total'] = (intent_analysis['Query Count'] / len(valid_intent_data) * 100)
        
        # Calculate impact score (lift × query count for weighted impact)
        intent_analysis['Impact Score'] = intent_analysis['Lift'] * intent_analysis['Query Count']
        intent_analysis = intent_analysis.sort_values('Lift', ascending=False)

        # ====== ONE-SHOT VIEW (SIMPLE BAR) ======
        st.markdown("### 📊 One-shot View: Mean Lift by Intent")
        st.caption("Bars show **mean** lift per intent; labels include query volume. (Mean lift is not volume-weighted.)")

        one_shot = intent_analysis.sort_values('Lift', ascending=False).copy()
        one_shot_colors = ['#28a745' if x > 0 else '#dc3545' for x in one_shot['Lift']]

        fig_one = go.Figure()
        fig_one.add_trace(go.Bar(
            y=one_shot['Intent Type'],
            x=one_shot['Lift'],
            orientation='h',
            marker_color=one_shot_colors,
            text=[f"{l:+.4f} | {int(q):,}q" for l, q in zip(one_shot['Lift'], one_shot['Query Count'])],
            textposition='outside'
        ))
        fig_one.add_vline(x=0, line_dash="solid", line_color="black", line_width=2)
        fig_one.update_layout(
            title="Mean NDCG Lift by Intent (Sparky − Prod)",
            xaxis_title="Mean Lift (Sparky − Prod)",
            yaxis_title="Intent",
            height=500
        )
        st.plotly_chart(fig_one, use_container_width=True)

        # ====== VOLUME-WEIGHTED IMPACT VISUALS ======
        st.markdown("---")
        st.markdown("### 💥 Greatest Impacts (Volume-weighted)")
        st.caption(r"Impact is **volume-dependent**: \(\\text{Impact} = \\text{Mean Lift} \\times \\text{Query Count}\\) (equivalently, sum of per-query deltas).")

        # Positive and negative impact lists
        pos_impact = intent_analysis[intent_analysis['Impact Score'] > 0].sort_values('Impact Score', ascending=False).head(15)
        neg_impact = intent_analysis[intent_analysis['Impact Score'] < 0].sort_values('Impact Score', ascending=True).head(15)

        col_pos, col_neg = st.columns(2)

        with col_pos:
            st.markdown("#### 🟢 Greatest Positive Impacts")
            if len(pos_impact) == 0:
                st.write("None (no intent has positive volume-weighted impact).")
            else:
                fig_pos = go.Figure()
                fig_pos.add_trace(go.Bar(
                    y=pos_impact['Intent Type'],
                    x=pos_impact['Impact Score'],
                    orientation='h',
                    marker_color='#28a745',
                    text=[f"{imp:+.2f} | {int(q):,}q × {lift:+.4f}" for imp, q, lift in zip(pos_impact['Impact Score'], pos_impact['Query Count'], pos_impact['Lift'])],
                    textposition='outside'
                ))
                fig_pos.add_vline(x=0, line_dash="solid", line_color="black", line_width=2)
                fig_pos.update_layout(
                    title="Top Positive Impact Intents",
                    xaxis_title="Total Impact (≈ sum of deltas)",
                    yaxis_title="Intent",
                    height=500
                )
                st.plotly_chart(fig_pos, use_container_width=True)

        with col_neg:
            st.markdown("#### 🔴 Greatest Negative Impacts")
            if len(neg_impact) == 0:
                st.write("None (no intent has negative volume-weighted impact).")
            else:
                fig_neg = go.Figure()
                fig_neg.add_trace(go.Bar(
                    y=neg_impact['Intent Type'],
                    x=neg_impact['Impact Score'],
                    orientation='h',
                    marker_color='#dc3545',
                    text=[f"{imp:.2f} | {int(q):,}q × {lift:+.4f}" for imp, q, lift in zip(neg_impact['Impact Score'], neg_impact['Query Count'], neg_impact['Lift'])],
                    textposition='outside'
                ))
                fig_neg.add_vline(x=0, line_dash="solid", line_color="black", line_width=2)
                fig_neg.update_layout(
                    title="Top Negative Impact Intents",
                    xaxis_title="Total Impact (≈ sum of deltas)",
                    yaxis_title="Intent",
                    height=500
                )
                st.plotly_chart(fig_neg, use_container_width=True)

        st.markdown("---")
    
    # ====== INDIVIDUAL CARDS SECTION ======
    st.markdown("### 📊 All Intent Buckets")
    st.info("💡 Click on any intent bucket below to see details and download ALL queries in that bucket")
    
    for idx, row in intent_analysis.iterrows():
        intent_type = row['Intent Type']
        query_count = int(row['Query Count'])
        prod_ndcg = row['Prod Mean NDCG']
        sparky_ndcg = row['Sparky Mean NDCG']
        lift = row['Lift']
        lift_pct = row['Lift %']
        pct_total = row['% of Total']
        
        # Determine verdict
        if lift > 0.01:
            verdict = "✅ ROUTE TO SPARKY"
            card_class = "win-card"
        elif lift < -0.01:
            verdict = "❌ AVOID SPARKY"
            card_class = "lose-card"
        else:
            verdict = "⚪ NEUTRAL"
            card_class = "neutral-card"
        
        # Get pre-allocated unique example queries
        example_queries = allocated_queries['intent_buckets'].get(intent_type, [])
        
        with st.expander(f"**{intent_type}** - {verdict} ({query_count:,} queries)", expanded=False):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Query Count", f"{query_count:,}", f"{pct_total:.1f}%")
            with col2:
                st.metric("Prod NDCG", f"{prod_ndcg:.4f}")
            with col3:
                st.metric("Sparky NDCG", f"{sparky_ndcg:.4f}")
            with col4:
                st.metric("Lift", f"{lift:+.4f}", f"{lift_pct:+.2f}%")
            
            st.markdown(f"**Verdict:** {verdict}")
            
            # Get all queries for this intent bucket
            intent_queries = valid_intent_data[valid_intent_data['intent_buckets_clean'] == intent_type][
                ['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta', 'issue_bucket_clean']
            ].copy()
            intent_queries.columns = ['query', 'prod_ndcg', 'sparky_ndcg', 'delta', 'issue_bucket']
            intent_queries = intent_queries.sort_values('delta', ascending=False)
            
            # Download button
            csv_data = intent_queries.to_csv(index=False)
            col1, col2 = st.columns([3, 1])
            with col2:
                st.download_button(
                    label=f"📥 Download All ({query_count:,})",
                    data=csv_data,
                    file_name=f"queries_intent_{intent_type.replace(' ', '_').replace(',', '').lower()}.csv",
                    mime="text/csv",
                    key=f"download_intent_{idx}"
                )
            
            # Show preview table
            st.markdown("**Preview (top 20 queries by delta):**")
            st.dataframe(intent_queries.head(20), use_container_width=True, hide_index=True)
            
            st.markdown("**Example Queries:**")
            for i, q in enumerate(example_queries, 1):
                st.markdown(f"{i}. `{q}`")

# SECTION 3: ISSUE BUCKET WINNERS & LOSERS
elif selected_section == "Issue Bucket Winners & Losers":
    st.header("🏆 Issue Bucket Winners & Losers")
    
    # ====== METHODOLOGY SELECTOR ======
    st.markdown("### 📐 Select Analysis Methodology")
    
    methodology = st.radio(
        "How should we attribute issues to queries?",
        options=[
            "Differential Attribution (Recommended)",
            "First Row Only (Legacy)",
            "Any Row Has Issue",
            "Row-Level Analysis"
        ],
        horizontal=True,
        help="""
        - **Differential Attribution**: Only count issues from the LOSING system (actionable routing signal)
        - **First Row Only**: Uses issue from first row per query (canonical)
        - **Any Row Has Issue**: If ANY row has an issue, count the query
        - **Row-Level Analysis**: Analyze at individual row level
        """
    )
    
    st.markdown("---")
    
    if methodology == "Differential Attribution (Recommended)":
        st.success("""
        📋 **Differential Attribution** (Recommended)
        
        **Key Insight**: Only count issues from the **LOSING** system for each query.
        
        - If Sparky wins (lift > 0): Attribute issues to **Prod** (Prod's issues caused it to lose)
        - If Prod wins (lift < 0): Attribute issues to **Sparky** (Sparky's issues caused it to lose)
        
        **Result**: Clean, actionable routing signals like "Price Mismatch causes Prod to lose to Sparky"
        """)
        
        # ====== DIFFERENTIAL ATTRIBUTION IMPLEMENTATION ======
        
        # Get all unique queries from canonical set
        canonical_queries = set(merged_df_clean['query'].unique())
        
        # Function to get issues from the losing system
        def get_losing_system_issues(query, delta):
            """
            For a query, return issues from the system that LOST.
            - If delta > 0: Sparky won, so return Prod's issues
            - If delta < 0: Prod won, so return Sparky's issues
            - If delta == 0: No winner, return empty
            """
            if delta > 0:
                # Sparky won - get Prod's issues (what caused Prod to lose)
                prod_rows = prod_df[prod_df['query'] == query]
                return set(prod_rows['issue_bucket'].dropna().unique())
            elif delta < 0:
                # Prod won - get Sparky's issues (what caused Sparky to lose)
                sparky_rows = sparky_df[sparky_df['query'] == query]
                return set(sparky_rows['issue_bucket'].dropna().unique())
            else:
                return set()
        
        # Build differential attribution data
        prod_loss_issues = {}  # Issues that cause Prod to lose (when Sparky wins)
        sparky_loss_issues = {}  # Issues that cause Sparky to lose (when Prod wins)
        
        for _, row in merged_df_clean.iterrows():
            query = row['query']
            delta = row['ndcg_delta']
            
            if delta > 0:
                # Sparky won - Prod lost because of these issues
                prod_rows = prod_df[prod_df['query'] == query]
                for issue in prod_rows['issue_bucket'].dropna().unique():
                    if issue not in prod_loss_issues:
                        prod_loss_issues[issue] = {'queries': set(), 'total_lift': 0}
                    prod_loss_issues[issue]['queries'].add(query)
                    prod_loss_issues[issue]['total_lift'] += delta
            elif delta < 0:
                # Prod won - Sparky lost because of these issues
                sparky_rows = sparky_df[sparky_df['query'] == query]
                for issue in sparky_rows['issue_bucket'].dropna().unique():
                    if issue not in sparky_loss_issues:
                        sparky_loss_issues[issue] = {'queries': set(), 'total_lift': 0}
                    sparky_loss_issues[issue]['queries'].add(query)
                    sparky_loss_issues[issue]['total_lift'] += abs(delta)  # Make positive for comparison
        
        # ====== DISPLAY: ISSUES CAUSING PROD TO LOSE ======
        st.markdown("### 🔴 Issues Present When PROD Lost")
        st.info("These issues appeared in Prod results for queries where Sparky outperformed Prod.")
        
        prod_loss_data = []
        for issue, data in prod_loss_issues.items():
            query_count = len(data['queries'])
            avg_lift = data['total_lift'] / query_count if query_count > 0 else 0
            prod_loss_data.append({
                'Issue': issue,
                'Queries Lost': query_count,
                'Avg Lift (Sparky Gain)': avg_lift,
                'Total Lift': data['total_lift']
            })
        
        prod_loss_df = pd.DataFrame(prod_loss_data).sort_values('Total Lift', ascending=False)
        
        if len(prod_loss_df) > 0:
            # Bar chart
            fig_prod_loss = go.Figure()
            fig_prod_loss.add_trace(go.Bar(
                y=prod_loss_df['Issue'],
                x=prod_loss_df['Queries Lost'],
                orientation='h',
                marker_color='#28a745',
                text=[f"{int(q)} queries | +{l:.3f} avg lift" for q, l in zip(prod_loss_df['Queries Lost'], prod_loss_df['Avg Lift (Sparky Gain)'])],
                textposition='outside'
            ))
            fig_prod_loss.update_layout(
                title="Issues Present When Prod Lost to Sparky",
                xaxis_title="Number of Queries Prod Lost",
                yaxis_title="Issue Type",
                height=400
            )
            st.plotly_chart(fig_prod_loss, use_container_width=True)
            
            st.dataframe(prod_loss_df, use_container_width=True, hide_index=True)
            
            # Expandable details
            for issue in prod_loss_df['Issue'].head(5):
                queries = prod_loss_issues[issue]['queries']
                with st.expander(f"📥 {issue} - {len(queries)} queries where Prod lost"):
                    query_details = merged_df_clean[merged_df_clean['query'].isin(queries)][
                        ['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']
                    ].sort_values('ndcg_delta', ascending=False)
                    st.dataframe(query_details.head(20), use_container_width=True, hide_index=True)
                    csv_data = query_details.to_csv(index=False)
                    st.download_button(f"Download all {len(queries)} queries", csv_data, f"prod_lost_{issue}.csv", "text/csv", key=f"dl_prod_{issue}")
        else:
            st.write("No issues found causing Prod to lose.")
        
        st.markdown("---")
        
        # ====== DISPLAY: ISSUES CAUSING SPARKY TO LOSE ======
        st.markdown("### 🔵 Issues Present When SPARKY Lost")
        st.info("These issues appeared in Sparky results for queries where Prod outperformed Sparky.")
        
        sparky_loss_data = []
        for issue, data in sparky_loss_issues.items():
            query_count = len(data['queries'])
            avg_lift = data['total_lift'] / query_count if query_count > 0 else 0
            sparky_loss_data.append({
                'Issue': issue,
                'Queries Lost': query_count,
                'Avg Lift (Prod Gain)': avg_lift,
                'Total Lift': data['total_lift']
            })
        
        sparky_loss_df = pd.DataFrame(sparky_loss_data).sort_values('Total Lift', ascending=False)
        
        if len(sparky_loss_df) > 0:
            # Bar chart
            fig_sparky_loss = go.Figure()
            fig_sparky_loss.add_trace(go.Bar(
                y=sparky_loss_df['Issue'],
                x=sparky_loss_df['Queries Lost'],
                orientation='h',
                marker_color='#dc3545',
                text=[f"{int(q)} queries | +{l:.3f} avg lift" for q, l in zip(sparky_loss_df['Queries Lost'], sparky_loss_df['Avg Lift (Prod Gain)'])],
                textposition='outside'
            ))
            fig_sparky_loss.update_layout(
                title="Issues Present When Sparky Lost to Prod",
                xaxis_title="Number of Queries Sparky Lost",
                yaxis_title="Issue Type",
                height=400
            )
            st.plotly_chart(fig_sparky_loss, use_container_width=True)
            
            st.dataframe(sparky_loss_df, use_container_width=True, hide_index=True)
            
            # Expandable details
            for issue in sparky_loss_df['Issue'].head(5):
                queries = sparky_loss_issues[issue]['queries']
                with st.expander(f"📥 {issue} - {len(queries)} queries where Sparky lost"):
                    query_details = merged_df_clean[merged_df_clean['query'].isin(queries)][
                        ['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']
                    ].sort_values('ndcg_delta', ascending=True)
                    st.dataframe(query_details.head(20), use_container_width=True, hide_index=True)
                    csv_data = query_details.to_csv(index=False)
                    st.download_button(f"Download all {len(queries)} queries", csv_data, f"sparky_lost_{issue}.csv", "text/csv", key=f"dl_sparky_{issue}")
        else:
            st.write("No issues found causing Sparky to lose.")
        
        st.markdown("---")
        
        # ====== SUMMARY ======
        st.markdown("### 📊 Summary: Differential Attribution")
        
        total_sparky_wins = (merged_df_clean['ndcg_delta'] > 0).sum()
        total_prod_wins = (merged_df_clean['ndcg_delta'] < 0).sum()
        total_ties = (merged_df_clean['ndcg_delta'] == 0).sum()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Sparky Wins", f"{total_sparky_wins:,}", help="Queries where Sparky beat Prod")
        with col2:
            st.metric("Prod Wins", f"{total_prod_wins:,}", help="Queries where Prod beat Sparky")
        with col3:
            st.metric("Ties", f"{total_ties:,}", help="Queries with same NDCG")
        
        st.markdown("""
        **How to interpret this analysis:**
        - 🔴 **Issues when Prod lost**: These issues were present in Prod results for queries where Sparky performed better
        - 🔵 **Issues when Sparky lost**: These issues were present in Sparky results for queries where Prod performed better
        - The bigger the bar, the more frequently that issue appeared in losses
        """)
        
        # Set flags for rest of section
        issue_analysis = None
        valid_issue_data = None
        
    elif methodology == "First Row Only (Legacy)":
        st.info("📋 **First Row Only**: Using issue bucket from the first row per query. This is consistent with the canonical NDCG calculation but may miss issues from other rows.")
        
        # Original methodology - using merged_df_clean which has first row per query
        valid_issue_data = merged_df_clean[merged_df_clean['issue_bucket_clean'].notna()]
        issue_analysis = valid_issue_data.groupby('issue_bucket_clean').agg({
            'query': 'count',
            'ndcg_prod': 'mean',
            'ndcg_sparky': 'mean',
            'ndcg_delta': 'mean'
        }).reset_index()
        issue_analysis.columns = ['Issue Bucket', 'Query Count', 'Prod Mean NDCG', 'Sparky Mean NDCG', 'Lift']
        
    elif methodology == "Any Row Has Issue (Comprehensive)":
        st.info("📋 **Any Row Has Issue**: A query is counted for an issue bucket if ANY of its rows have that issue. This captures all issues affecting a query, but a query can appear in multiple buckets.")
        
        # Get all unique queries from merged_df_clean (the canonical set)
        canonical_queries = set(merged_df_clean['query'].unique())
        
        # For each issue bucket, find queries that have ANY row with that issue
        issue_to_queries = {}
        for issue in prod_df['issue_bucket'].dropna().unique():
            # Find queries in prod_df that have any row with this issue
            queries_with_issue = set(prod_df[prod_df['issue_bucket'] == issue]['query'].unique())
            # Intersect with canonical queries (those with valid NDCG in both)
            queries_with_issue = queries_with_issue & canonical_queries
            if len(queries_with_issue) > 0:
                issue_to_queries[issue] = queries_with_issue
        
        # Build analysis table
        issue_analysis_list = []
        for issue, queries in issue_to_queries.items():
            query_data = merged_df_clean[merged_df_clean['query'].isin(queries)]
            issue_analysis_list.append({
                'Issue Bucket': issue,
                'Query Count': len(queries),
                'Prod Mean NDCG': query_data['ndcg_prod'].mean(),
                'Sparky Mean NDCG': query_data['ndcg_sparky'].mean(),
                'Lift': query_data['ndcg_delta'].mean()
            })
        
        issue_analysis = pd.DataFrame(issue_analysis_list)
        valid_issue_data = merged_df_clean  # For later use
        
        # Show note about query overlap
        total_assignments = sum(len(q) for q in issue_to_queries.values())
        st.warning(f"⚠️ Note: Queries can appear in multiple issue buckets. Total query-issue assignments: **{total_assignments:,}** (vs {len(canonical_queries):,} unique queries)")
        
    else:  # Row-Level Analysis
        st.info("📋 **Row-Level Analysis**: Analyzing at the individual row level. Each row's rating contributes independently. This shows which issue types have the worst-rated results.")
        
        # Use raw prod_df for row-level analysis
        # Map relevance to scores
        relevance_map = {'Bad': 0, 'Embarrassing': 0, 'Okay': 0, 'Good': 1, 'Excellent': 2}
        
        if 'Relevance' in prod_df.columns:
            prod_with_rel = prod_df.copy()
            prod_with_rel['rel_score'] = prod_with_rel['Relevance'].map(relevance_map).fillna(0)
            
            sparky_with_rel = sparky_df.copy()
            sparky_with_rel['rel_score'] = sparky_with_rel['Relevance'].map(relevance_map).fillna(0)
            
            # Group by issue bucket at row level
            prod_issue_analysis = prod_with_rel.groupby('issue_bucket').agg({
                'rel_score': ['mean', 'count'],
                'query': 'nunique'
            }).reset_index()
            prod_issue_analysis.columns = ['Issue Bucket', 'Prod Avg Relevance', 'Prod Rows', 'Prod Queries']
            
            sparky_issue_analysis = sparky_with_rel.groupby('issue_bucket').agg({
                'rel_score': ['mean', 'count'],
                'query': 'nunique'
            }).reset_index()
            sparky_issue_analysis.columns = ['Issue Bucket', 'Sparky Avg Relevance', 'Sparky Rows', 'Sparky Queries']
            
            # Merge
            row_analysis = prod_issue_analysis.merge(sparky_issue_analysis, on='Issue Bucket', how='outer')
            row_analysis['Relevance Lift'] = row_analysis['Sparky Avg Relevance'] - row_analysis['Prod Avg Relevance']
            row_analysis = row_analysis.sort_values('Relevance Lift', ascending=True)
            
            st.markdown("### Row-Level Relevance Analysis by Issue Bucket")
            st.dataframe(row_analysis, use_container_width=True, hide_index=True)
            
            # Bar chart
            fig_row = go.Figure()
            fig_row.add_trace(go.Bar(
                name='Prod Avg Relevance',
                x=row_analysis['Issue Bucket'],
                y=row_analysis['Prod Avg Relevance'],
                marker_color='#3498db'
            ))
            fig_row.add_trace(go.Bar(
                name='Sparky Avg Relevance',
                x=row_analysis['Issue Bucket'],
                y=row_analysis['Sparky Avg Relevance'],
                marker_color='#e74c3c'
            ))
            fig_row.update_layout(
                title="Average Relevance Score by Issue Bucket (Row-Level)",
                barmode='group',
                xaxis_tickangle=-45,
                height=500,
                yaxis_title="Avg Relevance (0=Bad, 1=Good, 2=Excellent)"
            )
            st.plotly_chart(fig_row, use_container_width=True)
            
            st.markdown("**Note**: This shows average relevance score per row, not NDCG. Higher = better quality results.")
            
            # Skip the rest of this section for row-level analysis
            valid_issue_data = None
            issue_analysis = None
        else:
            st.error("Relevance column not found in data. Cannot perform row-level analysis.")
            valid_issue_data = merged_df_clean[merged_df_clean['issue_bucket_clean'].notna()]
            issue_analysis = None
    
    # Continue with standard analysis if not row-level
    if issue_analysis is not None and len(issue_analysis) > 0:
        # Add improved/regressed counts
        if methodology == "First Row Only (Legacy)":
            issue_improved_counts = valid_issue_data[valid_issue_data['ndcg_delta'] > 0].groupby('issue_bucket_clean').size()
            issue_regressed_counts = valid_issue_data[valid_issue_data['ndcg_delta'] < 0].groupby('issue_bucket_clean').size()
            issue_analysis['Improved'] = issue_analysis['Issue Bucket'].map(issue_improved_counts).fillna(0).astype(int)
            issue_analysis['Regressed'] = issue_analysis['Issue Bucket'].map(issue_regressed_counts).fillna(0).astype(int)
        else:
            # For "Any Row" methodology, recalculate
            improved_list = []
            regressed_list = []
            for issue in issue_analysis['Issue Bucket']:
                if issue in issue_to_queries:
                    queries = issue_to_queries[issue]
                    query_data = merged_df_clean[merged_df_clean['query'].isin(queries)]
                    improved_list.append((query_data['ndcg_delta'] > 0).sum())
                    regressed_list.append((query_data['ndcg_delta'] < 0).sum())
                else:
                    improved_list.append(0)
                    regressed_list.append(0)
            issue_analysis['Improved'] = improved_list
            issue_analysis['Regressed'] = regressed_list
        
        issue_analysis['Win Rate'] = (issue_analysis['Improved'] / issue_analysis['Query Count'] * 100).round(1)
        issue_analysis = issue_analysis.sort_values('Lift', ascending=True)
        
        # Initialize session state for issue bucket selection
        if 'selected_issue_bucket' not in st.session_state:
            st.session_state.selected_issue_bucket = None
        
        # Quick stats cards
        st.markdown("### Quick Stats")
        st.caption("💡 Click any card to see details for that issue bucket")
        
        winners = issue_analysis[issue_analysis['Lift'] > 0].sort_values('Lift', ascending=False)
        losers = issue_analysis[issue_analysis['Lift'] <= 0].sort_values('Lift', ascending=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**🏆 Top Winner**")
            if len(winners) > 0:
                top = winners.iloc[0]
                if st.button(f"**{top['Issue Bucket']}**\nLift: {top['Lift']:+.4f}\n{int(top['Query Count']):,} queries", 
                            key="top_winner", use_container_width=True):
                    st.session_state.selected_issue_bucket = top['Issue Bucket']
        with col2:
            st.markdown("**📊 Biggest Volume**")
            biggest = issue_analysis.loc[issue_analysis['Query Count'].idxmax()]
            if st.button(f"**{biggest['Issue Bucket']}**\n{int(biggest['Query Count']):,} queries\nLift: {biggest['Lift']:+.4f}", 
                        key="biggest_volume", use_container_width=True):
                st.session_state.selected_issue_bucket = biggest['Issue Bucket']
        with col3:
            st.markdown("**⚠️ Worst Performer**")
            if len(losers) > 0:
                worst = losers.iloc[0]
                if st.button(f"**{worst['Issue Bucket']}**\nLift: {worst['Lift']:+.4f}\n{int(worst['Query Count']):,} queries", 
                            key="worst_performer", use_container_width=True):
                    st.session_state.selected_issue_bucket = worst['Issue Bucket']
        
        # Show selected bucket details
        if st.session_state.selected_issue_bucket:
            st.markdown("---")
            bucket = st.session_state.selected_issue_bucket
            bucket_data = issue_analysis[issue_analysis['Issue Bucket'] == bucket]
            if len(bucket_data) > 0:
                bucket_data = bucket_data.iloc[0]
                if methodology == "First Row Only (Legacy)":
                    bucket_queries = valid_issue_data[valid_issue_data['issue_bucket_clean'] == bucket]
                else:
                    # For "Any Row" methodology
                    bucket_queries = merged_df_clean[merged_df_clean['query'].isin(issue_to_queries.get(bucket, set()))]
                
                st.markdown(f"### 🔍 Deep Dive: {bucket}")
                
                col_a, col_b, col_c, col_d = st.columns(4)
                with col_a:
                    st.metric("Total Queries", f"{int(bucket_data['Query Count']):,}")
                with col_b:
                    st.metric("Lift", f"{bucket_data['Lift']:+.4f}")
                with col_c:
                    st.metric("✅ Improved", f"{int(bucket_data['Improved']):,}")
                with col_d:
                    st.metric("❌ Regressed", f"{int(bucket_data['Regressed']):,}")
                
                # Tabs for different views
                tab1, tab2, tab3 = st.tabs(["📈 Distribution", "✅ Improved Queries", "❌ Regressed Queries"])
                
                with tab1:
                    fig_dist = px.histogram(bucket_queries, x='ndcg_delta', nbins=30, 
                                           title=f"Lift Distribution for {bucket}")
                    fig_dist.add_vline(x=0, line_dash="dash", line_color="red")
                    st.plotly_chart(fig_dist, use_container_width=True)
                
                with tab2:
                    improved_q = bucket_queries[bucket_queries['ndcg_delta'] > 0].sort_values('ndcg_delta', ascending=False)
                    st.dataframe(improved_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].head(50).rename(
                        columns={'ndcg_prod': 'Prod', 'ndcg_sparky': 'Sparky', 'ndcg_delta': 'Lift'}
                    ), use_container_width=True, hide_index=True)
                    csv_improved = improved_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].to_csv(index=False)
                    st.download_button("📥 Download All Improved", csv_improved, f"improved_{bucket}.csv", "text/csv", key=f"dl_imp_{bucket}")
                
                with tab3:
                    regressed_q = bucket_queries[bucket_queries['ndcg_delta'] < 0].sort_values('ndcg_delta', ascending=True)
                    st.dataframe(regressed_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].head(50).rename(
                        columns={'ndcg_prod': 'Prod', 'ndcg_sparky': 'Sparky', 'ndcg_delta': 'Lift'}
                    ), use_container_width=True, hide_index=True)
                    csv_regressed = regressed_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].to_csv(index=False)
                    st.download_button("📥 Download All Regressed", csv_regressed, f"regressed_{bucket}.csv", "text/csv", key=f"dl_reg_{bucket}")
                
                if st.button("❌ Close Deep Dive", key="close_issue_deepdive"):
                    st.session_state.selected_issue_bucket = None
                    st.rerun()
                
                st.markdown("---")
        
        # Horizontal bar chart with click instruction
        st.markdown("### NDCG Lift by Issue Bucket")
        st.caption("💡 Select an issue bucket from the dropdown below to see all queries")
        
        # Dropdown to select issue bucket
        selected_from_chart = st.selectbox(
            "Select Issue Bucket to explore:",
            options=["-- Select --"] + issue_analysis['Issue Bucket'].tolist(),
            key="issue_dropdown"
        )
        
        if selected_from_chart != "-- Select --":
            st.session_state.selected_issue_bucket = selected_from_chart
            st.rerun()
        
        colors = ['#28a745' if x > 0 else '#dc3545' for x in issue_analysis['Lift']]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=issue_analysis['Issue Bucket'],
            x=issue_analysis['Lift'],
            orientation='h',
            marker_color=colors,
            text=[f"{x:+.3f} ({int(c)}q, {wr}% win)" for x, c, wr in zip(issue_analysis['Lift'], issue_analysis['Query Count'], issue_analysis['Win Rate'])],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Lift: %{x:+.4f}<br>Queries: %{customdata[0]}<br>Win Rate: %{customdata[1]}%<extra></extra>',
            customdata=list(zip(issue_analysis['Query Count'], issue_analysis['Win Rate']))
        ))
        
        fig.update_layout(
            title="NDCG Lift by Issue Bucket (Sparky - Prod)",
            xaxis_title="NDCG Lift",
            yaxis_title="Issue Bucket",
            height=600,
            xaxis_range=[-0.05, 0.40]
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Distribution visualization
        st.markdown("### Distribution of Improvements by Issue Bucket (Violin Plot)")
        violin_data = []
        for issue in issue_analysis['Issue Bucket']:
            if methodology == "First Row Only (Legacy)":
                issue_data = valid_issue_data[valid_issue_data['issue_bucket_clean'] == issue]
            else:
                issue_data = merged_df_clean[merged_df_clean['query'].isin(issue_to_queries.get(issue, set()))]
            for delta in issue_data['ndcg_delta'].dropna():
                violin_data.append({'Issue Bucket': issue, 'Improvement': delta})
        
        if violin_data:
            violin_df = pd.DataFrame(violin_data)
            fig_violin = px.violin(
                violin_df,
                x='Issue Bucket',
                y='Improvement',
                title="Distribution of Sparky Improvements by Issue Bucket",
                box=True
            )
            fig_violin.update_layout(height=500, xaxis_tickangle=-45)
            fig_violin.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig_violin, use_container_width=True)
        
        # Expandable sections for each issue bucket with download buttons
        st.markdown("### Detailed Analysis by Issue Bucket")
        st.info("💡 Click on any issue bucket below to see example queries and download ALL queries in that bucket")
        
        for idx, row in issue_analysis.iterrows():
            issue_bucket = row['Issue Bucket']
            lift = row['Lift']
            query_count = int(row['Query Count'])
            
            with st.expander(f"**{issue_bucket}** - Lift: {lift:+.4f} ({query_count:,} queries)", expanded=False):
                # Get all queries for this bucket
                if methodology == "First Row Only (Legacy)":
                    bucket_queries = valid_issue_data[valid_issue_data['issue_bucket_clean'] == issue_bucket][
                        ['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta', 'intent_buckets_clean']
                    ].copy()
                else:
                    bucket_queries = merged_df_clean[merged_df_clean['query'].isin(issue_to_queries.get(issue_bucket, set()))][
                        ['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta', 'intent_buckets_clean']
                    ].copy()
                bucket_queries.columns = ['query', 'prod_ndcg', 'sparky_ndcg', 'delta', 'intent_bucket']
                bucket_queries = bucket_queries.sort_values('delta', ascending=False)
                
                # Download button for all queries in this bucket
                csv_data = bucket_queries.to_csv(index=False)
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**{query_count:,} total queries** in this bucket")
                with col2:
                    st.download_button(
                        label=f"📥 Download All ({query_count:,})",
                        data=csv_data,
                        file_name=f"queries_{issue_bucket.replace(' ', '_').lower()}.csv",
                        mime="text/csv",
                        key=f"download_{issue_bucket}_{methodology[:5]}"
                    )
                
                # Show preview table
                st.markdown("**Preview (top 20 queries by delta):**")
                st.dataframe(bucket_queries.head(20), use_container_width=True, hide_index=True)
                
                # Improved queries - use pre-allocated examples
                improved = bucket_queries[bucket_queries['delta'] > 0]
                improved_examples = allocated_queries['issue_buckets_improved'].get(issue_bucket, [])
                if improved_examples and len(improved) > 0:
                    st.markdown(f"**✅ IMPROVED QUERIES** ({len(improved):,} queries, Avg improvement: {improved['delta'].mean():+.4f})")
                    for i, q in enumerate(improved_examples, 1):
                        q_rows = bucket_queries[bucket_queries['query'] == q]
                        if len(q_rows) > 0:
                            q_row = q_rows.iloc[0]
                            st.markdown(f"{i}. `{q}` - Lift: {q_row['delta']:+.4f}")
                        else:
                            st.markdown(f"{i}. `{q}`")
                
                # Regressed queries - use pre-allocated examples
                regressed = bucket_queries[bucket_queries['delta'] < 0]
                regressed_examples = allocated_queries['issue_buckets_regressed'].get(issue_bucket, [])
                if regressed_examples and len(regressed) > 0:
                    st.markdown(f"**❌ REGRESSED QUERIES** ({len(regressed):,} queries, Avg regression: {regressed['delta'].mean():+.4f})")
                    for i, q in enumerate(regressed_examples, 1):
                        q_rows = bucket_queries[bucket_queries['query'] == q]
                        if len(q_rows) > 0:
                            q_row = q_rows.iloc[0]
                            st.markdown(f"{i}. `{q}` - Lift: {q_row['delta']:+.4f}")
                        else:
                            st.markdown(f"{i}. `{q}`")
    
    # ====== OTHER ATTRIBUTE MISMATCH BREAKDOWN ======
    st.markdown("---")
    st.markdown("### 🔍 Other Attribute Mismatch - Breakdown by Attribute Type")
    st.info("""
    The "Other Attribute Mismatch" issue bucket contains various attribute mismatches. 
    This analysis categorizes them into sub-types based on keyword patterns in the queries.
    """)
    
    # Get all queries with "Other Attribute mismatch"
    oam_queries_prod = prod_df[prod_df['issue_bucket'] == 'Other Attribute mismatch']['query'].unique()
    oam_queries_sparky = sparky_df[sparky_df['issue_bucket'] == 'Other Attribute mismatch']['query'].unique()
    all_oam_queries = set(oam_queries_prod) | set(oam_queries_sparky)
    
    def categorize_oam_query(query):
        """Categorize an Other Attribute Mismatch query into sub-types based on keywords"""
        q_lower = str(query).lower()
        
        # Dietary / Ingredient
        dietary_keywords = ['organic', 'gluten', 'vegan', 'dairy', 'sugar free', 'low sodium', 'calorie', 
                          'fat free', 'non-gmo', 'keto', 'paleo', 'kosher', 'halal', 'lactose',
                          'protein', 'fiber', 'vitamin', 'natural', 'artificial', 'preservative']
        if any(kw in q_lower for kw in dietary_keywords):
            return 'Dietary / Ingredient'
        
        # Material / Finish
        material_keywords = ['cotton', 'leather', 'wood', 'metal', 'plastic', 'steel', 'aluminum',
                           'stainless', 'chrome', 'brass', 'copper', 'silk', 'wool', 'linen',
                           'velvet', 'suede', 'matte', 'glossy', 'finish', 'fabric', 'polyester',
                           'nylon', 'ceramic', 'glass', 'bamboo', 'foam', 'rubber']
        if any(kw in q_lower for kw in material_keywords):
            return 'Material / Finish'
        
        # Feature / Spec
        feature_keywords = ['watt', 'volt', 'amp', 'inch', 'speed', 'adjustable', 'portable',
                          'wireless', 'bluetooth', 'usb', 'hdmi', 'led', 'lcd', 'hd', '4k',
                          'waterproof', 'rechargeable', 'battery', 'cordless', 'remote',
                          'timer', 'programmable', 'automatic', 'manual', 'digital', 'analog']
        if any(kw in q_lower for kw in feature_keywords):
            return 'Feature / Spec'
        
        # Compatibility / Fitment
        compat_keywords = ['compatible', 'fits', 'for', 'replacement', 'universal', 'adapter',
                          'mount', 'connector', 'attachment', 'accessory', 'part number']
        if any(kw in q_lower for kw in compat_keywords):
            return 'Compatibility / Fitment'
        
        # Style / Design
        style_keywords = ['style', 'design', 'modern', 'vintage', 'classic', 'contemporary',
                         'traditional', 'rustic', 'minimalist', 'bohemian', 'pattern', 'print',
                         'striped', 'solid', 'floral', 'geometric']
        if any(kw in q_lower for kw in style_keywords):
            return 'Style / Design'
        
        # Capacity / Quantity
        capacity_keywords = ['oz', 'lb', 'gallon', 'liter', 'quart', 'cup', 'pack', 'count',
                           'piece', 'set of', 'pair', 'dozen', 'capacity', 'volume']
        if any(kw in q_lower for kw in capacity_keywords):
            return 'Capacity / Quantity'
        
        return 'Other / Unclassified'
    
    # Categorize all OAM queries
    oam_categories = {}
    oam_query_details = []
    
    for query in all_oam_queries:
        category = categorize_oam_query(query)
        if category not in oam_categories:
            oam_categories[category] = []
        oam_categories[category].append(query)
        
        # Get NDCG data for this query
        if query in merged_df_clean['query'].values:
            row = merged_df_clean[merged_df_clean['query'] == query].iloc[0]
            oam_query_details.append({
                'Query': query,
                'Category': category,
                'Prod NDCG': row['ndcg_prod'],
                'Sparky NDCG': row['ndcg_sparky'],
                'Lift': row['ndcg_delta']
            })
    
    # Create summary table
    total_oam = len(all_oam_queries)
    oam_summary = []
    for category, queries in sorted(oam_categories.items(), key=lambda x: -len(x[1])):
        count = len(queries)
        pct = count / total_oam * 100 if total_oam > 0 else 0
        
        # Calculate average lift for queries in this category that are in merged_df_clean
        category_lifts = [d['Lift'] for d in oam_query_details if d['Category'] == category]
        avg_lift = sum(category_lifts) / len(category_lifts) if category_lifts else 0
        
        oam_summary.append({
            'Category': category,
            'Flagged Queries': count,
            '% of OAM': f"{pct:.1f}%",
            'Avg Lift': f"{avg_lift:+.4f}"
        })
    
    oam_summary_df = pd.DataFrame(oam_summary)
    
    st.markdown(f"**Total 'Other Attribute Mismatch' queries: {total_oam:,}**")
    st.dataframe(oam_summary_df, use_container_width=True, hide_index=True)
    
    # Expandable sections for each category
    st.markdown("#### Explore by Category")
    for category, queries in sorted(oam_categories.items(), key=lambda x: -len(x[1])):
        with st.expander(f"**{category}** ({len(queries):,} queries)"):
            # Get query details for this category
            cat_details = [d for d in oam_query_details if d['Category'] == category]
            if cat_details:
                cat_df = pd.DataFrame(cat_details).sort_values('Lift', ascending=False)
                st.dataframe(cat_df[['Query', 'Prod NDCG', 'Sparky NDCG', 'Lift']].head(20), use_container_width=True, hide_index=True)
                
                csv = cat_df.to_csv(index=False)
                st.download_button(
                    f"📥 Download all {len(cat_df):,} queries",
                    csv,
                    f"oam_{category.replace(' ', '_').replace('/', '_').lower()}.csv",
                    "text/csv",
                    key=f"oam_download_{category}"
                )
            else:
                st.write("No NDCG data available for these queries")
                st.write("Sample queries:")
                for q in queries[:10]:
                    st.markdown(f"- `{q}`")

# SECTION 4: TAIL RESCUE ANALYSIS
elif selected_section == "Tail Rescue Analysis":
    st.header("🎯 Tail Rescue Analysis")
    
    st.markdown("""
    **Key Insight**: Sparky is a "tail rescuer" - it dramatically improves worst-performing queries 
    but may slightly regress high-performing ones. Click any band below to explore queries.
    """)
    
    # Create NDCG bands
    def get_ndcg_band(ndcg):
        if pd.isna(ndcg):
            return 'Unknown'
        if ndcg < 0.2:
            return '[0.0-0.2]'
        elif ndcg < 0.4:
            return '[0.2-0.4]'
        elif ndcg < 0.6:
            return '[0.4-0.6]'
        elif ndcg < 0.8:
            return '[0.6-0.8]'
        else:
            return '[0.8-1.0]'
    
    merged_df_clean['prod_band'] = merged_df_clean['ndcg_prod'].apply(get_ndcg_band)
    
    # Add improved/regressed counts
    tail_analysis = merged_df_clean.groupby('prod_band').agg({
        'query': 'count',
        'ndcg_delta': 'mean'
    }).reset_index()
    tail_analysis.columns = ['Prod NDCG Band', 'Query Count', 'Mean Lift']
    
    improved_by_band = merged_df_clean[merged_df_clean['ndcg_delta'] > 0].groupby('prod_band').size()
    regressed_by_band = merged_df_clean[merged_df_clean['ndcg_delta'] < 0].groupby('prod_band').size()
    tail_analysis['Improved'] = tail_analysis['Prod NDCG Band'].map(improved_by_band).fillna(0).astype(int)
    tail_analysis['Regressed'] = tail_analysis['Prod NDCG Band'].map(regressed_by_band).fillna(0).astype(int)
    tail_analysis['Win Rate'] = (tail_analysis['Improved'] / tail_analysis['Query Count'] * 100).round(1)
    
    tail_analysis = tail_analysis[tail_analysis['Prod NDCG Band'] != 'Unknown'].sort_values('Prod NDCG Band')
    
    # Initialize session state
    if 'selected_band' not in st.session_state:
        st.session_state.selected_band = None
    
    # Band cards - clickable
    st.markdown("### 📊 NDCG Bands Overview")
    st.caption("💡 Click any band to see detailed queries")
    
    cols = st.columns(len(tail_analysis))
    for i, (_, row) in enumerate(tail_analysis.iterrows()):
        with cols[i]:
            color = "🟢" if row['Mean Lift'] > 0 else "🔴"
            btn_label = f"{color} {row['Prod NDCG Band']}\n{row['Mean Lift']:+.4f} lift\n{int(row['Query Count']):,}q | {row['Win Rate']}% win"
            if st.button(btn_label, key=f"band_{row['Prod NDCG Band']}", use_container_width=True):
                st.session_state.selected_band = row['Prod NDCG Band']
    
    # Show selected band details
    if st.session_state.selected_band:
        st.markdown("---")
        band = st.session_state.selected_band
        band_data = tail_analysis[tail_analysis['Prod NDCG Band'] == band].iloc[0]
        band_queries = merged_df_clean[merged_df_clean['prod_band'] == band]
        
        st.markdown(f"### 🔍 Deep Dive: {band} Band")
        
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("Total Queries", f"{int(band_data['Query Count']):,}")
        with col_b:
            st.metric("Mean Lift", f"{band_data['Mean Lift']:+.4f}")
        with col_c:
            st.metric("✅ Improved", f"{int(band_data['Improved']):,}")
        with col_d:
            st.metric("❌ Regressed", f"{int(band_data['Regressed']):,}")
        
        # Tabs
        tab1, tab2, tab3 = st.tabs(["📈 Distribution", "✅ Most Improved", "❌ Most Regressed"])
        
        with tab1:
            fig_dist = px.histogram(band_queries, x='ndcg_delta', nbins=30, 
                                   title=f"Lift Distribution for {band}")
            fig_dist.add_vline(x=0, line_dash="dash", line_color="red")
            st.plotly_chart(fig_dist, use_container_width=True)
        
        with tab2:
            improved_q = band_queries[band_queries['ndcg_delta'] > 0].sort_values('ndcg_delta', ascending=False)
            st.dataframe(improved_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].head(50).rename(
                columns={'ndcg_prod': 'Prod', 'ndcg_sparky': 'Sparky', 'ndcg_delta': 'Lift'}
            ), use_container_width=True, hide_index=True)
            csv_data = improved_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].to_csv(index=False)
            st.download_button("📥 Download All Improved", csv_data, f"improved_{band}.csv", "text/csv")
        
        with tab3:
            regressed_q = band_queries[band_queries['ndcg_delta'] < 0].sort_values('ndcg_delta', ascending=True)
            st.dataframe(regressed_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].head(50).rename(
                columns={'ndcg_prod': 'Prod', 'ndcg_sparky': 'Sparky', 'ndcg_delta': 'Lift'}
            ), use_container_width=True, hide_index=True)
            csv_data = regressed_q[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta']].to_csv(index=False)
            st.download_button("📥 Download All Regressed", csv_data, f"regressed_{band}.csv", "text/csv")
        
        if st.button("❌ Close Deep Dive", key="close_band_deepdive"):
            st.session_state.selected_band = None
            st.rerun()
        
        st.markdown("---")
    
    # Bar chart
    st.markdown("### Mean Improvement by Prod NDCG Band")
    colors = ['#28a745' if x > 0 else '#dc3545' for x in tail_analysis['Mean Lift']]
    
    fig = go.Figure(data=go.Bar(
        x=tail_analysis['Prod NDCG Band'],
        y=tail_analysis['Mean Lift'],
        marker_color=colors,
        text=[f"{x:+.3f}<br>({int(c)}q, {wr}% win)" for x, c, wr in zip(tail_analysis['Mean Lift'], tail_analysis['Query Count'], tail_analysis['Win Rate'])],
        textposition='outside'
    ))
    
    fig.update_layout(
        title="Mean NDCG Improvement by Prod NDCG Band",
        xaxis_title="Prod NDCG Band",
        yaxis_title="Mean NDCG Improvement (Sparky - Prod)",
        height=500
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Distribution histogram
    st.markdown("### Distribution of Prod NDCG Scores by Band")
    fig_hist = make_subplots(rows=1, cols=len(tail_analysis), subplot_titles=tail_analysis['Prod NDCG Band'].tolist())
    
    for i, band in enumerate(tail_analysis['Prod NDCG Band'], 1):
        band_data = merged_df_clean[merged_df_clean['prod_band'] == band]['ndcg_prod']
        fig_hist.add_trace(
            go.Histogram(x=band_data, nbinsx=20, name=band),
            row=1, col=i
        )
    
    fig_hist.update_layout(height=400, showlegend=False)
    st.plotly_chart(fig_hist, use_container_width=True)
    
    # Analysis for each band
    st.markdown("### Detailed Analysis by Band")
    st.info("💡 Click on any band below to see details and download ALL queries in that band")
    
    for band in tail_analysis['Prod NDCG Band']:
        band_data = merged_df_clean[merged_df_clean['prod_band'] == band]
        if len(band_data) > 0:
            mean_lift = band_data['ndcg_delta'].mean()
            count = len(band_data)
            
            band_label = {
                '[0.0-0.2]': 'WORST PERFORMERS',
                '[0.2-0.4]': 'POOR PERFORMERS',
                '[0.4-0.6]': 'AVERAGE PERFORMERS',
                '[0.6-0.8]': 'GOOD PERFORMERS',
                '[0.8-1.0]': 'BEST PERFORMERS'
            }.get(band, band)
            
            with st.expander(f"**{band} {band_label}**: Sparky gives {mean_lift:+.4f} lift, {count:,} queries", expanded=False):
                # Get all queries for this band
                band_queries = band_data[
                    ['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta', 'issue_bucket_clean', 'intent_buckets_clean']
                ].copy()
                band_queries.columns = ['query', 'prod_ndcg', 'sparky_ndcg', 'delta', 'issue_bucket', 'intent_bucket']
                band_queries = band_queries.sort_values('delta', ascending=False)
                
                # Download button
                csv_data = band_queries.to_csv(index=False)
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**{count:,} total queries** in this band")
                with col2:
                    st.download_button(
                        label=f"📥 Download All ({count:,})",
                        data=csv_data,
                        file_name=f"queries_band_{band.replace('[', '').replace(']', '').replace('-', '_')}.csv",
                        mime="text/csv",
                        key=f"download_band_{band}"
                    )
                
                # Show preview table
                st.markdown("**Preview (top 20 queries by delta):**")
                st.dataframe(band_queries.head(20), use_container_width=True, hide_index=True)
                
                # Use pre-allocated queries for examples
                improved_examples = allocated_queries['tail_rescue'].get(band, [])
                st.markdown("**Example Improved Queries:**")
                for i, q in enumerate(improved_examples, 1):
                    q_rows = band_queries[band_queries['query'] == q]
                    if len(q_rows) > 0:
                        q_row = q_rows.iloc[0]
                        st.markdown(f"{i}. `{q}` - Lift: {q_row['delta']:+.4f}")
                    else:
                        st.markdown(f"{i}. `{q}`")
    
    st.markdown("### Key Insight")
    worst_lift = tail_analysis[tail_analysis['Prod NDCG Band'] == '[0.0-0.2]']['Mean Lift'].values[0] if '[0.0-0.2]' in tail_analysis['Prod NDCG Band'].values else 0
    best_lift = tail_analysis[tail_analysis['Prod NDCG Band'] == '[0.8-1.0]']['Mean Lift'].values[0] if '[0.8-1.0]' in tail_analysis['Prod NDCG Band'].values else 0
    st.info(f"**Sparky is a TAIL RESCUER**: +{worst_lift:.3f} for worst performers, but {best_lift:+.3f} for best performers (AVOID high-performers)")

# SECTION 6: EXECUTIVE SUMMARY
elif selected_section == "Executive Summary":
    st.header("📊 Executive Summary")
    
    st.markdown("""
    **This section provides a high-level overview of key findings, decision points, and takeaways from the analysis.**
    Use the notes section at the bottom to capture feedback and action items from presentations.
    """)
    
    # ========================================
    # KEY METRICS OVERVIEW
    # ========================================
    st.markdown("---")
    st.markdown("## 🎯 Overall Performance Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Prod NDCG", f"{canonical_prod_ndcg:.4f}")
    with col2:
        st.metric("Sparky NDCG", f"{canonical_sparky_ndcg:.4f}")
    with col3:
        st.metric("Overall Lift", f"{canonical_lift:+.4f}", f"{canonical_lift/canonical_prod_ndcg*100:+.2f}%")
    with col4:
        st.metric("Queries Analyzed", f"{canonical_query_count:,}")
    
    # Win/loss breakdown
    sparky_wins = (merged_df_clean['ndcg_delta'] > 0).sum()
    prod_wins = (merged_df_clean['ndcg_delta'] < 0).sum()
    ties = (merged_df_clean['ndcg_delta'] == 0).sum()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Sparky Wins", f"{sparky_wins:,}", f"{sparky_wins/canonical_query_count*100:.1f}%")
    with col2:
        st.metric("Prod Wins", f"{prod_wins:,}", f"{prod_wins/canonical_query_count*100:.1f}%")
    with col3:
        st.metric("Ties", f"{ties:,}", f"{ties/canonical_query_count*100:.1f}%")
    
    # ========================================
    # KEY DECISION POINTS & TAKEAWAYS
    # ========================================
    st.markdown("---")
    st.markdown("## 💡 Key Decision Points & Takeaways")
    
    # Calculate top performing categories
    valid_issue_data = merged_df_clean[merged_df_clean['issue_bucket_clean'].notna()].copy()
    valid_intent_data = merged_df_clean[merged_df_clean['intent_buckets_clean'].notna()].copy()
    
    # Top issue buckets by lift
    issue_perf = valid_issue_data.groupby('issue_bucket_clean').agg({
        'ndcg_delta': ['mean', 'count', 'sum']
    }).reset_index()
    issue_perf.columns = ['Issue', 'Avg Lift', 'Query Count', 'Total Lift']
    issue_perf = issue_perf.sort_values('Total Lift', ascending=False)
    
    # Top intent buckets by lift
    intent_perf = valid_intent_data.groupby('intent_buckets_clean').agg({
        'ndcg_delta': ['mean', 'count', 'sum']
    }).reset_index()
    intent_perf.columns = ['Intent', 'Avg Lift', 'Query Count', 'Total Lift']
    intent_perf = intent_perf.sort_values('Total Lift', ascending=False)
    
    # Determine overall winner
    overall_winner = "🟢 Sparky" if canonical_lift > 0 else "🔴 Prod" if canonical_lift < 0 else "⚪ Tie"
    
    # Key takeaways
    st.markdown("### 1. Overall Performance")
    if canonical_lift > 0.01:
        st.success(f"""
        **✅ Sparky outperforms Prod** with an overall lift of **+{canonical_lift:.4f}** ({canonical_lift/canonical_prod_ndcg*100:+.2f}%).
        - Sparky wins **{sparky_wins:,} queries** ({sparky_wins/canonical_query_count*100:.1f}%)
        - Prod wins **{prod_wins:,} queries** ({prod_wins/canonical_query_count*100:.1f}%)
        """)
    elif canonical_lift < -0.01:
        st.error(f"""
        **❌ Prod outperforms Sparky** with Sparky showing a loss of **{canonical_lift:.4f}** ({canonical_lift/canonical_prod_ndcg*100:.2f}%).
        - Prod wins **{prod_wins:,} queries** ({prod_wins/canonical_query_count*100:.1f}%)
        - Sparky wins **{sparky_wins:,} queries** ({sparky_wins/canonical_query_count*100:.1f}%)
        """)
    else:
        st.info(f"""
        **⚪ Performance is roughly equivalent** with a lift of **{canonical_lift:+.4f}**.
        - Sparky wins **{sparky_wins:,} queries**
        - Prod wins **{prod_wins:,} queries**
        """)
    
    # Top 3 categories where Sparky wins
    st.markdown("### 2. Top Categories Where Sparky Wins")
    sparky_top_issues = issue_perf[issue_perf['Total Lift'] > 0].head(3)
    sparky_top_intents = intent_perf[intent_perf['Total Lift'] > 0].head(3)
    
    if len(sparky_top_issues) > 0 or len(sparky_top_intents) > 0:
        col1, col2 = st.columns(2)
        with col1:
            if len(sparky_top_issues) > 0:
                st.markdown("**Issue Buckets:**")
                for idx, row in sparky_top_issues.iterrows():
                    st.markdown(f"  • **{row['Issue']}**: +{row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries, {row['Total Lift']:+.2f} total impact)")
        with col2:
            if len(sparky_top_intents) > 0:
                st.markdown("**Intent Buckets:**")
                for idx, row in sparky_top_intents.iterrows():
                    st.markdown(f"  • **{row['Intent']}**: +{row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries, {row['Total Lift']:+.2f} total impact)")
    else:
        st.info("No categories where Sparky shows significant wins.")
    
    # Top 3 categories where Prod wins
    st.markdown("### 3. Top Categories Where Prod Wins")
    prod_top_issues = issue_perf[issue_perf['Total Lift'] < 0].sort_values('Total Lift', ascending=True).head(3)
    prod_top_intents = intent_perf[intent_perf['Total Lift'] < 0].sort_values('Total Lift', ascending=True).head(3)
    
    if len(prod_top_issues) > 0 or len(prod_top_intents) > 0:
        col1, col2 = st.columns(2)
        with col1:
            if len(prod_top_issues) > 0:
                st.markdown("**Issue Buckets:**")
                for idx, row in prod_top_issues.iterrows():
                    st.markdown(f"  • **{row['Issue']}**: {row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries, {row['Total Lift']:.2f} total impact)")
        with col2:
            if len(prod_top_intents) > 0:
                st.markdown("**Intent Buckets:**")
                for idx, row in prod_top_intents.iterrows():
                    st.markdown(f"  • **{row['Intent']}**: {row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries, {row['Total Lift']:.2f} total impact)")
    else:
        st.info("No categories where Prod shows significant wins.")
    
    # Tail rescue analysis
    st.markdown("### 4. Tail Rescue Analysis")
    tail_analysis = merged_df_clean.copy()
    tail_analysis['Prod NDCG Band'] = pd.cut(
        tail_analysis['ndcg_prod'],
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=['[0.0-0.2]', '[0.2-0.4]', '[0.4-0.6]', '[0.6-0.8]', '[0.8-1.0]']
    )
    tail_lift = tail_analysis.groupby('Prod NDCG Band')['ndcg_delta'].mean()
    
    worst_lift = tail_lift.iloc[0] if len(tail_lift) > 0 else 0
    best_lift = tail_lift.iloc[-1] if len(tail_lift) > 0 else 0
    
    if worst_lift > 0.01 and best_lift < 0.01:
        st.success(f"""
        **✅ Sparky is a Tail Rescuer**: 
        - Helps worst performers: **+{worst_lift:.4f}** lift for queries with Prod NDCG < 0.2
        - Minimal impact on best performers: **{best_lift:+.4f}** lift for queries with Prod NDCG > 0.8
        - **Recommendation**: Route low-performing queries to Sparky, keep high-performing queries on Prod
        """)
    else:
        st.info(f"""
        **Tail Performance**: 
        - Worst performers (Prod NDCG < 0.2): **{worst_lift:+.4f}** lift
        - Best performers (Prod NDCG > 0.8): **{best_lift:+.4f}** lift
        """)

    # ========================================
    # PROPOSED ROUTING POLICY (INTENT CLASSIFIER)
    # ========================================
    st.markdown("### 5. Proposed Routing Policy (Intent Classifier)")
    st.info("""
    **Recommendation**: Add a lightweight top-level intent classifier at query-time.
    
    **Routing rule**: If the query’s intent is in a selected “Sparky-intents” allowlist → **route to Sparky**; otherwise → **route to Prod**.
    """)

    # Default allowlist: intents with the highest positive volume-weighted impact
    intent_allowlist_default = intent_perf[intent_perf['Total Lift'] > 0].head(8)['Intent'].tolist()
    all_intents_sorted = intent_perf['Intent'].tolist()
    sparky_intent_allowlist = st.multiselect(
        "Intents to route to Sparky (allowlist)",
        options=all_intents_sorted,
        default=intent_allowlist_default,
        help="Default picks are the highest positive volume-weighted intents (Total Lift). Adjust based on business rules and risk tolerance."
    )

    st.markdown("**Policy (readable form):**")
    if sparky_intent_allowlist:
        st.markdown(f"- **If intent ∈** {', '.join([f'`{i}`' for i in sparky_intent_allowlist])} → **Sparky**")
        st.markdown("- **Else** → **Prod**")
    else:
        st.warning("Allowlist is empty. This would route all traffic to Prod.")
    
    # ========================================
    # NOTES & FEEDBACK CAPTURE
    # ========================================
    st.markdown("---")
    st.markdown("## 📝 Notes & Feedback")
    st.markdown("Use this section to capture key discussion points, feedback, and action items from presentations.")
    
    # Initialize session state for notes
    if 'executive_notes' not in st.session_state:
        st.session_state.executive_notes = ""
    if 'executive_feedback' not in st.session_state:
        st.session_state.executive_feedback = ""
    if 'action_items' not in st.session_state:
        st.session_state.action_items = ""
    
    # Notes sections
    st.markdown("### Key Discussion Points & Notes")
    notes = st.text_area(
        "Capture important discussion points, questions, or observations:",
        value=st.session_state.executive_notes,
        height=150,
        key="notes_input",
        placeholder="Enter notes from the presentation or discussion..."
    )
    st.session_state.executive_notes = notes
    
    st.markdown("### Feedback & Concerns")
    feedback = st.text_area(
        "Capture feedback, concerns, or questions raised:",
        value=st.session_state.executive_feedback,
        height=150,
        key="feedback_input",
        placeholder="Enter feedback from stakeholders..."
    )
    st.session_state.executive_feedback = feedback
    
    st.markdown("### Action Items")
    action_items = st.text_area(
        "List action items and next steps:",
        value=st.session_state.action_items,
        height=150,
        key="action_items_input",
        placeholder="Enter action items and next steps..."
    )
    st.session_state.action_items = action_items
    
    # ========================================
    # EMAIL GENERATION
    # ========================================
    st.markdown("---")
    st.markdown("## 📧 Generate Summary Email")
    
    # Email recipient input
    email_recipients = st.text_input(
        "Email Recipients (comma-separated):",
        placeholder="email1@example.com, email2@example.com",
        key="email_recipients"
    )
    
    # Generate email content
    if st.button("📧 Generate Email Content", type="primary"):
        # Build email content
        email_subject = f"Search Analysis Executive Summary - {datetime.now().strftime('%Y-%m-%d')}"
        
        email_body = f"""Subject: {email_subject}

SEARCH ANALYSIS EXECUTIVE SUMMARY
Date: {datetime.now().strftime('%B %d, %Y')}

OVERALL PERFORMANCE
-------------------
• Prod NDCG: {canonical_prod_ndcg:.4f}
• Sparky NDCG: {canonical_sparky_ndcg:.4f}
• Overall Lift: {canonical_lift:+.4f} ({canonical_lift/canonical_prod_ndcg*100:+.2f}%)
• Queries Analyzed: {canonical_query_count:,}
• Sparky Wins: {sparky_wins:,} ({sparky_wins/canonical_query_count*100:.1f}%)
• Prod Wins: {prod_wins:,} ({prod_wins/canonical_query_count*100:.1f}%)
• Ties: {ties:,} ({ties/canonical_query_count*100:.1f}%)

KEY TAKEAWAYS
-------------
"""
        
        if canonical_lift > 0.01:
            email_body += f"✅ Sparky outperforms Prod with an overall lift of +{canonical_lift:.4f} ({canonical_lift/canonical_prod_ndcg*100:+.2f}%)\n"
        elif canonical_lift < -0.01:
            email_body += f"❌ Prod outperforms Sparky (Sparky shows a loss of {canonical_lift:.4f})\n"
        else:
            email_body += f"⚪ Performance is roughly equivalent (lift: {canonical_lift:+.4f})\n"
        
        email_body += "\nTOP CATEGORIES WHERE SPARKY WINS:\n"
        if len(sparky_top_issues) > 0:
            email_body += "Issue Buckets:\n"
            for idx, row in sparky_top_issues.iterrows():
                email_body += f"  • {row['Issue']}: +{row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries)\n"
        if len(sparky_top_intents) > 0:
            email_body += "Intent Buckets:\n"
            for idx, row in sparky_top_intents.iterrows():
                email_body += f"  • {row['Intent']}: +{row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries)\n"
        
        email_body += "\nTOP CATEGORIES WHERE PROD WINS:\n"
        if len(prod_top_issues) > 0:
            email_body += "Issue Buckets:\n"
            for idx, row in prod_top_issues.iterrows():
                email_body += f"  • {row['Issue']}: {row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries)\n"
        if len(prod_top_intents) > 0:
            email_body += "Intent Buckets:\n"
            for idx, row in prod_top_intents.iterrows():
                email_body += f"  • {row['Intent']}: {row['Avg Lift']:.4f} avg lift ({int(row['Query Count']):,} queries)\n"
        
        if notes or feedback or action_items:
            email_body += "\n\nNOTES & FEEDBACK\n"
            email_body += "-----------------\n"
            if notes:
                email_body += f"\nKEY DISCUSSION POINTS:\n{notes}\n"
            if feedback:
                email_body += f"\nFEEDBACK & CONCERNS:\n{feedback}\n"
            if action_items:
                email_body += f"\nACTION ITEMS:\n{action_items}\n"
        
        email_body += f"\n\n---\nGenerated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        
        # Display email content
        st.markdown("### Email Content Preview")
        st.text_area("Email Body:", value=email_body, height=400, key="email_preview")
        
        # Download email as text file
        st.download_button(
            "📥 Download Email as Text File",
            email_body,
            f"executive_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            "text/plain",
            key="download_email"
        )
        
        # Copy to clipboard helper
        st.info("💡 **Tip**: Copy the email content above and paste it into your email client. Use the download button to save a copy.")
        
        # Mailto link (for desktop email clients)
        if email_recipients:
            recipients_clean = email_recipients.replace(" ", "").replace(",", ";")
            subject_encoded = email_subject.replace(" ", "%20")
            body_encoded = email_body.replace("\n", "%0A").replace(" ", "%20")
            mailto_link = f"mailto:{recipients_clean}?subject={subject_encoded}&body={body_encoded}"
            st.markdown(f"### 📧 Quick Email Link")
            st.markdown(f"[Open in Email Client]({mailto_link})")
            st.caption("Click the link above to open your default email client with the summary pre-filled.")

# SECTION 8: Q&A WITH CLAUDE
elif selected_section == "Q&A with Claude":
    st.header("💬 Q&A with Claude API")
    
    # Check for API key
    has_env_key = 'ANTHROPIC_API_KEY' in os.environ and os.environ['ANTHROPIC_API_KEY']
    
    if has_env_key:
        st.success("✅ Anthropic API key detected from environment")
        api_key = None
    else:
        api_key = st.text_input("Enter your Anthropic API Key", type="password")
        if api_key:
            os.environ['ANTHROPIC_API_KEY'] = api_key
            has_env_key = True
    
    # Model selector
    model_options = {
        "Claude Opus 4.1": "claude-opus-4-1-20250805",
        "Claude Sonnet 4": "claude-sonnet-4-20250514",
        "Claude Opus 4": "claude-opus-4-20250514"
    }
    selected_model = st.selectbox("Select Claude Model", list(model_options.keys()), index=0)
    model_name = model_options[selected_model]
    
    # Suggested questions
    st.markdown("### Suggested Questions (Click to Ask)")
    
    suggested_questions = [
        "Why do negation queries fail with Sparky?",
        "Which issue buckets see the biggest wins?",
        "What's the tail rescue effect? Which queries benefit?",
        "How does Sparky perform by intent type?",
        "Which queries should I route to Sparky?"
    ]
    
    # Initialize session state for question input
    if 'qa_question_text' not in st.session_state:
        st.session_state.qa_question_text = ""
    if 'auto_ask_question' not in st.session_state:
        st.session_state.auto_ask_question = None
    
    # Create buttons for suggested questions - use a more compact layout
    st.markdown("#### Click any question below to ask it:")
    # Use fewer columns for better button visibility
    num_cols = min(3, len(suggested_questions))
    cols = st.columns(num_cols)
    for i, q in enumerate(suggested_questions):
        col_idx = i % num_cols
        with cols[col_idx]:
            if st.button(q, key=f"suggest_btn_{i}", use_container_width=True):
                st.session_state.qa_question_text = q
                st.session_state.auto_ask_question = q
                st.rerun()
    
    st.markdown("---")
    st.markdown("#### Or type your own question:")
    
    # Text area - directly controlled by session state
    question = st.text_area(
        "Your question:", 
        value=st.session_state.qa_question_text, 
        height=100, 
        key="qa_input_area",
        placeholder="Type your question here or click one of the suggested questions above..."
    )
    
    # Sync typed text back to session state
    if question != st.session_state.qa_question_text:
        st.session_state.qa_question_text = question
        st.session_state.auto_ask_question = None  # Clear auto-ask if user types
    
    # Ask button
    ask_button = st.button("Ask Question", type="primary")
    
    # Determine which question to use - prioritize auto-ask if set
    question_to_ask = st.session_state.auto_ask_question if st.session_state.auto_ask_question else question
    
    # Check if we should ask (either button clicked or auto-ask triggered)
    should_ask = ask_button or (st.session_state.auto_ask_question is not None and question_to_ask.strip() != "")
    
    if should_ask:
        # Use the question to ask (either from auto-ask or text area)
        final_question = question_to_ask
        # Clear the auto-ask flag after using it
        if st.session_state.auto_ask_question:
            st.session_state.auto_ask_question = None
        if not final_question or not final_question.strip():
            st.warning("Please enter a question first")
        elif not has_env_key and not api_key:
            st.error("Please provide an Anthropic API key either in the input field above or set the ANTHROPIC_API_KEY environment variable")
        else:
            try:
                client = Anthropic() if has_env_key else Anthropic(api_key=api_key)
                
                # Prepare data summary (handle NaN values)
                data_summary = {
                    'total_queries': len(merged_df_clean),
                    'avg_prod_ndcg': float(merged_df_clean['ndcg_prod'].mean()),
                    'avg_sparky_ndcg': float(merged_df_clean['ndcg_sparky'].mean()),
                    'improvement': float(merged_df_clean['ndcg_delta'].mean()),
                }
                
                # Issue buckets - ONLY use categories from CSV classifier
                valid_issue_df = merged_df_clean[merged_df_clean['issue_bucket_clean'].notna()]
                issue_buckets_data = valid_issue_df.groupby('issue_bucket_clean')['ndcg_delta'].mean().dropna().head(10)
                data_summary['issue_buckets'] = issue_buckets_data.to_dict()
                
                # Intent buckets - ONLY use categories from CSV classifier
                valid_intent_df = merged_df_clean[merged_df_clean['intent_buckets_clean'].notna()]
                intent_buckets_data = valid_intent_df.groupby('intent_buckets_clean')['ndcg_delta'].mean().dropna().head(10)
                data_summary['intent_buckets'] = intent_buckets_data.to_dict()
                
                # Top winners and losers (get unique examples)
                top_winners_df = merged_df_clean.nlargest(10, 'ndcg_delta')[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta', 'issue_bucket_clean']]
                data_summary['top_winners'] = top_winners_df.to_dict('records')
                
                top_losers_df = merged_df_clean.nsmallest(10, 'ndcg_delta')[['query', 'ndcg_prod', 'ndcg_sparky', 'ndcg_delta', 'issue_bucket_clean']]
                data_summary['top_losers'] = top_losers_df.to_dict('records')
                
                prompt = f"""You are analyzing search evaluation data comparing Prod vs Sparky systems.

Data Summary:
- Total queries: {data_summary['total_queries']}
- Average Prod NDCG: {data_summary['avg_prod_ndcg']:.4f}
- Average Sparky NDCG: {data_summary['avg_sparky_ndcg']:.4f}
- Average improvement: {data_summary['improvement']:.4f}

Top Issue Buckets by Lift:
{json.dumps(data_summary['issue_buckets'], indent=2)}

Top Intent Buckets by Lift:
{json.dumps(data_summary['intent_buckets'], indent=2)}

Top 5 Winning Queries:
{json.dumps(data_summary['top_winners'][:5], indent=2)}

Top 5 Losing Queries:
{json.dumps(data_summary['top_losers'][:5], indent=2)}

User Question: {final_question}

Please provide a detailed analysis with specific examples from the data. Include 5+ real example queries and exact numbers."""

                # Check cache
                cache_key = hashlib.md5(f"{final_question}_{model_name}".encode()).hexdigest()
                cache_key_str = f"claude_response_{cache_key}"
                cached_response = st.session_state.get(cache_key_str)
                
                if cached_response:
                    st.info("⚡ Using cached response (instant!)")
                    st.markdown("### Answer:")
                    st.markdown(cached_response)
                else:
                    with st.spinner("Analyzing with Claude..."):
                        message = client.messages.create(
                            model=model_name,
                            max_tokens=2000,
                            messages=[{"role": "user", "content": prompt}]
                        )
                        
                        response = message.content[0].text
                        st.session_state[cache_key_str] = response
                        
                        st.markdown("### Answer:")
                        st.markdown(response)
                        st.caption("💾 Response cached - future identical questions will be instant!")
                        
            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Make sure you have a valid Anthropic API key and the anthropic package is installed.")
