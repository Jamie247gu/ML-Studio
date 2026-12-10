import io
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
import streamlit as st

st.set_page_config(page_title="Train & Test | ML Studio", page_icon="🧪", layout="wide")

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        max-width: 1200px;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.03);
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### 🧪 Training Pipeline")
    st.caption("Configure your dataset, inspect target distribution, and export your trained model.")

st.title("🧪 Train & Test Machine Learning Model")
st.caption("Upload any CSV dataset to configure features, train a pipeline, and evaluate results.")

# Step 1: Upload
with st.container(border=True):
    st.markdown("#### 1️⃣ Upload Dataset")
    uploaded_file = st.file_uploader("Choose a CSV file for training", type=["csv"], label_visibility="collapsed")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Dataset KPI Summary Cards
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Rows", f"{df.shape[0]:,}")
    m2.metric("Total Columns", f"{df.shape[1]}")
    m3.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
    m4.metric("File Name", uploaded_file.name[:18] + ("..." if len(uploaded_file.name) > 18 else ""))

    st.write("")

    # Data Preview in Tabs
    tab_preview, tab_stats = st.tabs(["📋 Training Data Preview", "📈 Column Summary"])
    with tab_preview:
        st.dataframe(df.head(50), use_container_width=True)
    with tab_stats:
        summary_df = pd.DataFrame({
            "Data Type": df.dtypes.astype(str),
            "Non-Null Count": df.notnull().sum(),
            "Missing Values": df.isnull().sum(),
            "Unique Values": df.nunique()
        })
        st.dataframe(summary_df, use_container_width=True)

    st.write("")

    # Step 2: Configuration
    with st.container(border=True):
        st.markdown("#### 2️⃣ Model Configuration")
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            target_col = st.selectbox(
                "🎯 Select Target Column (What to predict)",
                df.columns,
                index=len(df.columns) - 1
            )
        with col2:
            available_features = [c for c in df.columns if c != target_col]
            drop_cols = st.multiselect(
                "🗑️ Columns to Ignore (e.g., ID, Name, Timestamp)",
                available_features,
                help="Select columns that should not be used as features during training."
            )

        df_clean = df.dropna(subset=[target_col]).copy()
        feature_cols = [c for c in available_features if c not in drop_cols]

        y_raw = df_clean[target_col]
        is_classification = (y_raw.dtype == "object") or (y_raw.nunique() <= 15)

        task_type = st.radio(
            "⚙️ Problem Type (Auto-detected)",
