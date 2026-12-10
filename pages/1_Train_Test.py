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
            ["Classification", "Regression"],
            index=0 if is_classification else 1,
            horizontal=True,
        )

    st.write("")

    # Step 3: Target Distribution & Training Side-by-Side or Clean Sections
    col_dist, col_train = st.columns([1, 1], gap="large")

    with col_dist:
        with st.container(border=True):
            st.markdown("#### 📊 Target Distribution")
            fig1, ax1 = plt.subplots(figsize=(6, 3.6))
            fig1.patch.set_facecolor("#FFFFFF")
            ax1.set_facecolor("#F8FAFC")
            ax1.spines["top"].set_visible(False)
            ax1.spines["right"].set_visible(False)
            ax1.grid(axis="y", linestyle="--", alpha=0.4)

            if task_type == "Classification":
                counts = y_raw.value_counts()
                bars = ax1.bar(counts.index.astype(str), counts.values, color="#2563EB", width=0.5, edgecolor="none")
                ax1.set_title(f"Distribution of '{target_col}' Classes", fontsize=11, fontweight="bold", pad=10)
                ax1.set_ylabel("Count")
                for bar in bars:
                    height = bar.get_height()
                    ax1.annotate(f"{int(height)}", xy=(bar.get_x() + bar.get_width() / 2, height),
                                 xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
            else:
                ax1.hist(y_raw, bins=20, color="#2563EB", edgecolor="#FFFFFF", alpha=0.9)
                ax1.set_title(f"Distribution of '{target_col}' Values", fontsize=11, fontweight="bold", pad=10)
                ax1.set_ylabel("Frequency")
            ax1.set_xlabel(target_col)
            plt.tight_layout()
            st.pyplot(fig1)

    with col_train:
        with st.container(border=True):
            st.markdown("#### 🚀 Train & Evaluate")
            st.write(f"**Selected Features ({len(feature_cols)}):** `{', '.join(feature_cols[:6])}{'...' if len(feature_cols) > 6 else ''}`")

            if len(feature_cols) == 0:
                st.warning("⚠️ Please keep at least one feature column to train the model.")
            else:
                train_clicked = st.button("🚀 Start Training Model", type="primary", use_container_width=True)

                if train_clicked:
                    with st.spinner("Training Random Forest Pipeline..."):
                        X = df_clean[feature_cols].copy()

                        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
                        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

                        for c in cat_cols:
                            X[c] = X[c].astype(str)

                        numeric_transformer = Pipeline(steps=[
                            ("imputer", SimpleImputer(strategy="median"))
                        ])

                        categorical_transformer = Pipeline(steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                        ])

                        preprocessor = ColumnTransformer(
                            transformers=[
                                ("num", numeric_transformer, num_cols),
                                ("cat", categorical_transformer, cat_cols),
                            ]
                        )

                        target_encoder = None
                        if task_type == "Classification":
                            target_encoder = LabelEncoder()
                            y = target_encoder.fit_transform(y_raw.astype(str))
                            model = RandomForestClassifier(n_estimators=100, random_state=42)
                        else:
                            y = pd.to_numeric(y_raw, errors="coerce")
                            model = RandomForestRegressor(n_estimators=100, random_state=42)

                        full_pipeline = Pipeline(steps=[
                            ("preprocessor", preprocessor),
                            ("model", model),
                        ])

                        full_pipeline.fit(X, y)
                        y_pred = full_pipeline.predict(X)

                        # Save locally and in buffer
                        model_bundle = {
                            "pipeline": full_pipeline,
                            "target_encoder": target_encoder,
                            "feature_columns": feature_cols,
                            "cat_columns": cat_cols,
                            "task_type": task_type,
                        }
                        joblib.dump(model_bundle, "trained_model.pkl")

                        buffer = io.BytesIO()
                        joblib.dump(model_bundle, buffer)
                        buffer.seek(0)

                        st.session_state["trained_bundle"] = model_bundle
                        st.session_state["trained_y"] = y
                        st.session_state["trained_y_pred"] = y_pred
                        st.session_state["trained_task"] = task_type
                        st.session_state["model_bytes"] = buffer.getvalue()

                if "trained_bundle" in st.session_state:
                    y = st.session_state["trained_y"]
                    y_pred = st.session_state["trained_y_pred"]
                    saved_task = st.session_state["trained_task"]

                    if saved_task == "Classification":
                        score = accuracy_score(y, y_pred)
                        st.success(f"✅ Training Complete! Accuracy: **{score * 100:.2f}%**")
                    else:
                        score = r2_score(y, y_pred)
                        st.success(f"✅ Training Complete! R² Score: **{score:.4f}**")

                    st.info("💾 Saved locally as `trained_model.pkl`")
                    st.download_button(
                        label="⬇️ Download trained_model.pkl",
                        data=st.session_state["model_bytes"],
                        file_name="trained_model.pkl",
                        mime="application/octet-stream",
                        use_container_width=True
                    )

    # Step 4: Predicted vs Actual Chart (Shown after training)
    if "trained_bundle" in st.session_state:
        st.write("")
        with st.container(border=True):
            st.markdown("#### 📈 Predicted vs Actual Comparison")
            y = st.session_state["trained_y"]
            y_pred = st.session_state["trained_y_pred"]
            saved_task = st.session_state["trained_task"]

            fig2, ax2 = plt.subplots(figsize=(8, 3.2))
            fig2.patch.set_facecolor("#FFFFFF")
            ax2.set_facecolor("#F8FAFC")
            ax2.spines["top"].set_visible(False)
            ax2.spines["right"].set_visible(False)
            ax2.grid(axis="y", linestyle="--", alpha=0.4)

            if saved_task == "Classification":
                comp_df = pd.DataFrame({
                    "Actual": pd.Series(y).value_counts(),
                    "Predicted": pd.Series(y_pred).value_counts(),
                }).fillna(0)
                comp_df.plot(kind="bar", ax=ax2, color=["#2563EB", "#F59E0B"], width=0.55)
                ax2.set_title("Distribution of Actual vs Predicted Classes", fontsize=11, fontweight="bold")
                ax2.set_xlabel("Class Index")
                ax2.set_ylabel("Count")
                plt.xticks(rotation=0)
            else:
                ax2.scatter(y, y_pred, alpha=0.7, color="#2563EB", edgecolors="white", s=50)
                ax2.plot([y.min(), y.max()], [y.min(), y.max()], color="#EF4444", linestyle="--", lw=2, label="Ideal Fit")
                ax2.set_title("Actual vs Predicted Values", fontsize=11, fontweight="bold")
                ax2.set_xlabel("Actual Values")
                ax2.set_ylabel("Predicted Values")
                ax2.legend()
            plt.tight_layout()
            st.pyplot(fig2)
