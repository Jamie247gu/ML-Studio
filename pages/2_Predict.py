import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Batch Prediction | ML Studio", page_icon="🔮", layout="wide")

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
    st.markdown("### 🔮 Batch Inference")
    st.caption("Upload a trained .pkl model and new CSV data to generate predictions.")

st.title("🔮 Batch Prediction from CSV")
st.caption("Upload your trained model bundle and target CSV file to run predictions.")

# Upload Cards Side-by-Side
col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.markdown("#### 1️⃣ Upload Trained Model (`.pkl`)")
        model_file = st.file_uploader("Upload trained_model.pkl", type=["pkl"], label_visibility="collapsed")
        use_local = False
        if model_file is None and os.path.exists("trained_model.pkl"):
            use_local = st.checkbox("⚡ Use locally saved `trained_model.pkl`", value=True)

with col2:
    with st.container(border=True):
        st.markdown("#### 2️⃣ Upload Data for Prediction (`.csv`)")
        data_file = st.file_uploader("Upload CSV Data for Prediction", type=["csv"], label_visibility="collapsed")

active_model = model_file if model_file is not None else ("trained_model.pkl" if use_local else None)

if active_model is not None and data_file is not None:
    bundle = joblib.load(active_model)
    pipeline = bundle["pipeline"]
    target_encoder = bundle["target_encoder"]
    feature_cols = bundle["feature_columns"]
    cat_cols = bundle["cat_columns"]
    task_type = bundle["task_type"]

    df_pred = pd.read_csv(data_file)

    st.write("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Model Status", "✅ Loaded")
    m2.metric("Task Type", task_type)
    m3.metric("Rows to Predict", f"{len(df_pred):,}")

    st.write("")
    missing_cols = [c for c in feature_cols if c not in df_pred.columns]

    if missing_cols:
        st.error(f"❌ Missing required feature columns in the uploaded CSV: `{missing_cols}`")
    else:
        with st.container(border=True):
            st.markdown("#### 3️⃣ Generate & Export Predictions")
            if st.button("🚀 Run Batch Prediction", type="primary", use_container_width=True):
                with st.spinner("Running inference..."):
                    X_new = df_pred[feature_cols].copy()

                    for c in cat_cols:
                        X_new[c] = X_new[c].astype(str)

                    preds = pipeline.predict(X_new)

                    if task_type == "Classification" and target_encoder is not None:
                        preds = target_encoder.inverse_transform(preds)

                    result_df = df_pred.copy()
                    result_df["Prediction"] = preds

                    result_df.to_csv("predictions.csv", index=False)
                    st.session_state["pred_result_df"] = result_df

            if "pred_result_df" in st.session_state:
                res_df = st.session_state["pred_result_df"]
                st.success("✅ Predictions completed! Saved locally to `predictions.csv`.")
                st.dataframe(res_df, use_container_width=True)

                csv_bytes = res_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download Predicted CSV",
                    data=csv_bytes,
                    file_name="predictions.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )
