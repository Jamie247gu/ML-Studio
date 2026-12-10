import hashlib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Batch Prediction | ML Studio",
    page_icon="🔮",
    layout="wide"
)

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
    st.caption("Train a model first, then upload CSV data.")

st.title("🔮 Batch Prediction from CSV")
st.caption("Use your session model and upload a CSV file.")

col1, col2 = st.columns(2, gap="large")

with col1:
    with st.container(border=True):
        st.markdown("#### 1️⃣ Trained Model")
        bundle = st.session_state.get("trained_bundle")

        if bundle is None:
            st.warning("Train a model on the Train & Test page first.")
        else:
            st.success("Model ready in your session.")

with col2:
    with st.container(border=True):
        st.markdown("#### 2️⃣ Upload Data for Prediction")
        data_file = st.file_uploader(
            "Upload CSV Data for Prediction",
            type=["csv"],
            label_visibility="collapsed"
        )

if bundle is not None and data_file is not None:

    pipeline = bundle["pipeline"]
    target_encoder = bundle["target_encoder"]
    feature_cols = bundle["feature_columns"]
    cat_cols = bundle["cat_columns"]
    task_type = bundle["task_type"]

    df_pred = pd.read_csv(data_file)

    result_key = (
        id(bundle),
        hashlib.sha256(data_file.getvalue()).hexdigest()
    )

    if st.session_state.get("prediction_key") != result_key:
        st.session_state.pop("pred_result_df", None)
        st.session_state["prediction_key"] = result_key

    m1, m2, m3 = st.columns(3)

    m1.metric("Model Status", "✅ Loaded")
    m2.metric("Task Type", task_type)
    m3.metric("Rows to Predict", f"{len(df_pred):,}")

    missing_cols = [
        c for c in feature_cols
        if c not in df_pred.columns
    ]

    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")

    else:
        with st.container(border=True):
            st.markdown("#### 3️⃣ Generate & Export Predictions")

            if st.button(
                "🚀 Run Batch Prediction",
                type="primary",
                use_container_width=True
            ):
                with st.spinner("Running inference..."):

                    X_new = df_pred[feature_cols].copy()

                    for c in cat_cols:
                        X_new[c] = X_new[c].astype(str)

                    preds = pipeline.predict(X_new)

                    if (
                        task_type == "Classification"
                        and target_encoder is not None
                    ):
                        preds = target_encoder.inverse_transform(preds)

                    result_df = df_pred.copy()
                    result_df["Prediction"] = preds

                    st.session_state["pred_result_df"] = result_df

            if "pred_result_df" in st.session_state:

                res_df = st.session_state["pred_result_df"]

                st.success("✅ Predictions completed!")

                st.dataframe(
                    res_df,
                    use_container_width=True
                )

                csv_bytes = res_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Predicted CSV",
                    data=csv_bytes,
                    file_name="predictions.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True
                )
