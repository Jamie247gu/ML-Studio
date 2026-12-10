import streamlit as st

st.set_page_config(
    page_title="ML Studio | AutoML Workspace",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for clean UI cards and typography
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    .hero-box {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
    }
    .hero-box h1 {
        color: white !important;
        margin-bottom: 0.5rem;
        font-size: 2.2rem;
    }
    .hero-box p {
        color: #E0E7FF;
        font-size: 1.1rem;
        margin-bottom: 0;
    }
    .feature-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.5rem;
        height: 100%;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .feature-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    .badge {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1D4ED8;
        font-weight: 600;
        font-size: 0.8rem;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        margin-bottom: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar branding
with st.sidebar:
    st.markdown("### 🤖 ML Studio")
    st.caption("No-Code Machine Learning Pipeline")
    st.divider()
    st.info("💡 **Tip:** Start by uploading your CSV dataset in **Train & Test**, then generate predictions in **Predict**.")

# Hero Section
st.markdown("""
<div class="hero-box">
    <h1>🤖 ML Studio — AutoML Workspace</h1>
    <p>Upload any tabular CSV dataset, train intelligent models automatically, visualize performance, and run batch predictions in seconds.</p>
</div>
""", unsafe_allow_html=True)

# Workflow Cards
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("""
    <div class="feature-card">
        <span class="badge">STEP 1</span>
        <h3>🧪 Train & Test Model</h3>
        <p style="color: #475569;">
            Upload any CSV file (Classification or Regression). Automatically handles missing values, encodes text features, trains a Random Forest pipeline, compares Actual vs. Predicted charts, and exports <code>trained_model.pkl</code>.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    if st.button("Go to Train & Test ➡️", use_container_width=True, type="primary"):
        st.switch_page("pages/1_Train_Test.py")

with col2:
    st.markdown("""
    <div class="feature-card">
        <span class="badge">STEP 2</span>
        <h3>🔮 Batch Prediction</h3>
        <p style="color: #475569;">
            Load your saved <code>trained_model.pkl</code> along with any unseen CSV dataset. Instantly generate predictions with schema validation and download the final results as <code>predictions.csv</code>.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    if st.button("Go to Batch Predict ➡️", use_container_width=True):
        st.switch_page("pages/2_Predict.py")

st.divider()

# Supported Features Row
st.subheader("✨ Built-in Smart Capabilities")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Task Detection", "Auto", "Class / Reg")
c2.metric("Missing Data", "Handled", "Median / Mode")
c3.metric("Unknown Categories", "Safe", "Zero Crashes")
c4.metric("Export Formats", "PKL & CSV", "1-Click Download")
