"""
Streamlit entry point (multipage app root).
Run with: streamlit run streamlit_app/Home.py
"""
import streamlit as st

from api_client import health, APIError
from config import settings

st.set_page_config(
    page_title="Fraud Detection UI",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Real-Time Fraud Detection")
st.caption(f"Streamlit UI over the FastAPI backend at `{settings.FRAUD_API_URL}`")

st.divider()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Backend status")
    try:
        data = health()
        status = data.get("status", "unknown")
        if status == "healthy":
            st.success(f"API is healthy — models loaded: {data.get('models_loaded')}")
        else:
            st.warning(f"API reports status: {status} (models_loaded={data.get('models_loaded')})")
        st.caption(f"Checked at {data.get('timestamp', 'n/a')}")
    except APIError as e:
        st.error(f"Cannot reach the API: {e}")
        st.info("Start the backend with: `uvicorn app.main:app --reload`")

with col2:
    st.subheader("Pages")
    st.markdown(
        """
- **Predict** — score a single transaction for fraud
- **Explain** — same as Predict, plus SHAP feature-level explanation
- **Batch Upload** — upload a CSV of transactions for bulk scoring
- **Live Kafka Feed** — watch the live `transactions` / `fraud-alerts` topics (requires Kafka running)
- **Model Info** — model weights and the 22-feature list

Use the sidebar to navigate between pages.
        """
    )

st.divider()
st.caption(
    "This UI is a pure HTTP client of the FastAPI backend — it does not import or modify "
    "any code under `app/`."
)
