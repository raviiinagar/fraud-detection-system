"""Single transaction form -> POST /api/v1/predict"""
import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import predict, APIError
from ui_helpers import transaction_form, risk_badge

st.set_page_config(page_title="Predict — Fraud Detection", page_icon="🔎", layout="wide")
st.title("🔎 Predict")
st.caption("Submit a transaction for real-time fraud scoring.")

payload = transaction_form(key_prefix="predict")

if payload is not None:
    try:
        result = predict(payload)
    except APIError as e:
        st.error(str(e))
    else:
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Ensemble fraud score", f"{result['ensemble_fraud_score']:.4f}")
        with c2:
            st.write("**Risk level**")
            risk_badge(result["risk_level"])
        c3.metric("Processing time", f"{result['processing_time_ms']:.1f} ms")

        if result["is_fraud"]:
            st.error(result["recommendation"])
        else:
            st.success(result["recommendation"])

        st.subheader("Model scores")
        scores_df = pd.DataFrame(result["model_scores"])
        fig = px.bar(
            scores_df, x="model_name", y="fraud_probability", color="prediction",
            labels={"model_name": "Model", "fraud_probability": "Fraud probability"},
            range_y=[0, 1],
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(scores_df, use_container_width=True, hide_index=True)

        st.subheader("Fraud indicators")
        indicators = result["fraud_indicators"]
        for name, flag in indicators.items():
            st.checkbox(name.replace("_", " ").title(), value=flag, disabled=True, key=f"ind_{name}")
