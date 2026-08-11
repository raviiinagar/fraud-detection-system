"""Calls /api/v1/models/info, shows weights/features."""
import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import models_info, APIError

st.set_page_config(page_title="Model Info — Fraud Detection", page_icon="📊", layout="wide")
st.title("📊 Model Info")
st.caption("Ensemble composition and the full feature list used at inference time.")

try:
    info = models_info()
except APIError as e:
    st.error(str(e))
    st.stop()

models_df = pd.DataFrame(info["models"])

c1, c2 = st.columns([1, 1])
with c1:
    st.subheader("Ensemble weights")
    fig = px.pie(models_df, names="name", values="weight", hole=0.4)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(info.get("ensemble_strategy", ""))

with c2:
    st.subheader("Models")
    st.dataframe(models_df, use_container_width=True, hide_index=True)

st.divider()
st.subheader(f"Features ({info['feature_count']})")
features_df = pd.DataFrame({"feature": info["features"]})
st.dataframe(features_df, use_container_width=True, hide_index=True)
