"""Single transaction -> POST /api/v1/explain (SHAP)"""
import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import explain, APIError
from ui_helpers import transaction_form, risk_badge

st.set_page_config(page_title="Explain — Fraud Detection", page_icon="🧠", layout="wide")
st.title("🧠 Explain")
st.caption("Get a fraud prediction plus a SHAP-based explanation of the top contributing features.")

top_n = st.slider("Number of top features to show", min_value=3, max_value=15, value=5)

payload = transaction_form(key_prefix="explain")

if payload is not None:
    try:
        result = explain(payload, top_n=top_n)
    except APIError as e:
        st.error(str(e))
    else:
        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Ensemble fraud score", f"{result['ensemble_fraud_score']:.4f}")
        with c2:
            st.write("**Risk level**")
            risk_badge(result["risk_level"])

        if result["is_fraud"]:
            st.error(result["recommendation"])
        else:
            st.success(result["recommendation"])

        explanation = result.get("explanation", {})
        if "error" in explanation:
            st.warning(f"Explainability unavailable: {explanation['error']}")
        else:
            st.info(explanation.get("explanation_summary", ""))

            top_features = explanation.get("top_features", [])
            if top_features:
                df = pd.DataFrame(top_features)
                df["abs_impact"] = df["shap_value"].abs()
                df = df.sort_values("shap_value")
                fig = px.bar(
                    df, x="shap_value", y="feature", orientation="h",
                    color="direction",
                    hover_data=["description", "feature_value"],
                    labels={"shap_value": "SHAP value", "feature": "Feature"},
                    color_discrete_map={"↑ fraud": "red", "↓ legit": "green"},
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(
                    df[["feature", "description", "shap_value", "feature_value", "direction"]],
                    use_container_width=True, hide_index=True,
                )

            fc1, fc2 = st.columns(2)
            with fc1:
                st.write("**Fraud drivers**")
                st.write(explanation.get("fraud_drivers") or "None")
            with fc2:
                st.write("**Legit drivers**")
                st.write(explanation.get("legit_drivers") or "None")
