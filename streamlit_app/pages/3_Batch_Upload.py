"""CSV upload -> POST /api/v1/predict/batch"""
import pandas as pd
import streamlit as st

from api_client import predict_batch, APIError

st.set_page_config(page_title="Batch Upload — Fraud Detection", page_icon="📄", layout="wide")
st.title("📄 Batch Upload")
st.caption("Upload a CSV of transactions for bulk fraud scoring (chunked into groups of 100).")

REQUIRED_COLUMNS = [
    "transaction_type", "amount",
    "old_balance_orig", "new_balance_orig",
    "old_balance_dest", "new_balance_dest",
]
OPTIONAL_COLUMNS = ["transaction_id", "customer_id", "merchant_id"]
CHUNK_SIZE = 100

with st.expander("Expected CSV columns"):
    st.write("**Required:**", ", ".join(REQUIRED_COLUMNS))
    st.write("**Optional:**", ", ".join(OPTIONAL_COLUMNS))

uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Could not parse CSV: {e}")
        st.stop()

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"CSV is missing required column(s): {', '.join(missing)}")
        st.stop()

    st.write(f"Loaded **{len(df)}** rows.")
    st.dataframe(df.head(20), use_container_width=True)

    if st.button("Run batch analysis"):
        keep_cols = [c for c in REQUIRED_COLUMNS + OPTIONAL_COLUMNS if c in df.columns]
        records = df[keep_cols].to_dict(orient="records")

        all_results = []
        total_fraud = 0
        progress = st.progress(0.0)
        n_chunks = (len(records) + CHUNK_SIZE - 1) // CHUNK_SIZE

        for i in range(0, len(records), CHUNK_SIZE):
            chunk = records[i:i + CHUNK_SIZE]
            try:
                batch_result = predict_batch(chunk)
            except APIError as e:
                st.error(f"Batch chunk {i // CHUNK_SIZE + 1} failed: {e}")
                break
            all_results.extend(batch_result["results"])
            total_fraud += batch_result["fraud_detected"]
            progress.progress(min(1.0, (i + CHUNK_SIZE) / len(records)))

        if all_results:
            results_df = pd.json_normalize(all_results)

            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions analyzed", len(all_results))
            c2.metric("Fraud detected", total_fraud)
            c3.metric("Fraud rate", f"{total_fraud / len(all_results):.2%}")

            st.subheader("Results")
            st.dataframe(results_df, use_container_width=True, hide_index=True)

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download results as CSV", data=csv_bytes,
                file_name="fraud_batch_results.csv", mime="text/csv",
            )
