"""Live dashboard consuming the transactions/fraud-alerts Kafka topics."""
from collections import deque

import pandas as pd
import plotly.express as px
import streamlit as st

from config import settings
from kafka_reader import KafkaReader

st.set_page_config(page_title="Live Kafka Feed — Fraud Detection", page_icon="📡", layout="wide")
st.title("📡 Live Kafka Feed")
st.caption(
    f"Consuming `{settings.KAFKA_TOPIC_TRANSACTIONS}` and `{settings.KAFKA_TOPIC_FRAUD_ALERTS}` "
    f"from `{settings.KAFKA_BOOTSTRAP_SERVERS}`. Requires Kafka + `kafka/producer.py` (and optionally "
    f"`kafka/consumer.py`) to be running."
)

ROLLING_WINDOW = 200

if "kafka_reader" not in st.session_state:
    st.session_state.kafka_reader = KafkaReader(
        topics=[settings.KAFKA_TOPIC_TRANSACTIONS, settings.KAFKA_TOPIC_FRAUD_ALERTS]
    )
    st.session_state.kafka_reader.start()

if "kafka_rows" not in st.session_state:
    st.session_state.kafka_rows = deque(maxlen=ROLLING_WINDOW)
if "kafka_alerts" not in st.session_state:
    st.session_state.kafka_alerts = deque(maxlen=ROLLING_WINDOW)

reader: KafkaReader = st.session_state.kafka_reader


@st.fragment(run_every=2)
def live_feed():
    if reader.error:
        st.warning(f"⚠️ {reader.error} — the live feed is unavailable, but the rest of the app still works.")
        return
    if not reader.connected:
        st.info("Connecting to Kafka...")
        return

    for item in reader.drain():
        if item["topic"] == settings.KAFKA_TOPIC_TRANSACTIONS:
            st.session_state.kafka_rows.append(item["value"])
        elif item["topic"] == settings.KAFKA_TOPIC_FRAUD_ALERTS:
            st.session_state.kafka_alerts.append(item["value"])

    rows = list(st.session_state.kafka_rows)
    alerts = list(st.session_state.kafka_alerts)

    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions seen", len(rows))
    c2.metric("Fraud alerts", len(alerts))
    fraud_rate = (len(alerts) / len(rows)) if rows else 0.0
    c3.metric("Alert rate (rolling window)", f"{fraud_rate:.2%}")

    if alerts:
        st.subheader("🚨 Recent fraud alerts")
        alerts_df = pd.json_normalize(alerts)
        st.dataframe(alerts_df.tail(20), use_container_width=True, hide_index=True)

        if "fraud_score" in alerts_df.columns:
            fig = px.line(
                alerts_df.reset_index(), x="index", y="fraud_score",
                title="Fraud score over recent alerts",
                labels={"index": "Alert #", "fraud_score": "Fraud score"},
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No fraud alerts observed yet.")

    if rows:
        st.subheader("Recent transactions")
        tx_df = pd.json_normalize(rows)
        st.dataframe(tx_df.tail(20), use_container_width=True, hide_index=True)
    else:
        st.info("No transactions observed yet. Start `python kafka/producer.py` to generate a stream.")


live_feed()

if st.button("Clear rolling window"):
    st.session_state.kafka_rows.clear()
    st.session_state.kafka_alerts.clear()
    st.rerun()
