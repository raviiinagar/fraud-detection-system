"""
Shared UI building blocks for the Predict and Explain pages —
both submit the same transaction shape to the API.
"""
from typing import Any, Dict, Optional

import streamlit as st

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]

RISK_COLORS = {
    "LOW": "green",
    "MEDIUM": "orange",
    "HIGH": "red",
    "CRITICAL": "red",
}


def transaction_form(key_prefix: str) -> Optional[Dict[str, Any]]:
    """Render the shared transaction input form. Returns the payload dict on submit, else None."""
    with st.form(key=f"{key_prefix}_form"):
        c1, c2 = st.columns(2)
        with c1:
            transaction_type = st.selectbox("Transaction type", TRANSACTION_TYPES, key=f"{key_prefix}_type")
            amount = st.number_input("Amount", min_value=0.01, value=1500.00, step=100.0, key=f"{key_prefix}_amount")
            customer_id = st.text_input("Customer ID (optional)", key=f"{key_prefix}_cust")
            merchant_id = st.text_input("Merchant ID (optional)", key=f"{key_prefix}_merch")
        with c2:
            old_balance_orig = st.number_input("Sender balance before", min_value=0.0, value=5000.00, key=f"{key_prefix}_obo")
            new_balance_orig = st.number_input("Sender balance after", min_value=0.0, value=3500.00, key=f"{key_prefix}_nbo")
            old_balance_dest = st.number_input("Receiver balance before", min_value=0.0, value=200.00, key=f"{key_prefix}_obd")
            new_balance_dest = st.number_input("Receiver balance after", min_value=0.0, value=1700.00, key=f"{key_prefix}_nbd")

        submitted = st.form_submit_button("Analyze transaction")

    if not submitted:
        return None

    payload = {
        "transaction_type": transaction_type,
        "amount": amount,
        "old_balance_orig": old_balance_orig,
        "new_balance_orig": new_balance_orig,
        "old_balance_dest": old_balance_dest,
        "new_balance_dest": new_balance_dest,
    }
    if customer_id:
        payload["customer_id"] = customer_id
    if merchant_id:
        payload["merchant_id"] = merchant_id
    return payload


def risk_badge(risk_level: str) -> None:
    color = RISK_COLORS.get(risk_level, "gray")
    st.markdown(f":{color}[**{risk_level}**]")
