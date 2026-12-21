"""
Feature Engineering for Fraud Detection
Transforms raw transaction data into ML-ready features
"""
import numpy as np
import pandas as pd
from typing import Dict, Any
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Computes derived features from raw transaction data.
    All features are designed to be computable at inference time.
    """

    TRANSACTION_TYPE_MAP = {
        "PAYMENT": 0,
        "TRANSFER": 1,
        "CASH_OUT": 2,
        "CASH_IN": 3,
        "DEBIT": 4
    }

    def transform(self, transaction: Dict[str, Any]) -> pd.DataFrame:
        """Transform a single transaction dict into a feature DataFrame."""
        features = {}

        # 1. Raw numeric features
        amount = float(transaction["amount"])
        old_bal_orig = float(transaction["old_balance_orig"])
        new_bal_orig = float(transaction["new_balance_orig"])
        old_bal_dest = float(transaction["old_balance_dest"])
        new_bal_dest = float(transaction["new_balance_dest"])
        tx_type = transaction["transaction_type"]

        # 2. Transaction type encoding
        features["type_encoded"] = self.TRANSACTION_TYPE_MAP.get(tx_type, -1)

        # 3. Core amount features
        features["amount"] = amount
        features["amount_log"] = np.log1p(amount)

        # 4. Balance features
        features["old_balance_orig"] = old_bal_orig
        features["new_balance_orig"] = new_bal_orig
        features["old_balance_dest"] = old_bal_dest
        features["new_balance_dest"] = new_bal_dest

        # 5. Balance change features
        features["balance_change_orig"] = old_bal_orig - new_bal_orig
        features["balance_change_dest"] = new_bal_dest - old_bal_dest

        # 6. Balance ratio features (key fraud signals)
        features["amount_to_orig_balance_ratio"] = (
            amount / (old_bal_orig + 1e-9)
        )
        features["amount_to_dest_balance_ratio"] = (
            amount / (old_bal_dest + 1e-9)
        )

        # 7. Balance mismatch features (critical fraud indicator)
        # In legitimate transfers: balance_change_orig ≈ amount
        features["orig_balance_mismatch"] = abs(
            (old_bal_orig - new_bal_orig) - amount
        )
        features["dest_balance_mismatch"] = abs(
            (new_bal_dest - old_bal_dest) - amount
        )

        # 8. Zero balance flags
        features["is_orig_zero_after"] = int(new_bal_orig == 0)
        features["is_dest_zero_before"] = int(old_bal_dest == 0)
        features["is_dest_zero_after"] = int(new_bal_dest == 0)

        # 9. Account drain detection
        features["orig_account_drained"] = int(
            old_bal_orig > 0 and new_bal_orig == 0
        )
        features["orig_drain_pct"] = (
            (old_bal_orig - new_bal_orig) / (old_bal_orig + 1e-9)
        )

        # 10. High-risk transaction type flags
        features["is_transfer"] = int(tx_type == "TRANSFER")
        features["is_cash_out"] = int(tx_type == "CASH_OUT")

        # 11. Suspicious pattern: TRANSFER/CASH_OUT with full balance drain
        features["suspicious_pattern"] = int(
            tx_type in ("TRANSFER", "CASH_OUT") and new_bal_orig == 0
        )

        # 12. Amount category
        features["amount_category"] = self._categorize_amount(amount)

        return pd.DataFrame([features])

    def _categorize_amount(self, amount: float) -> int:
        """Bucket amounts into risk categories."""
        if amount < 1000:
            return 0  # Low
        elif amount < 10000:
            return 1  # Medium
        elif amount < 100000:
            return 2  # High
        else:
            return 3  # Very High

    def get_fraud_indicators(self, transaction: Dict[str, Any]) -> Dict[str, bool]:
        """Return human-readable fraud indicator flags."""
        amount = float(transaction["amount"])
        old_bal_orig = float(transaction["old_balance_orig"])
        new_bal_orig = float(transaction["new_balance_orig"])
        old_bal_dest = float(transaction["old_balance_dest"])
        new_bal_dest = float(transaction["new_balance_dest"])
        tx_type = transaction["transaction_type"]
        # A deposit adds to the sender's balance; every other type takes away from it
        expected_change = -amount if tx_type == "CASH_IN" else amount

        return {
            "high_amount": amount > 100_000,
            "balance_mismatch": abs((old_bal_orig - new_bal_orig) - expected_change) > 1.0,
            "unusual_transaction_type": tx_type in ("TRANSFER", "CASH_OUT"),
            "zero_destination_balance": new_bal_dest == 0 and old_bal_dest > 0,
            "large_balance_drain": (
                old_bal_orig > 0 and
                (old_bal_orig - new_bal_orig) / (old_bal_orig + 1e-9) > 0.9
            )
        }


FEATURE_COLUMNS = [
    "type_encoded", "amount", "amount_log",
    "old_balance_orig", "new_balance_orig",
    "old_balance_dest", "new_balance_dest",
    "balance_change_orig", "balance_change_dest",
    "amount_to_orig_balance_ratio", "amount_to_dest_balance_ratio",
    "orig_balance_mismatch", "dest_balance_mismatch",
    "is_orig_zero_after", "is_dest_zero_before", "is_dest_zero_after",
    "orig_account_drained", "orig_drain_pct",
    "is_transfer", "is_cash_out",
    "suspicious_pattern", "amount_category"
]
