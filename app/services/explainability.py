"""
SHAP Explainability Service
Explains WHY a transaction was flagged as fraud.
Returns top contributing features for each prediction.
"""
import logging
import numpy as np
import pandas as pd
import shap
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


FEATURE_DESCRIPTIONS = {
    "suspicious_pattern":             "TRANSFER/CASH_OUT with account fully drained",
    "orig_balance_mismatch":          "Sender balance change doesn't match amount",
    "dest_balance_mismatch":          "Receiver balance change doesn't match amount",
    "orig_account_drained":           "Sender account was completely emptied",
    "amount_to_orig_balance_ratio":   "Amount is a large % of sender's balance",
    "is_dest_zero_after":             "Receiver balance is zero after transaction",
    "is_orig_zero_after":             "Sender balance is zero after transaction",
    "amount_log":                     "Transaction amount (log scale)",
    "amount":                         "Raw transaction amount",
    "is_transfer":                    "Transaction type is TRANSFER",
    "is_cash_out":                    "Transaction type is CASH_OUT",
    "balance_change_orig":            "How much sender's balance changed",
    "balance_change_dest":            "How much receiver's balance changed",
    "orig_drain_pct":                 "Percentage of sender's balance drained",
    "amount_to_dest_balance_ratio":   "Amount vs receiver's existing balance",
    "old_balance_orig":               "Sender's balance before transaction",
    "new_balance_orig":               "Sender's balance after transaction",
    "old_balance_dest":               "Receiver's balance before transaction",
    "new_balance_dest":               "Receiver's balance after transaction",
    "type_encoded":                   "Transaction type (encoded)",
    "is_dest_zero_before":            "Receiver had zero balance before transaction",
    "amount_category":                "Amount size category (low/mid/high/critical)",
}


class ExplainabilityService:
    """Generates SHAP-based explanations for fraud predictions."""

    def __init__(self):
        self._rf_explainer = None
        self._xgb_explainer = None
        self._ready = False

    def initialize(self, model_registry):
        """Build SHAP explainers from loaded models."""
        try:
            logger.info("🔍 Initializing SHAP explainers...")
            self._rf_explainer = shap.TreeExplainer(model_registry.rf_model)
            self._xgb_explainer = shap.TreeExplainer(model_registry.xgb_model)
            self._ready = True
            logger.info("✅ SHAP explainers ready")
        except Exception as e:
            logger.warning(f"SHAP initialization failed: {e}")
            self._ready = False

    def explain(
        self,
        feature_df: pd.DataFrame,
        model_registry,
        top_n: int = 5
    ) -> Dict[str, Any]:
        """
        Generate SHAP explanation for a single transaction.
        Returns top N features driving the fraud/legit decision.
        """
        if not self._ready:
            return {"error": "Explainability service not initialized"}

        feature_columns = model_registry.feature_columns
        X = feature_df[feature_columns]
        X_scaled = pd.DataFrame(
            model_registry.scaler.transform(X),
            columns=feature_columns
        )

        # ── Random Forest SHAP ───────────────────────────────────────────────
        # RF returns shape (n_samples, n_features, n_classes) → take class 1 (fraud)
        rf_shap_raw = np.array(self._rf_explainer.shap_values(X_scaled))
        if rf_shap_raw.ndim == 3:
            # shape: (n_samples, n_features, 2) → fraud class → (n_features,)
            rf_shap_fraud = rf_shap_raw[0, :, 1]
        elif rf_shap_raw.ndim == 2:
            # shape: (n_samples, n_features) → (n_features,)
            rf_shap_fraud = rf_shap_raw[0]
        else:
            rf_shap_fraud = rf_shap_raw.flatten()[:len(feature_columns)]

        # ── XGBoost SHAP ─────────────────────────────────────────────────────
        # XGB returns shape (n_samples, n_features) → take first sample
        xgb_shap_raw = np.array(self._xgb_explainer.shap_values(X_scaled))
        if xgb_shap_raw.ndim == 3:
            xgb_shap_fraud = xgb_shap_raw[0, :, 1]
        elif xgb_shap_raw.ndim == 2:
            xgb_shap_fraud = xgb_shap_raw[0]
        else:
            xgb_shap_fraud = xgb_shap_raw.flatten()[:len(feature_columns)]

        # ── Weighted ensemble SHAP (RF=0.35, XGB=0.45) ──────────────────────
        combined_shap = 0.35 * rf_shap_fraud + 0.45 * xgb_shap_fraud

        # ── Build feature impact list ────────────────────────────────────────
        feature_impacts = []
        for i, col in enumerate(feature_columns):
            feature_impacts.append({
                "feature": col,
                "description": FEATURE_DESCRIPTIONS.get(col, col),
                "shap_value": round(float(combined_shap[i]), 4),
                "feature_value": float(X.iloc[0][col]),
                "direction": "↑ fraud" if combined_shap[i] > 0 else "↓ legit"
            })

        # Sort by absolute impact, take top N
        feature_impacts.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        top_features = feature_impacts[:top_n]

        fraud_drivers = [f["feature"] for f in top_features if f["shap_value"] > 0]
        legit_drivers = [f["feature"] for f in top_features if f["shap_value"] < 0]

        return {
            "top_features": top_features,
            "fraud_drivers": fraud_drivers,
            "legit_drivers": legit_drivers,
            "explanation_summary": _build_summary(top_features),
            "model_used": "Weighted ensemble (RF 35% + XGBoost 45%)"
        }


def _build_summary(top_features: List[Dict]) -> str:
    """Generate a human-readable explanation string."""
    fraud_signals = [f for f in top_features if f["shap_value"] > 0]
    if not fraud_signals:
        return "No strong fraud signals detected in top features."
    top = fraud_signals[0]
    others = len(fraud_signals) - 1
    summary = f"Primary fraud signal: {top['description']}."
    if others > 0:
        summary += f" Supported by {others} additional suspicious indicator(s)."
    return summary


# Singleton instance
explainability_service = ExplainabilityService()
