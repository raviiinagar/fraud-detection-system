"""
Model Registry - Loads and manages all ML models
"""
import os
import pickle
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Loads, caches, and serves all fraud detection models."""

    def __init__(self):
        self.rf_model = None
        self.xgb_model = None
        self.if_model = None
        self.scaler = None
        self.feature_columns = None
        self._loaded = False

    def load_all_models(self):
        """Load all models from disk. Falls back to demo models if not found."""
        try:
            self._load_from_disk()
        except Exception as e:
            logger.warning(f"Could not load trained models: {e}")
            logger.info("Loading demo models for development...")
            self._load_demo_models()
        self._loaded = True

    def _load_from_disk(self):
        """Load serialized models from disk."""
        from app.core.config import settings

        with open(settings.RF_MODEL_PATH, "rb") as f:
            self.rf_model = pickle.load(f)

        with open(settings.XGB_MODEL_PATH, "rb") as f:
            self.xgb_model = pickle.load(f)

        with open(settings.IF_MODEL_PATH, "rb") as f:
            self.if_model = pickle.load(f)

        with open(settings.SCALER_PATH, "rb") as f:
            self.scaler = pickle.load(f)

        with open(settings.FEATURE_COLUMNS_PATH, "r") as f:
            self.feature_columns = json.load(f)

        logger.info(" Loaded trained models from disk")

    def _load_demo_models(self):
        """
        Load lightweight demo models using synthetic data.
        Replace with real trained models in production.
        """
        from sklearn.ensemble import RandomForestClassifier, IsolationForest
        import xgboost as xgb
        from app.core.feature_engineering import FEATURE_COLUMNS

        self.feature_columns = FEATURE_COLUMNS
        n_features = len(FEATURE_COLUMNS)

        # Generate minimal synthetic training data
        np.random.seed(42)
        n_samples = 500
        X = pd.DataFrame(np.random.randn(n_samples, n_features), columns=FEATURE_COLUMNS)
        # Simulate fraud patterns: high amount_ratio, balance mismatch
        y = np.zeros(n_samples)
        y[X.iloc[:, 9] > 1.5] = 1   # high amount_to_orig_balance_ratio → fraud
        y[X.iloc[:, 20] > 1.0] = 1  # suspicious_pattern → fraud

        self.scaler = StandardScaler()
        X_scaled = pd.DataFrame(self.scaler.fit_transform(X), columns=FEATURE_COLUMNS)

        # Random Forest
        self.rf_model = RandomForestClassifier(
            n_estimators=50, max_depth=6, random_state=42, class_weight="balanced"
        )
        self.rf_model.fit(X_scaled, y)

        # XGBoost
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=50, max_depth=4, learning_rate=0.1,
            scale_pos_weight=10, random_state=42, eval_metric="logloss",
            verbosity=0
        )
        self.xgb_model.fit(X_scaled, y)

        # Isolation Forest (unsupervised anomaly detection)
        self.if_model = IsolationForest(
            n_estimators=50, contamination=0.05, random_state=42
        )
        self.if_model.fit(X_scaled)

        logger.info(" Demo models initialized (train real models using scripts/train_models.py)")

    def predict(self, feature_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Run all models and return ensemble prediction.
        Returns fraud scores from all models + ensemble score.
        """
        if not self._loaded:
            raise RuntimeError("Models not loaded. Call load_all_models() first.")

        # Align columns
        X = feature_df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=self.feature_columns)

        # Random Forest
        rf_proba = self.rf_model.predict_proba(X_scaled)[0][1]

        # XGBoost
        xgb_proba = self.xgb_model.predict_proba(X_scaled)[0][1]

        # Isolation Forest (convert anomaly score to probability)
        if_score = self.if_model.decision_function(X_scaled)[0]
        if_proba = self._isolation_forest_to_proba(if_score)

        # Weighted ensemble
        from app.core.config import settings
        ensemble_score = (
            settings.WEIGHT_RF * rf_proba +
            settings.WEIGHT_XGB * xgb_proba +
            settings.WEIGHT_IF * if_proba
        )

        return {
            "rf_score": float(rf_proba),
            "xgb_score": float(xgb_proba),
            "if_score": float(if_proba),
            "ensemble_score": float(ensemble_score),
            "is_fraud": ensemble_score >= settings.ENSEMBLE_FRAUD_THRESHOLD
        }

    def _isolation_forest_to_proba(self, decision_score: float) -> float:
        """
        Convert Isolation Forest decision score to [0, 1] fraud probability.
        Negative scores indicate anomalies.
        """
        # Sigmoid transform: lower decision scores → higher fraud probability
        return float(1 / (1 + np.exp(5 * decision_score)))
