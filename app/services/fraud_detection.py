"""
Fraud Detection Service
Orchestrates the full prediction pipeline: features → models → response
"""
import time
import logging
from datetime import datetime, timezone
from typing import Dict, Any

from app.core.feature_engineering import FeatureEngineer
from app.core.model_registry import ModelRegistry
from app.schemas.transaction import (
    TransactionResponse, ModelScore, FraudIndicators, RiskLevel
)

logger = logging.getLogger(__name__)

feature_engineer = FeatureEngineer()


def get_risk_level(score: float) -> RiskLevel:
    """Map ensemble score to human-readable risk level."""
    if score < 0.3:
        return RiskLevel.LOW
    elif score < 0.5:
        return RiskLevel.MEDIUM
    elif score < 0.75:
        return RiskLevel.HIGH
    else:
        return RiskLevel.CRITICAL


def get_recommendation(risk_level: RiskLevel, indicators: Dict) -> str:
    """Generate action recommendation based on risk assessment."""
    if risk_level == RiskLevel.LOW:
        return "✅ Transaction approved. No suspicious activity detected."
    elif risk_level == RiskLevel.MEDIUM:
        flags = [k for k, v in indicators.items() if v]
        return f"⚠️ Review recommended. Suspicious signals: {', '.join(flags) or 'unusual pattern'}."
    elif risk_level == RiskLevel.HIGH:
        return "🚨 High fraud risk. Recommend step-up authentication or manual review."
    else:
        return "🛑 CRITICAL: Block transaction immediately and notify customer."


def get_model_confidence(proba: float) -> str:
    """Translate probability to human-readable confidence."""
    if proba < 0.3:
        return "HIGH (legitimate)"
    elif proba < 0.5:
        return "MEDIUM"
    elif proba < 0.75:
        return "HIGH (suspicious)"
    else:
        return "VERY HIGH (fraud)"


async def analyze_transaction(
    transaction_data: Dict[str, Any],
    model_registry: ModelRegistry
) -> TransactionResponse:
    """
    Full pipeline:
    1. Feature engineering
    2. Scale features
    3. Run all models
    4. Compute ensemble score
    5. Build response
    """
    start_time = time.perf_counter()

    # Step 1: Feature Engineering
    features_df = feature_engineer.transform(transaction_data)
    fraud_indicators = feature_engineer.get_fraud_indicators(transaction_data)

    # Step 2 & 3: Model Inference
    predictions = model_registry.predict(features_df)

    # Step 4: Build response
    ensemble_score = predictions["ensemble_score"]
    risk_level = get_risk_level(ensemble_score)

    model_scores = [
        ModelScore(
            model_name="Random Forest",
            fraud_probability=round(predictions["rf_score"], 4),
            prediction=predictions["rf_score"] >= 0.5,
            confidence=get_model_confidence(predictions["rf_score"])
        ),
        ModelScore(
            model_name="XGBoost",
            fraud_probability=round(predictions["xgb_score"], 4),
            prediction=predictions["xgb_score"] >= 0.5,
            confidence=get_model_confidence(predictions["xgb_score"])
        ),
        ModelScore(
            model_name="Isolation Forest",
            fraud_probability=round(predictions["if_score"], 4),
            prediction=predictions["if_score"] >= 0.5,
            confidence=get_model_confidence(predictions["if_score"])
        ),
    ]

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return TransactionResponse(
        transaction_id=transaction_data.get("transaction_id", "unknown"),
        timestamp=datetime.now(timezone.utc).isoformat(),
        is_fraud=predictions["is_fraud"],
        risk_level=risk_level,
        ensemble_fraud_score=round(ensemble_score, 4),
        model_scores=model_scores,
        fraud_indicators=FraudIndicators(**fraud_indicators),
        processing_time_ms=round(elapsed_ms, 2),
        recommendation=get_recommendation(risk_level, fraud_indicators)
    )
