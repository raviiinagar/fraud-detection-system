"""Analytics Router - Model info and feature importance"""
from fastapi import APIRouter, Request
from app.core.feature_engineering import FEATURE_COLUMNS

router = APIRouter()

@router.get("/models/info", summary="Get model information and feature list")
async def model_info(request: Request):
    registry = request.app.state.model_registry
    return {
        "models": [
            {"name": "Random Forest", "type": "Ensemble Classifier", "weight": 0.35,
             "strength": "High recall, catches most fraud cases"},
            {"name": "XGBoost", "type": "Gradient Boosting", "weight": 0.45,
             "strength": "High precision, low false positives"},
            {"name": "Isolation Forest", "type": "Anomaly Detection", "weight": 0.20,
             "strength": "Detects novel/unseen fraud patterns"},
        ],
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "ensemble_strategy": "Weighted average (RF=0.35, XGB=0.45, IF=0.20)"
    }
