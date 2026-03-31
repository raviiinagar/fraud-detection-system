"""
Explainability Router
POST /api/v1/explain  — returns SHAP-based explanation for a transaction
"""
from fastapi import APIRouter, Request, HTTPException
import logging

from app.schemas.transaction import TransactionRequest
from app.schemas.explain import ExplainRequest, ExplainResponse
from app.core.feature_engineering import FeatureEngineer
from app.services.explainability import explainability_service
from app.services.fraud_detection import analyze_transaction

router = APIRouter()
logger = logging.getLogger(__name__)
feature_engineer = FeatureEngineer()


@router.post(
    "/explain",
    response_model=ExplainResponse,
    summary="Explain why a transaction was flagged",
    description="""
    Submit a transaction to get a full fraud prediction **plus** a SHAP-based
    explanation of the top features driving the decision.

    Great for:
    - Compliance / right-to-explanation (GDPR)
    - Fraud analyst review
    - Understanding model behaviour
    """
)
async def explain_transaction(
    transaction: TransactionRequest,
    request: Request,
    top_n: int = 5
):
    """Predict fraud AND explain the decision with SHAP values."""
    try:
        model_registry = request.app.state.model_registry
        transaction_dict = transaction.model_dump()
        transaction_dict["transaction_type"] = transaction.transaction_type.value

        # Step 1: Full fraud prediction
        prediction = await analyze_transaction(transaction_dict, model_registry)

        # Step 2: SHAP explanation
        features_df = feature_engineer.transform(transaction_dict)
        explanation = explainability_service.explain(
            features_df, model_registry, top_n=top_n
        )

        return ExplainResponse(
            transaction_id=prediction.transaction_id,
            timestamp=prediction.timestamp,
            is_fraud=prediction.is_fraud,
            risk_level=prediction.risk_level,
            ensemble_fraud_score=prediction.ensemble_fraud_score,
            recommendation=prediction.recommendation,
            explanation=explanation
        )

    except Exception as e:
        logger.error(f"Explanation error: {e}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")
