"""
Pydantic schemas for the /explain endpoint
"""
from pydantic import BaseModel, ConfigDict, Field
from typing import List, Dict, Any
from app.schemas.transaction import RiskLevel


class FeatureImpact(BaseModel):
    """Impact of a single feature on the fraud decision."""
    feature: str
    description: str
    shap_value: float = Field(..., description="Positive = pushes toward fraud, negative = pushes toward legit")
    feature_value: float
    direction: str  # "↑ fraud" or "↓ legit"


class ExplanationDetail(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    """Full SHAP explanation payload."""
    top_features: List[FeatureImpact]
    fraud_drivers: List[str]
    legit_drivers: List[str]
    explanation_summary: str
    model_used: str


class ExplainRequest(BaseModel):
    """Same as TransactionRequest — reused for clarity."""
    pass


class ExplainResponse(BaseModel):
    """Fraud prediction + SHAP explanation combined."""
    model_config = ConfigDict(protected_namespaces=())

    transaction_id: str
    timestamp: str
    is_fraud: bool
    risk_level: RiskLevel
    ensemble_fraud_score: float
    recommendation: str
    explanation: Dict[str, Any]
