"""
Pydantic Schemas for Transaction Data
"""
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Optional, List
from enum import Enum
from datetime import datetime, timezone
import uuid


class TransactionType(str, Enum):
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"
    CASH_OUT = "CASH_OUT"
    CASH_IN = "CASH_IN"
    DEBIT = "DEBIT"


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TransactionRequest(BaseModel):
    """Input schema for a single transaction."""
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_type": "TRANSFER",
                "amount": 1500.00,
                "old_balance_orig": 5000.00,
                "new_balance_orig": 3500.00,
                "old_balance_dest": 200.00,
                "new_balance_dest": 1700.00,
                "customer_id": "CUST_001",
                "merchant_id": "MERCH_042"
            }
        }
    )

    transaction_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    transaction_type: TransactionType
    amount: float = Field(..., gt=0, description="Transaction amount in USD")
    old_balance_orig: float = Field(..., ge=0, description="Sender's balance before transaction")
    new_balance_orig: float = Field(..., ge=0, description="Sender's balance after transaction")
    old_balance_dest: float = Field(..., ge=0, description="Receiver's balance before transaction")
    new_balance_dest: float = Field(..., ge=0, description="Receiver's balance after transaction")
    customer_id: Optional[str] = None
    merchant_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("amount")
    @classmethod
    def validate_amount(cls, v):
        if v > 10_000_000:
            raise ValueError("Amount exceeds maximum allowed limit of $10,000,000")
        return v


class ModelScore(BaseModel):
    """Score from a single model."""
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    prediction: bool
    confidence: str


class FraudIndicators(BaseModel):
    """Specific fraud signals detected."""
    high_amount: bool = False
    balance_mismatch: bool = False
    unusual_transaction_type: bool = False
    zero_destination_balance: bool = False
    large_balance_drain: bool = False


class TransactionResponse(BaseModel):
    """Full fraud detection response."""
    model_config = ConfigDict(protected_namespaces=())

    transaction_id: str
    timestamp: str
    is_fraud: bool
    risk_level: RiskLevel
    ensemble_fraud_score: float = Field(..., ge=0.0, le=1.0)
    model_scores: List[ModelScore]
    fraud_indicators: FraudIndicators
    processing_time_ms: float
    recommendation: str


class BatchTransactionRequest(BaseModel):
    """Batch of transactions."""
    transactions: List[TransactionRequest] = Field(..., max_length=100)


class BatchTransactionResponse(BaseModel):
    """Batch processing results."""
    total_transactions: int
    fraud_detected: int
    processing_time_ms: float
    results: List[TransactionResponse]
