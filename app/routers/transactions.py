"""
Transaction Router - Core API Endpoints
"""
from fastapi import APIRouter, Request, HTTPException
from typing import List
import time
import logging

from app.schemas.transaction import (
    TransactionRequest, TransactionResponse,
    BatchTransactionRequest, BatchTransactionResponse
)
from app.services.fraud_detection import analyze_transaction

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post(
    "/predict",
    response_model=TransactionResponse,
    summary="Analyze a single transaction for fraud",
    description="""
    Submit a financial transaction for real-time fraud analysis.
    
    Returns:
    - **is_fraud**: Boolean fraud verdict
    - **risk_level**: LOW / MEDIUM / HIGH / CRITICAL
    - **ensemble_fraud_score**: 0.0 - 1.0 composite score
    - **model_scores**: Individual scores from RF, XGBoost, and Isolation Forest
    - **fraud_indicators**: Specific red flags detected
    - **recommendation**: Actionable decision guidance
    """
)
async def predict_single(
    transaction: TransactionRequest,
    request: Request
):
    """Analyze a single transaction for fraud in real-time."""
    try:
        model_registry = request.app.state.model_registry
        transaction_dict = transaction.model_dump()
        transaction_dict["transaction_type"] = transaction.transaction_type.value
        
        result = await analyze_transaction(transaction_dict, model_registry)
        
        if result.is_fraud:
            logger.warning(
                f"🚨 FRAUD DETECTED | txn_id={result.transaction_id} | "
                f"score={result.ensemble_fraud_score} | level={result.risk_level}"
            )
        
        return result
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post(
    "/predict/batch",
    response_model=BatchTransactionResponse,
    summary="Analyze a batch of transactions",
    description="Submit up to 100 transactions for bulk fraud analysis."
)
async def predict_batch(
    batch: BatchTransactionRequest,
    request: Request
):
    """Analyze a batch of transactions."""
    start_time = time.perf_counter()
    model_registry = request.app.state.model_registry
    
    results = []
    fraud_count = 0
    
    for txn in batch.transactions:
        try:
            txn_dict = txn.model_dump()
            txn_dict["transaction_type"] = txn.transaction_type.value
            result = await analyze_transaction(txn_dict, model_registry)
            results.append(result)
            if result.is_fraud:
                fraud_count += 1
        except Exception as e:
            logger.error(f"Error processing txn {txn.transaction_id}: {e}")

    total_ms = (time.perf_counter() - start_time) * 1000
    
    return BatchTransactionResponse(
        total_transactions=len(results),
        fraud_detected=fraud_count,
        processing_time_ms=round(total_ms, 2),
        results=results
    )
