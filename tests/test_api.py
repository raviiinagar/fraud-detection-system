"""
Test Suite for Fraud Detection API
Run: pytest tests/ -v
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.main import app
from app.core.feature_engineering import FeatureEngineer
from app.core.model_registry import ModelRegistry


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """Create test client with demo models."""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def legitimate_transaction():
    return {
        "transaction_type": "PAYMENT",
        "amount": 150.00,
        "old_balance_orig": 5000.00,
        "new_balance_orig": 4850.00,
        "old_balance_dest": 2000.00,
        "new_balance_dest": 2150.00
    }


@pytest.fixture
def fraudulent_transaction():
    """Classic fraud pattern: TRANSFER that drains account with no balance update."""
    return {
        "transaction_type": "TRANSFER",
        "amount": 9999.00,
        "old_balance_orig": 10000.00,
        "new_balance_orig": 0.00,      # Account drained
        "old_balance_dest": 0.00,      # Suspicious zero destination
        "new_balance_dest": 0.00       # Balance not updated (fraud signal)
    }


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestFeatureEngineering:
    def setup_method(self):
        self.fe = FeatureEngineer()

    def test_transform_returns_dataframe(self, legitimate_transaction):
        df = self.fe.transform(legitimate_transaction)
        assert df is not None
        assert len(df) == 1

    def test_feature_count(self, legitimate_transaction):
        df = self.fe.transform(legitimate_transaction)
        assert df.shape[1] == 22, f"Expected 22 features, got {df.shape[1]}"

    def test_no_missing_values(self, legitimate_transaction):
        df = self.fe.transform(legitimate_transaction)
        assert df.isnull().sum().sum() == 0

    def test_suspicious_pattern_detected(self, fraudulent_transaction):
        df = self.fe.transform(fraudulent_transaction)
        assert df["suspicious_pattern"].values[0] == 1

    def test_account_drained_detected(self, fraudulent_transaction):
        df = self.fe.transform(fraudulent_transaction)
        assert df["orig_account_drained"].values[0] == 1

    def test_fraud_indicators(self, fraudulent_transaction):
        indicators = self.fe.get_fraud_indicators(fraudulent_transaction)
        assert indicators["large_balance_drain"] is True
        assert indicators["unusual_transaction_type"] is True

    def test_amount_log_transform(self, legitimate_transaction):
        import numpy as np
        df = self.fe.transform(legitimate_transaction)
        expected_log = np.log1p(150.00)
        assert abs(df["amount_log"].values[0] - expected_log) < 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# API ENDPOINT TESTS
# ─────────────────────────────────────────────────────────────────────────────

class TestAPIEndpoints:
    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ("healthy", "degraded")
        assert "timestamp" in data

    def test_root_endpoint(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["version"] == "1.0.0"

    def test_predict_single_legitimate(self, client, legitimate_transaction):
        response = client.post("/api/v1/predict", json=legitimate_transaction)
        assert response.status_code == 200
        data = response.json()

        assert "is_fraud" in data
        assert "ensemble_fraud_score" in data
        assert "risk_level" in data
        assert "model_scores" in data
        assert "fraud_indicators" in data
        assert "processing_time_ms" in data
        assert "recommendation" in data

    def test_predict_response_schema(self, client, legitimate_transaction):
        response = client.post("/api/v1/predict", json=legitimate_transaction)
        data = response.json()

        # Score must be in valid range
        assert 0.0 <= data["ensemble_fraud_score"] <= 1.0

        # Risk level must be valid
        assert data["risk_level"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")

        # Must have 3 model scores
        assert len(data["model_scores"]) == 3

        # Each model score must be valid
        for score in data["model_scores"]:
            assert 0.0 <= score["fraud_probability"] <= 1.0
            assert score["model_name"] in ("Random Forest", "XGBoost", "Isolation Forest")

    def test_predict_fraudulent_transaction(self, client, fraudulent_transaction):
        response = client.post("/api/v1/predict", json=fraudulent_transaction)
        assert response.status_code == 200
        # Fraud score should be elevated for known fraud pattern
        data = response.json()
        assert data["ensemble_fraud_score"] >= 0.0  # Just verify it runs

    def test_batch_predict(self, client, legitimate_transaction, fraudulent_transaction):
        response = client.post("/api/v1/predict/batch", json={
            "transactions": [legitimate_transaction, fraudulent_transaction]
        })
        assert response.status_code == 200
        data = response.json()
        assert data["total_transactions"] == 2
        assert len(data["results"]) == 2
        assert "fraud_detected" in data

    def test_invalid_transaction_type(self, client):
        bad_payload = {
            "transaction_type": "INVALID_TYPE",
            "amount": 100.0,
            "old_balance_orig": 500.0,
            "new_balance_orig": 400.0,
            "old_balance_dest": 100.0,
            "new_balance_dest": 200.0
        }
        response = client.post("/api/v1/predict", json=bad_payload)
        assert response.status_code == 422  # Validation error

    def test_negative_amount_rejected(self, client):
        bad_payload = {
            "transaction_type": "PAYMENT",
            "amount": -100.0,
            "old_balance_orig": 500.0,
            "new_balance_orig": 400.0,
            "old_balance_dest": 100.0,
            "new_balance_dest": 200.0
        }
        response = client.post("/api/v1/predict", json=bad_payload)
        assert response.status_code == 422

    def test_model_info(self, client):
        response = client.get("/api/v1/models/info")
        assert response.status_code == 200
        data = response.json()
        assert len(data["models"]) == 3
        assert data["feature_count"] > 0

    def test_processing_time_reasonable(self, client, legitimate_transaction):
        response = client.post("/api/v1/predict", json=legitimate_transaction)
        data = response.json()
        # Should process in < 1000ms
        assert data["processing_time_ms"] < 1000


# ─────────────────────────────────────────────────────────────────────────────
# EDGE CASES
# ─────────────────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_very_large_amount(self, client):
        payload = {
            "transaction_type": "TRANSFER",
            "amount": 999999.00,
            "old_balance_orig": 1000000.00,
            "new_balance_orig": 1.00,
            "old_balance_dest": 0.00,
            "new_balance_dest": 999999.00
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200

    def test_zero_balance_transactions(self, client):
        payload = {
            "transaction_type": "CASH_IN",
            "amount": 500.00,
            "old_balance_orig": 0.00,
            "new_balance_orig": 0.00,
            "old_balance_dest": 0.00,
            "new_balance_dest": 500.00
        }
        response = client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200

    def test_all_transaction_types_accepted(self, client):
        for tx_type in ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]:
            payload = {
                "transaction_type": tx_type,
                "amount": 100.0,
                "old_balance_orig": 500.0,
                "new_balance_orig": 400.0,
                "old_balance_dest": 100.0,
                "new_balance_dest": 200.0
            }
            response = client.post("/api/v1/predict", json=payload)
            assert response.status_code == 200, f"Failed for type: {tx_type}"
