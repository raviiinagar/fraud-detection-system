"""
Test Suite for Fraud Detection API
Run: pytest tests/ -v
"""
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.feature_engineering import FeatureEngineer
from app.core.model_registry import ModelRegistry
from conftest import use_models_in


# ─────────────────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client(trained_model_dir):
    """Test client running on small models trained by scripts/train_models.py."""
    with pytest.MonkeyPatch.context() as mp:
        use_models_in(trained_model_dir, mp)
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

    def test_normal_deposit_is_not_a_balance_mismatch(self):
        deposit = {
            "transaction_type": "CASH_IN", "amount": 500.0,
            "old_balance_orig": 1000.0, "new_balance_orig": 1500.0,
            "old_balance_dest": 5000.0, "new_balance_dest": 4500.0,
        }
        assert self.fe.get_fraud_indicators(deposit)["balance_mismatch"] is False
        deposit["new_balance_orig"] = 1000.0  # money never arrived
        assert self.fe.get_fraud_indicators(deposit)["balance_mismatch"] is True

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
        assert data["status"] == "healthy"
        assert data["model_source"] == "trained"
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
        data = response.json()
        assert data["is_fraud"] is True
        assert data["risk_level"] in ("HIGH", "CRITICAL")

    def test_legitimate_transaction_is_not_flagged(self, client, legitimate_transaction):
        data = client.post("/api/v1/predict", json=legitimate_transaction).json()
        assert data["is_fraud"] is False
        assert data["risk_level"] == "LOW"

    def test_explain_returns_top_features(self, client, fraudulent_transaction):
        response = client.post("/api/v1/explain?top_n=3", json=fraudulent_transaction)
        assert response.status_code == 200
        explanation = response.json()["explanation"]
        assert len(explanation["top_features"]) == 3
        assert explanation["fraud_drivers"]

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


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP AND CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

class TestStartup:
    def test_missing_models_stop_startup(self, tmp_path, monkeypatch):
        use_models_in(tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match="train_models.py"):
            ModelRegistry().load_all_models()

    def test_demo_models_are_opt_in_and_reported(self, tmp_path, monkeypatch):
        use_models_in(tmp_path, monkeypatch, allow_demo=True)
        with TestClient(app) as c:
            data = c.get("/health").json()
        assert data["status"] == "degraded"
        assert data["model_source"] == "demo"

    @pytest.mark.parametrize("script", ["consumer.py", "producer.py"])
    def test_kafka_scripts_read_servers_from_environment(self, script, monkeypatch):
        monkeypatch.setenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
        monkeypatch.setenv("FRAUD_API_URL", "http://fraud-api:8000/api/v1/predict")
        path = Path(__file__).resolve().parent.parent / "kafka" / script
        spec = importlib.util.spec_from_file_location("kafka_script", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.KAFKA_SERVERS == ["kafka:29092"]
        if script == "consumer.py":
            assert module.FRAUD_API_URL == "http://fraud-api:8000/api/v1/predict"
