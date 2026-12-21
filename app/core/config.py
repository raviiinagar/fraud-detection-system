"""
Application Configuration using Pydantic Settings
"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    # API Config
    APP_NAME: str = "Fraud Detection API"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Model Paths
    MODEL_DIR: str = "models/trained"
    # Demo models are fitted on random numbers and cannot detect fraud. Development only.
    ALLOW_DEMO_MODELS: bool = False
    RF_MODEL_PATH: str = "models/trained/random_forest.pkl"
    XGB_MODEL_PATH: str = "models/trained/xgboost.pkl"
    IF_MODEL_PATH: str = "models/trained/isolation_forest.pkl"
    SCALER_PATH: str = "models/trained/scaler.pkl"
    FEATURE_COLUMNS_PATH: str = "models/trained/feature_columns.json"

    # Kafka Config
    KAFKA_BOOTSTRAP_SERVERS: str = "localhost:9092"
    KAFKA_TOPIC_TRANSACTIONS: str = "transactions"
    KAFKA_TOPIC_FRAUD_ALERTS: str = "fraud-alerts"
    KAFKA_CONSUMER_GROUP: str = "fraud-detection-service"

    # Fraud Detection Thresholds
    FRAUD_THRESHOLD_RF: float = 0.5
    FRAUD_THRESHOLD_XGB: float = 0.5
    ENSEMBLE_FRAUD_THRESHOLD: float = 0.5

    # Risk Score Weights
    WEIGHT_RF: float = 0.35
    WEIGHT_XGB: float = 0.45
    WEIGHT_IF: float = 0.20

    # Performance
    MAX_BATCH_SIZE: int = 100
    REQUEST_TIMEOUT_SECONDS: int = 5

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True)


settings = Settings()
