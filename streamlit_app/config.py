"""
Streamlit-side configuration.
Mirrors the pattern in app/core/config.py but stays independent —
this package never imports from the FastAPI app.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class StreamlitSettings(BaseSettings):
    FRAUD_API_URL: str = "http://localhost:8000"
    KAFKA_BOOTSTRAP_SERVERS: str = "localhost:9092"
    KAFKA_TOPIC_TRANSACTIONS: str = "transactions"
    KAFKA_TOPIC_FRAUD_ALERTS: str = "fraud-alerts"
    REQUEST_TIMEOUT_SECONDS: float = 5.0

    # extra="ignore": the same .env file is shared with the FastAPI app's Settings
    # (app/core/config.py), which defines many keys this class doesn't care about.
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=True, extra="ignore")


settings = StreamlitSettings()
