"""
Thin HTTP wrapper around the FastAPI fraud detection endpoints.
No business logic here — just requests + error surfacing.
"""
from typing import Any, Dict, List

import httpx

from config import settings


class APIError(Exception):
    """Raised when the FastAPI backend returns a non-2xx response or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _client() -> httpx.Client:
    return httpx.Client(base_url=settings.FRAUD_API_URL, timeout=settings.REQUEST_TIMEOUT_SECONDS)


def health() -> Dict[str, Any]:
    try:
        with _client() as c:
            resp = c.get("/health")
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        raise APIError(f"Health check failed: {e}", e.response.status_code) from e
    except httpx.RequestError as e:
        raise APIError(f"Could not reach API at {settings.FRAUD_API_URL}: {e}") from e


def predict(txn: Dict[str, Any]) -> Dict[str, Any]:
    try:
        with _client() as c:
            resp = c.post("/api/v1/predict", json=txn)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        raise APIError(f"Prediction failed: {e.response.text}", e.response.status_code) from e
    except httpx.RequestError as e:
        raise APIError(f"Could not reach API at {settings.FRAUD_API_URL}: {e}") from e


def explain(txn: Dict[str, Any], top_n: int = 5) -> Dict[str, Any]:
    try:
        with _client() as c:
            resp = c.post("/api/v1/explain", params={"top_n": top_n}, json=txn)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        raise APIError(f"Explanation failed: {e.response.text}", e.response.status_code) from e
    except httpx.RequestError as e:
        raise APIError(f"Could not reach API at {settings.FRAUD_API_URL}: {e}") from e


def predict_batch(txns: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        with _client() as c:
            resp = c.post("/api/v1/predict/batch", json={"transactions": txns})
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        raise APIError(f"Batch prediction failed: {e.response.text}", e.response.status_code) from e
    except httpx.RequestError as e:
        raise APIError(f"Could not reach API at {settings.FRAUD_API_URL}: {e}") from e


def models_info() -> Dict[str, Any]:
    try:
        with _client() as c:
            resp = c.get("/api/v1/models/info")
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as e:
        raise APIError(f"Could not fetch model info: {e.response.text}", e.response.status_code) from e
    except httpx.RequestError as e:
        raise APIError(f"Could not reach API at {settings.FRAUD_API_URL}: {e}") from e
