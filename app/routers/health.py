"""Health Check Router"""
from fastapi import APIRouter, Request
from datetime import datetime, timezone

router = APIRouter()

@router.get("/health", summary="System health check")
async def health_check(request: Request):
    registry = getattr(request.app.state, "model_registry", None)
    models_loaded = registry is not None and registry._loaded
    return {
        "status": "healthy" if models_loaded else "degraded",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "models_loaded": models_loaded,
        "version": "1.0.0"
    }
