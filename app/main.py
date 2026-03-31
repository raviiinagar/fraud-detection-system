"""
Real-Time Fintech Fraud Detection System
FastAPI Application - Main Entry Point
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import uvicorn
import logging
from datetime import datetime, timezone

from app.routers import transactions, health, analytics, explain
from app.core.config import settings
from app.core.model_registry import ModelRegistry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    # Startup
    logger.info("🚀 Starting Fraud Detection API...")
    registry = ModelRegistry()
    registry.load_all_models()
    app.state.model_registry = registry
    # Initialize SHAP explainers
    from app.services.explainability import explainability_service
    explainability_service.initialize(registry)
    logger.info("✅ All models loaded successfully")
    yield
    # Shutdown
    logger.info("🛑 Shutting down Fraud Detection API...")


app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="""
    ## Fintech Fraud Detection System
    
    Detects fraudulent transactions in real-time using an ensemble of ML models:
    - **Random Forest** - High-recall baseline classifier
    - **XGBoost** - High-precision gradient boosting
    - **Isolation Forest** - Unsupervised anomaly detection
    
    ### Features
    - Real-time transaction scoring (< 100ms latency)
    - Multi-model ensemble with confidence scores
    - Kafka stream integration
    - SHAP-based explainability
    - Detailed fraud risk breakdown
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(health.router, tags=["Health"])
app.include_router(transactions.router, prefix="/api/v1", tags=["Transactions"])
app.include_router(analytics.router, prefix="/api/v1", tags=["Analytics"])
app.include_router(explain.router, prefix="/api/v1", tags=["Explainability"])


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Real-Time Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "operational",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
