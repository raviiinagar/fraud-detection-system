"""Shared fixtures: train small models once with the real training script."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import train_models
from app.core.config import settings

MODEL_FILES = {
    "RF_MODEL_PATH": "random_forest.pkl",
    "XGB_MODEL_PATH": "xgboost.pkl",
    "IF_MODEL_PATH": "isolation_forest.pkl",
    "SCALER_PATH": "scaler.pkl",
    "FEATURE_COLUMNS_PATH": "feature_columns.json",
}


def use_models_in(folder, monkeypatch, allow_demo=False):
    """Point the app at the model files in `folder`."""
    for setting, filename in MODEL_FILES.items():
        monkeypatch.setattr(settings, setting, str(Path(folder) / filename))
    monkeypatch.setattr(settings, "ALLOW_DEMO_MODELS", allow_demo)


@pytest.fixture(scope="session")
def trained_model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    data = train_models.generate_synthetic_data(20_000)
    train_models.train_and_evaluate(data, output_dir=str(folder))
    return folder
