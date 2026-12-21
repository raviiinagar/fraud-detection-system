"""
Evaluate the saved models on the held-out 20% test split.

Uses the same split as train_models.py and the same scoring code as the API,
so the numbers in the README come from this script and nothing else.
The CSV is read in chunks, so it runs on an 8 GB machine.

Usage:
    python scripts/evaluate_models.py --data data/PS_20174392719_1491204439457_log.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import settings
from app.core.feature_engineering import FeatureEngineer
from app.core.model_registry import ModelRegistry
from train_models import PAYSIM_COLUMNS, engineer_features, split_train_test

CHUNK_ROWS = 200_000


def load_test_rows(path: str) -> pd.DataFrame:
    """Read only the rows that train_models.py held out as the test set."""
    labels = pd.read_csv(path, usecols=["amount", "isFraud"])
    kept = np.flatnonzero(labels["amount"] > 0)  # train_models.py drops zero amounts
    _, test = split_train_test(labels["isFraud"].to_numpy()[kept])
    is_test = np.zeros(len(labels), dtype=bool)
    is_test[kept[test]] = True

    parts = []
    for chunk in pd.read_csv(path, usecols=list(PAYSIM_COLUMNS), chunksize=500_000):
        parts.append(chunk[is_test[chunk.index]].rename(columns=PAYSIM_COLUMNS))
    return pd.concat(parts, ignore_index=True)


def confusion(y: np.ndarray, flagged: np.ndarray) -> dict:
    caught = int((flagged & (y == 1)).sum())
    false_alarms = int((flagged & (y == 0)).sum())
    return {
        "fraud_caught": caught,
        "fraud_missed": int(y.sum()) - caught,
        "false_alarms": false_alarms,
        "recall": round(caught / int(y.sum()), 4),
        "precision": round(caught / max(caught + false_alarms, 1), 4),
    }


def one_rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """TRANSFER or CASH_OUT that moves exactly the sender's whole balance."""
    return (
        df["transaction_type"].isin(["TRANSFER", "CASH_OUT"])
        & (df["amount"] == df["old_balance_orig"])
    ).to_numpy()


def measure_latency(registry: ModelRegistry, runs: int = 200) -> dict:
    """Time features + all three models for one transaction, inside the process."""
    engineer = FeatureEngineer()
    transaction = {
        "transaction_type": "TRANSFER", "amount": 9999.0,
        "old_balance_orig": 10000.0, "new_balance_orig": 0.0,
        "old_balance_dest": 0.0, "new_balance_dest": 0.0,
    }
    times = []
    for _ in range(runs + 5):
        start = time.perf_counter()
        registry.predict(engineer.transform(transaction))
        times.append((time.perf_counter() - start) * 1000)
    times = times[5:]  # skip warm-up calls
    return {"median": round(float(np.median(times)), 1), "p95": round(float(np.percentile(times, 95)), 1)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained fraud models")
    parser.add_argument("--data", required=True, help="Path to the PaySim CSV")
    parser.add_argument("--output", default="reports/metrics.json")
    args = parser.parse_args()

    registry = ModelRegistry()
    registry.load_all_models()
    if registry.source != "trained":
        sys.exit("Demo models are loaded. Run scripts/train_models.py first.")

    latency = measure_latency(registry)
    registry.rf_model.n_jobs = registry.if_model.n_jobs = -1  # many rows: use every core

    test = load_test_rows(args.data)
    y = test["is_fraud"].to_numpy()
    chunks = [
        registry.score(engineer_features(test.iloc[i:i + CHUNK_ROWS]))
        for i in range(0, len(test), CHUNK_ROWS)
    ]

    models = {}
    for name in chunks[0]:
        scores = np.concatenate([c[name] for c in chunks])
        models[name.replace("_score", "")] = {
            "auc_roc": round(roc_auc_score(y, scores), 4),
            "avg_precision": round(average_precision_score(y, scores), 4),
            **confusion(y, scores >= settings.ENSEMBLE_FRAUD_THRESHOLD),
        }

    report = {
        "test_rows": len(y),
        "test_fraud": int(y.sum()),
        "threshold": settings.ENSEMBLE_FRAUD_THRESHOLD,
        "models": models,
        "one_rule_baseline": confusion(y, one_rule_baseline(test)),
        "latency_ms_single_transaction": latency,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
