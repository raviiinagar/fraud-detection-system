"""
Model Training Script
====================
Trains Random Forest, XGBoost, and Isolation Forest models
on the PaySim/Credit Card Fraud dataset.

Usage:
    python scripts/train_models.py --data data/transactions.csv

Dataset options:
    1. PaySim: https://www.kaggle.com/datasets/ealaxi/paysim1
    2. Credit Card Fraud: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""

import argparse
import os
import pickle
import json
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score, average_precision_score
)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = "models/trained"


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

# PaySim column names -> our schema
PAYSIM_COLUMNS = {
    "type": "transaction_type",
    "amount": "amount",
    "oldbalanceOrg": "old_balance_orig",
    "newbalanceOrig": "new_balance_orig",
    "oldbalanceDest": "old_balance_dest",
    "newbalanceDest": "new_balance_dest",
    "isFraud": "is_fraud"
}


def load_paysim(filepath: str) -> pd.DataFrame:
    """Load and preprocess PaySim dataset."""
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df):,} rows from {filepath}")

    # Rename columns to our schema
    df = df.rename(columns=PAYSIM_COLUMNS)

    # Drop columns we don't need
    df = df.drop(columns=["step", "nameOrig", "nameDest", "isFlaggedFraud"], errors="ignore")

    # Clean: drop nulls and zero/negative amounts
    before = len(df)
    df = df.dropna()
    df = df[df["amount"] > 0]
    dropped = before - len(df)
    if dropped > 0:
        logger.info(f"Dropped {dropped:,} rows with nulls or zero amounts")

    logger.info(f"Fraud rate: {df['is_fraud'].mean():.4%}")
    return df


def generate_synthetic_data(n_samples: int = 50000) -> pd.DataFrame:
    """
    Generate realistic synthetic transaction data for development/testing.
    In production, replace with real data from Kaggle.
    """
    logger.info(f"Generating {n_samples:,} synthetic transactions...")
    np.random.seed(42)

    tx_types = np.random.choice(
        ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
        n_samples, p=[0.35, 0.25, 0.20, 0.15, 0.05]
    )
    amounts = np.abs(np.random.lognormal(7, 2, n_samples))  # Log-normal amounts
    old_bal_orig = np.abs(np.random.lognormal(8, 2, n_samples))

    # Simulate normal transactions
    new_bal_orig = np.maximum(old_bal_orig - amounts, 0)
    old_bal_dest = np.abs(np.random.lognormal(7, 2, n_samples))
    new_bal_dest = old_bal_dest + amounts

    df = pd.DataFrame({
        "transaction_type": tx_types,
        "amount": amounts,
        "old_balance_orig": old_bal_orig,
        "new_balance_orig": new_bal_orig,
        "old_balance_dest": old_bal_dest,
        "new_balance_dest": new_bal_dest,
    })

    # Inject fraud patterns (~1.5% fraud rate)
    n_fraud = int(n_samples * 0.015)
    fraud_idx = np.random.choice(n_samples, n_fraud, replace=False)

    # Fraud patterns: zero out destination balance, drain origin
    df.loc[fraud_idx, "transaction_type"] = np.random.choice(
        ["TRANSFER", "CASH_OUT"], n_fraud
    )
    df.loc[fraud_idx, "new_balance_orig"] = 0
    df.loc[fraud_idx, "new_balance_dest"] = 0
    df.loc[fraud_idx, "amount"] *= np.random.uniform(2, 10, n_fraud)

    df["is_fraud"] = 0
    df.loc[fraud_idx, "is_fraud"] = 1

    logger.info(f"Synthetic fraud rate: {df['is_fraud'].mean():.4%}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

TYPE_MAP = {"PAYMENT": 0, "TRANSFER": 1, "CASH_OUT": 2, "CASH_IN": 3, "DEBIT": 4}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering as the inference pipeline."""
    out = pd.DataFrame()
    out["type_encoded"] = df["transaction_type"].map(TYPE_MAP).fillna(-1)
    out["amount"] = df["amount"]
    out["amount_log"] = np.log1p(df["amount"])
    out["old_balance_orig"] = df["old_balance_orig"]
    out["new_balance_orig"] = df["new_balance_orig"]
    out["old_balance_dest"] = df["old_balance_dest"]
    out["new_balance_dest"] = df["new_balance_dest"]
    out["balance_change_orig"] = df["old_balance_orig"] - df["new_balance_orig"]
    out["balance_change_dest"] = df["new_balance_dest"] - df["old_balance_dest"]
    out["amount_to_orig_balance_ratio"] = df["amount"] / (df["old_balance_orig"] + 1e-9)
    out["amount_to_dest_balance_ratio"] = df["amount"] / (df["old_balance_dest"] + 1e-9)
    out["orig_balance_mismatch"] = abs(
        (df["old_balance_orig"] - df["new_balance_orig"]) - df["amount"]
    )
    out["dest_balance_mismatch"] = abs(
        (df["new_balance_dest"] - df["old_balance_dest"]) - df["amount"]
    )
    out["is_orig_zero_after"] = (df["new_balance_orig"] == 0).astype(int)
    out["is_dest_zero_before"] = (df["old_balance_dest"] == 0).astype(int)
    out["is_dest_zero_after"] = (df["new_balance_dest"] == 0).astype(int)
    out["orig_account_drained"] = (
        (df["old_balance_orig"] > 0) & (df["new_balance_orig"] == 0)
    ).astype(int)
    out["orig_drain_pct"] = (
        (df["old_balance_orig"] - df["new_balance_orig"]) / (df["old_balance_orig"] + 1e-9)
    )
    out["is_transfer"] = (df["transaction_type"] == "TRANSFER").astype(int)
    out["is_cash_out"] = (df["transaction_type"] == "CASH_OUT").astype(int)
    out["suspicious_pattern"] = (
        df["transaction_type"].isin(["TRANSFER", "CASH_OUT"]) &
        (df["new_balance_orig"] == 0)
    ).astype(int)
    out["amount_category"] = pd.cut(
        df["amount"], bins=[0, 1000, 10000, 100000, float("inf")],
        labels=[0, 1, 2, 3], include_lowest=True
    ).astype(float).fillna(0).astype(int)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def split_train_test(y: np.ndarray):
    """Row positions for an 80/20 split. Random and stratified by class, not by time."""
    return train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)


def split_fit_val(y_train: np.ndarray):
    """Hold out 10% of the training rows so early stopping never sees the test set."""
    return train_test_split(np.arange(len(y_train)), test_size=0.1, random_state=42, stratify=y_train)


def train_xgboost(X_fit, y_fit, X_val, y_val) -> xgb.XGBClassifier:
    """Train XGBoost, choosing the number of trees on the validation rows."""
    fraud_ratio = (y_fit == 0).sum() / (y_fit == 1).sum()
    model = xgb.XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=fraud_ratio,
        eval_metric="aucpr",
        early_stopping_rounds=20,
        random_state=42,
        verbosity=0
    )
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_and_evaluate(df: pd.DataFrame, output_dir: str = OUTPUT_DIR):
    """Full training pipeline."""
    logger.info("=" * 60)
    logger.info("Starting Model Training Pipeline")
    logger.info("=" * 60)

    # Feature engineering
    X = engineer_features(df)
    y = df["is_fraud"].values
    feature_columns = X.columns.tolist()

    logger.info(f"Features: {len(feature_columns)}")
    logger.info(f"Class distribution: {int(y.sum())} fraud / {int((y == 0).sum())} legit")

    train_rows, test_rows = split_train_test(y)
    X_train, X_test = X.iloc[train_rows], X.iloc[test_rows]
    y_train, y_test = y[train_rows], y[test_rows]

    # Scale
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

    # Handle class imbalance with SMOTE on training set
    logger.info("Applying SMOTE to handle class imbalance...")
    smote = SMOTE(random_state=42, sampling_strategy=0.2)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    logger.info(f"After SMOTE: {int(y_train_resampled.sum())} fraud / {int((y_train_resampled==0).sum())} legit")

    # ── Random Forest ──────────────────────────────────────────────────────
    logger.info("\n📊 Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42
    )
    rf_model.fit(X_train_resampled, y_train_resampled)
    evaluate_model(rf_model, X_test_scaled, y_test, "Random Forest")

    # ── XGBoost ────────────────────────────────────────────────────────────
    logger.info("\n📊 Training XGBoost...")
    fit_rows, val_rows = split_fit_val(y_train)
    xgb_model = train_xgboost(
        X_train_scaled.iloc[fit_rows], y_train[fit_rows],
        X_train_scaled.iloc[val_rows], y_train[val_rows]
    )
    evaluate_model(xgb_model, X_test_scaled, y_test, "XGBoost")

    # ── Isolation Forest ───────────────────────────────────────────────────
    logger.info("\n📊 Training Isolation Forest (unsupervised)...")
    if_model = IsolationForest(
        n_estimators=200,
        contamination=float(y.mean()),
        max_features=0.8,
        random_state=42
    )
    if_model.fit(X_train_scaled[y_train == 0])  # Train on legitimate transactions only
    logger.info("Isolation Forest trained.")

    # ── Save models ────────────────────────────────────────────────────────
    os.makedirs(output_dir, exist_ok=True)
    save_models(rf_model, xgb_model, if_model, scaler, feature_columns, output_dir)

    logger.info("\n✅ All models trained and saved!")
    logger.info("Run scripts/evaluate_models.py to score the full ensemble on the test split.")
    return rf_model, xgb_model, if_model, scaler


def evaluate_model(model, X_test, y_test, name: str):
    """Print comprehensive evaluation metrics."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc_roc = roc_auc_score(y_test, y_proba)
    avg_precision = average_precision_score(y_test, y_proba)

    logger.info(f"\n{'─'*40}")
    logger.info(f"  {name} Results")
    logger.info(f"{'─'*40}")
    logger.info(f"  AUC-ROC:          {auc_roc:.4f}")
    logger.info(f"  Avg Precision:    {avg_precision:.4f}")
    logger.info(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")


def save_models(rf, xgb_model, if_model, scaler, feature_columns, output_dir: str = OUTPUT_DIR):
    """Serialize all models and metadata."""
    with open(f"{output_dir}/random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)
    with open(f"{output_dir}/xgboost.pkl", "wb") as f:
        pickle.dump(xgb_model, f)
    with open(f"{output_dir}/isolation_forest.pkl", "wb") as f:
        pickle.dump(if_model, f)
    with open(f"{output_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{output_dir}/feature_columns.json", "w") as f:
        json.dump(feature_columns, f)
    logger.info(f"Models saved to {output_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train fraud detection models")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to PaySim CSV dataset (downloads from Kaggle)")
    parser.add_argument("--synthetic", action="store_true", default=False,
                        help="Use synthetic data for development")
    parser.add_argument("--samples", type=int, default=50000,
                        help="Number of synthetic samples (default: 50000)")
    args = parser.parse_args()

    if args.data:
        df = load_paysim(args.data)
    else:
        logger.info("No data path provided. Using synthetic data.")
        logger.info("For production: download from https://www.kaggle.com/datasets/ealaxi/paysim1")
        df = generate_synthetic_data(args.samples)

    train_and_evaluate(df)