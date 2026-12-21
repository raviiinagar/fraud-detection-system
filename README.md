# 🛡️ Real-Time Fraud Detection System

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![XGBoost](https://img.shields.io/badge/XGBoost-2.1-orange)
![Kafka](https://img.shields.io/badge/Apache%20Kafka-7.5-red)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![Tests](https://img.shields.io/badge/Tests-27%20passing-brightgreen)

A real-time fraud detection pipeline trained on **6.3 million** simulated financial transactions. It scores a transaction in about **49 ms** (median, on a laptop) with an ensemble of 3 ML models, served via FastAPI with Apache Kafka streaming integration and SHAP-based explainability. See [Limitations](#️-limitations) for what the numbers do and do not show.

---

## 🎥 Demo

> Submit a transaction → Get fraud score + explanation in real time

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_type": "TRANSFER",
    "amount": 9999.00,
    "old_balance_orig": 10000.00,
    "new_balance_orig": 0.00,
    "old_balance_dest": 0.00,
    "new_balance_dest": 0.00
  }'
```

**Response** (shortened):
```json
{
  "is_fraud": true,
  "risk_level": "HIGH",
  "ensemble_fraud_score": 0.6577,
  "recommendation": "🚨 High fraud risk. Recommend step-up authentication or manual review.",
  "processing_time_ms": 42.19
}
```

---

## 🏗️ System Architecture

```
Bank/Client
    │
    ▼ HTTP POST / Kafka stream
┌─────────────┐
│   FastAPI   │  REST API — /predict, /explain, /batch, /health
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│  Feature Engineering │  22 features from 6 raw fields
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────────────┐
│         ML Ensemble              │
│  Random Forest    (weight: 35%)  │
│  XGBoost          (weight: 45%)  │
│  Isolation Forest (weight: 20%)  │
└──────────┬───────────────────────┘
           │
           ▼
┌─────────────────┐     ┌──────────────────┐
│  Fraud Score    │────▶│  Kafka Alert     │
│  + SHAP Explain │     │  fraud-alerts    │
└─────────────────┘     └──────────────────┘
```

---

## ✨ Key Features

| Feature | Details |
|---------|---------|
| 🤖 **ML Ensemble** | Random Forest + XGBoost + Isolation Forest weighted average |
| ⚡ **Real-time** | ~49 ms median, 69 ms p95 per transaction inside the service |
| 🔍 **SHAP Explainability** | Why was this transaction flagged? Top 5 feature impacts |
| 📡 **Kafka Streaming** | Live transaction stream processing at 1-3 tx/sec |
| 🐳 **Docker** | One-command full stack deployment |
| 🧪 **Tested** | 27 pytest tests — features, API endpoints, edge cases, startup |
| 📊 **22 Features** | Balance mismatch, account drain, suspicious patterns & more |

---

## 📈 Model Performance

Trained on **PaySim dataset** — 6,362,620 simulated financial transactions (Kaggle)

Results on a held-out 20% test split (1,272,521 rows, 1,639 frauds), at threshold 0.5:

| Model | AUC-ROC | Avg Precision | Fraud caught | False alarms |
|-------|---------|---------------|--------------|--------------|
| Random Forest | 0.9991 | 0.9979 | 1,635 / 1,639 | 129 |
| XGBoost | 0.9997 | 0.9904 | 1,635 / 1,639 | 349 |
| Isolation Forest (unsupervised) | 0.9289 | 0.0382 | 150 / 1,639 | 1,604 |
| **Ensemble** | 0.9991 | 0.9980 | 1,635 / 1,639 | 110 |
| One-rule baseline* | — | — | 1,606 / 1,639 | 0 |

\* Flag a `TRANSFER` or `CASH_OUT` that moves exactly the sender's whole balance.

Fraud rate in the dataset is 0.13%. Random Forest is trained with SMOTE oversampling and XGBoost with `scale_pos_weight`.
Reproduce the table with `scripts/evaluate_models.py`, which writes [reports/metrics.json](reports/metrics.json).

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Docker Desktop

### 1. Clone & Setup
```bash
git clone https://github.com/raviiinagar/fraud-detection-system.git
cd fraud-detection-system

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
cp .env.example .env
```

### 2. Train Models
```bash
# Option A: PaySim simulated data (recommended)
# Download from: https://www.kaggle.com/datasets/ealaxi/paysim1
python scripts/train_models.py --data data/PS_20174392719_1491204439457_log.csv

# Option B: Synthetic data (quick start)
python scripts/train_models.py --synthetic --samples 100000

# Score the saved models on the PaySim test split
python scripts/evaluate_models.py --data data/PS_20174392719_1491204439457_log.csv
```

The API does not start without trained models. For UI work only, set `ALLOW_DEMO_MODELS=true`:
it then serves models fitted on random numbers, which **cannot detect fraud**, and `/health` reports `degraded`.

### 3. Start API
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

### 4. Start Kafka Streaming (optional)
```bash
# Terminal 1 — Kafka
docker-compose -f docker/docker-compose.yml up kafka kafka-ui

# Terminal 2 — Consumer (scores transactions)
python kafka/consumer.py

# Terminal 3 — Producer (simulates transaction stream)
python kafka/producer.py

# Kafka UI: http://localhost:8080
```

### 5. Full Docker Deploy
Train the models first (step 2). The API container reads them from `models/trained/`.
```bash
docker-compose -f docker/docker-compose.yml up --build
```

### 6. Streamlit UI (optional)
A Streamlit frontend is available as a thin HTTP client of the API — single-transaction
predict/explain, CSV batch upload, a live Kafka feed dashboard, and model info.

```bash
pip install -r requirements-streamlit.txt
streamlit run streamlit_app/Home.py
# UI: http://localhost:8501
```

Or via Docker (starts alongside the rest of the stack):
```bash
docker-compose -f docker/docker-compose.yml up --build fraud-ui
```

> Screenshot: _TODO_

---

## 🔌 API Reference

### `POST /api/v1/predict` — Fraud Detection
```json
{
  "transaction_type": "TRANSFER",
  "amount": 9999.00,
  "old_balance_orig": 10000.00,
  "new_balance_orig": 0.00,
  "old_balance_dest": 0.00,
  "new_balance_dest": 0.00
}
```

### `POST /api/v1/explain` — SHAP Explainability
Returns fraud prediction **plus** the top 5 features driving the decision (first two shown):
```json
{
  "is_fraud": true,
  "explanation": {
    "top_features": [
      {
        "feature": "orig_balance_mismatch",
        "shap_value": 0.8231,
        "direction": "↑ fraud"
      },
      {
        "feature": "orig_account_drained",
        "shap_value": 0.5948,
        "direction": "↑ fraud"
      }
    ],
    "explanation_summary": "Primary fraud signal: Sender balance change doesn't match amount. Supported by 2 additional suspicious indicator(s)."
  }
}
```

### `POST /api/v1/predict/batch` — Batch (up to 100 transactions)
### `GET /api/v1/models/info` — Model weights and feature list
### `GET /health` — API health check

---

## 🔬 Feature Engineering

22 features computed at inference time from 6 raw fields — no historical lookups needed:

| Category | Features |
|----------|---------|
| **Amount** | `amount`, `amount_log`, `amount_category` |
| **Balance Change** | `balance_change_orig`, `balance_change_dest` |
| **Balance Mismatch** | `orig_balance_mismatch`, `dest_balance_mismatch` ← strongest signal |
| **Zero Balance Flags** | `is_orig_zero_after`, `is_dest_zero_before`, `is_dest_zero_after` |
| **Account Drain** | `orig_account_drained`, `orig_drain_pct` |
| **Type Flags** | `is_transfer`, `is_cash_out`, `suspicious_pattern` |

---

## 🧪 Running Tests

```bash
# Run all 27 tests
pytest tests/ -v

# With coverage report
pytest tests/ --cov=app --cov-report=html
```

```
✅ 27 passed — Feature Engineering (8) + API Endpoints (12) + Edge Cases (3) + Startup (4)
```

The tests train small models on synthetic data with the real training script, so they need no dataset.

---

## 📁 Project Structure

```
fraud-detection-system/
├── app/
│   ├── main.py                    # FastAPI app entry point
│   ├── core/
│   │   ├── feature_engineering.py # 22 features from raw transaction
│   │   ├── model_registry.py      # Load & serve all 3 ML models
│   │   └── config.py              # Pydantic settings
│   ├── routers/
│   │   ├── transactions.py        # POST /predict, /predict/batch
│   │   ├── explain.py             # POST /explain (SHAP)
│   │   ├── health.py              # GET /health
│   │   └── analytics.py          # GET /models/info
│   ├── schemas/                   # Pydantic request/response models
│   └── services/
│       ├── fraud_detection.py     # Full prediction pipeline
│       └── explainability.py      # SHAP explainer service
├── kafka/
│   ├── producer.py                # Simulates transaction stream
│   └── consumer.py                # Scores stream, publishes alerts
├── scripts/
│   ├── train_models.py            # Full training pipeline
│   └── evaluate_models.py         # Test-split metrics -> reports/metrics.json
├── reports/
│   └── metrics.json               # Source of the numbers in this README
├── tests/
│   ├── conftest.py                # Trains small models for the tests
│   └── test_api.py                # 27 pytest tests
├── streamlit_app/                 # Optional UI — HTTP client of the API
│   ├── Home.py                    # Multipage app entry point
│   ├── pages/
│   │   ├── 1_Predict.py           # Single transaction -> /predict
│   │   ├── 2_Explain.py           # Single transaction -> /explain (SHAP)
│   │   ├── 3_Batch_Upload.py      # CSV upload -> /predict/batch
│   │   ├── 4_Live_Kafka_Feed.py   # Live transactions/fraud-alerts dashboard
│   │   └── 5_Model_Info.py        # Model weights & feature list
│   ├── api_client.py              # httpx wrapper around the FastAPI endpoints
│   ├── kafka_reader.py            # Background KafkaConsumer -> thread-safe queue
│   ├── ui_helpers.py              # Shared transaction form + risk badge
│   └── config.py                  # Streamlit-side settings (API URL, Kafka servers)
├── docker/
│   ├── docker-compose.yml         # Kafka (KRaft) + Kafka UI + API + Consumer + Streamlit
│   ├── Dockerfile                 # API container
│   ├── Dockerfile.consumer        # Consumer container
│   └── Dockerfile.streamlit       # Streamlit UI container
├── requirements.txt
└── requirements-streamlit.txt     # streamlit, plotly (installed alongside requirements.txt)
```

---

## ⚠️ Limitations

- **PaySim is a simulator, and its fraud is easy.** A one-line rule catches 1,606 of 1,639 test frauds with 0 false alarms. The ensemble finds 29 more, at the cost of 110 false alarms. Expect much lower scores on real bank data.
- **The balance columns are a shortcut.** PaySim cancels the transactions it marks as fraud, which leaves a visible trace in the balance fields. Most of the features here use those fields.
- **Easy to evade.** The models learned "account emptied to exactly zero". Leaving a small balance behind drops the score sharply.
- **Random split, not time-based.** The split is stratified by class. A stricter test would train on earlier transactions and test on later ones.
- **Isolation Forest adds little.** On its own it catches 150 of 1,639 frauds. The ensemble weights are hand-picked, not learned.
- **Not production-ready.** There is no authentication, rate limiting or drift monitoring, and the Kafka consumer drops a transaction if the API call fails.

---

## 🗺️ Roadmap

- [x] Phase 1 — Core API + Ensemble ML + Docker + Tests
- [x] Phase 2 — SHAP Explainability endpoint
- [x] Phase 3 — Apache Kafka real-time streaming
- [ ] Phase 4 — Prometheus + Grafana monitoring dashboard
- [ ] Phase 5 — PostgreSQL + Redis velocity features
- [ ] Phase 6 — Graph Neural Networks for fraud ring detection

---

## 🛠️ Tech Stack

`Python 3.11` · `FastAPI` · `XGBoost` · `scikit-learn` · `SHAP` · `Apache Kafka` · `Docker` · `Pydantic` · `pytest` · `pandas` · `NumPy`

---

## 📄 Dataset

[PaySim Financial Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1) — 6.3M synthetic mobile money transactions based on real transaction logs from a mobile money service in Africa.

---

*Built as a portfolio project: an end-to-end ML service, from training to streaming.*
