# Plan — Streamlit Frontend for Fraud Detection System

## Goal
Add a Streamlit app as a new UI layer on top of the existing FastAPI backend.
FastAPI stays exactly as-is (routers, schemas, services, Kafka scripts, tests) —
nothing in `app/` is removed or restructured. Streamlit talks to it over HTTP,
the same way `kafka/consumer.py` already does.

## Scope (agreed)
- Architecture: Streamlit + FastAPI (two processes; Streamlit is an HTTP client of the API)
- Features: single-transaction predict/explain, CSV batch upload, live Kafka feed dashboard
- Cleanup: none — FastAPI code/tests are untouched

## Non-goals
- No changes to `app/core`, `app/services`, `app/routers`, `app/schemas`, `scripts/train_models.py`
- No changes to existing pytest suite
- No new database — Streamlit session state only, no persistence between runs

## New files/folders
```
streamlit_app/
  Home.py                      # Streamlit entry point (multipage app root)
  pages/
    1_Predict.py                # Single transaction form -> /api/v1/predict
    2_Explain.py                 # Single transaction -> /api/v1/explain (SHAP)
    3_Batch_Upload.py            # CSV upload -> /api/v1/predict/batch
    4_Live_Kafka_Feed.py         # Live dashboard consuming transactions/fraud-alerts topics
    5_Model_Info.py               # Calls /api/v1/models/info, shows weights/features
  api_client.py                  # Thin httpx wrapper around the FastAPI endpoints
  kafka_reader.py                  # Background KafkaConsumer -> thread-safe queue for the live page
  config.py                        # Streamlit-side settings (API base URL, Kafka servers) via pydantic-settings
requirements-streamlit.txt        # streamlit, plotly, pandas (kept separate from API's requirements.txt)
docker/Dockerfile.streamlit         # optional container for the UI
```
`docker-compose.yml` gets one new optional service (`fraud-ui`) — added last, opt-in.

## Step-by-step

### 1. Scaffolding
- Create `streamlit_app/` package with the files listed above (empty/stub first).
- Add `requirements-streamlit.txt` (streamlit, httpx, pandas, plotly — pandas/httpx already
  in the main requirements.txt but this file is installed alongside it, not instead of it).
- Add `streamlit_app/config.py`: reads `FRAUD_API_URL` (default `http://localhost:8000`) and
  `KAFKA_BOOTSTRAP_SERVERS` from env/.env, same pattern as `app/core/config.py`.

### 2. API client layer
- `streamlit_app/api_client.py`: functions `predict(txn: dict)`, `explain(txn: dict, top_n=5)`,
  `predict_batch(txns: list[dict])`, `models_info()`, `health()` — each a thin `httpx.post/get`
  wrapping the existing endpoints, with clear error surfacing (raise a custom `APIError` on
  non-200 so pages can render a friendly message instead of a stack trace).

### 3. Home page
- `Home.py`: landing page — short description, live `/health` check with a status badge,
  and links/explanations of the other pages (Streamlit's multipage nav handles routing).

### 4. Predict page
- Form mirroring `TransactionRequest` (transaction_type selectbox, amount, 4 balance fields,
  optional customer_id/merchant_id).
- On submit: call `api_client.predict()`, render `ensemble_fraud_score` as a gauge/metric,
  `risk_level` as a colored badge, `model_scores` as a small bar chart, `fraud_indicators`
  as a checklist, and `recommendation` as an alert box.

### 5. Explain page
- Same form as Predict (reuse a shared form-building helper), call `api_client.explain()`.
- Render `top_features` as a horizontal SHAP-style bar chart (feature vs shap_value, colored
  by direction), plus `explanation_summary` as a text callout.

### 6. Batch Upload page
- `st.file_uploader` for CSV matching `TransactionRequest` fields.
- Validate column presence client-side, chunk into groups of ≤100 (API's `MAX_BATCH_SIZE`),
  call `api_client.predict_batch()` per chunk, concatenate results into a `st.dataframe`
  with a fraud-rate summary metric and a downloadable results CSV.

### 7. Live Kafka Feed page
- `kafka_reader.py`: a background thread running a `KafkaConsumer` subscribed to
  `transactions` and `fraud-alerts` topics, pushing decoded messages into a
  `queue.Queue`/`collections.deque` that the Streamlit page polls.
- Page uses `st.fragment`/`st.rerun` on a timer to drain the queue and append to an
  in-memory rolling table (last N transactions) plus a running fraud-rate line chart.
- Page must degrade gracefully (clear warning banner, not a crash) if Kafka is unreachable —
  this mirrors how `/health` already reports "degraded" rather than failing hard.

### 8. Model Info page
- Calls `api_client.models_info()`, renders model weights as a pie/bar chart and the full
  22-feature list in a table.

### 9. Docker (optional, do last)
- `docker/Dockerfile.streamlit`: python:3.11-slim, installs `requirements-streamlit.txt`,
  `CMD ["streamlit", "run", "streamlit_app/Home.py", "--server.address=0.0.0.0"]`.
- Add `fraud-ui` service to `docker/docker-compose.yml`, depending on `fraud-api`,
  env `FRAUD_API_URL=http://fraud-api:8000`, port `8501:8501`.

### 10. Docs
- Update `README.md` "Quick Start" with a step to launch the Streamlit app
  (`streamlit run streamlit_app/Home.py`) and a screenshot placeholder.

## Testing approach
- Manual verification per page against a running `uvicorn app.main:app` (demo-model
  fallback is fine for UI testing — no trained models required).
- No new pytest suite requested; if later needed, `streamlit.testing.v1.AppTest` can
  cover `api_client.py` logic and page rendering without a live API (out of scope for now).

## Order of work
1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10. Each step is runnable/demoable on its own;
stop after step 6 if the Kafka live-feed page turns out not to be needed yet.
