# Agentic MLOps Webhook

## Setup

Use Python 3.11 and install the dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Runtime settings are loaded from the project-root `.env` file by the API,
Streamlit console, and demo script. Replace the
`MLOPS_API_TOKEN=replace-with-a-long-random-secret` placeholder with a long,
random secret before starting the services; the incident, monitoring, and
MLflow endpoints require it in the `X-API-Token` header. You can generate a
token with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
Shell environment variables override values in `.env`. The `.env` file is
ignored by Git; do not commit it or share its token.

Start Ollama with the configured model available. MLflow uses the project-local
SQLite database by default, so a separate tracking server is not required.
Override `MLFLOW_TRACKING_URI` to use a remote MLflow server. Check service
availability at `GET /health/ready`; it checks Ollama and any configured HTTP
MLflow server. `GET /health/live` reports whether the API process is running.

Run the API from the project directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## Incident workflow

- `POST /webhook/alertmanager` accepts firing Alertmanager alerts.
- `GET /incidents` lists incidents; `GET /incidents/{incident_id}` returns one.
- `POST /webhook/approve/{incident_id}` resumes a pending incident after approval.
- `POST /webhook/reject/{incident_id}` terminally rejects a pending incident.
- Incident listing/detail, approval/rejection, and MLflow run listing require
  `X-API-Token`.

Incident metadata is stored in `incidents.db`; LangGraph checkpoints are stored
in `checkpoints.db`. Override their locations with `MLOPS_INCIDENT_DATABASE`
and `MLOPS_CHECKPOINT_DATABASE`. On API startup, interrupted workflows resume
from their last checkpoint. A workflow paused for approval remains paused.

Incidents in `awaiting_approval` can be approved with
`POST /webhook/approve/{incident_id}` or rejected with
`POST /webhook/reject/{incident_id}`. Rejected incidents cannot later be
approved. Decisions are recorded as tagged MLflow runs and the authenticated
`GET /mlflow/runs` endpoint lists training runs and lifecycle events.

## Image inference and demo console

`POST /predict/image` accepts an image file in the `image` multipart field,
loads the configured binary image classifier, and returns its predicted class
and confidence. If confidence is below `MLOPS_CONFIDENCE_THRESHOLD` (default
`0.7`), the API emits a firing low-confidence incident into the normal review
workflow. Set the threshold between `0` and `1`; inference never starts
training.

Every successful prediction is also recorded in the incident SQLite database
as metadata only (model version, predicted class, probabilities, confidence,
latency, and timestamp); image bytes are not retained. For each model version,
the first `MLOPS_MONITORING_WINDOW_SIZE` predictions (default `50`) form the
reference baseline. Once a further window is available, each new prediction
updates the comparison with the latest window. The API raises a model-output
drift incident when the class-distribution distance reaches
`MLOPS_MONITORING_CLASS_DISTRIBUTION_THRESHOLD` (default `0.3`) or mean
confidence drops by `MLOPS_MONITORING_CONFIDENCE_DROP_THRESHOLD` (default
`0.15`). Drift incidents are rate-limited by
`MLOPS_MONITORING_ALERT_COOLDOWN_SECONDS` (default `3600`). Configure
`MLOPS_MODEL_VERSION` whenever you deploy a new model artifact so it gets a
separate baseline.

Use `GET /monitoring/status` with `X-API-Token` or the console's **Model
monitoring** tab to inspect counts, windows, and drift statistics. Feed known
good images through the deployed model first to establish the baseline. These
checks monitor prediction-output changes; they do not measure image-feature
drift or accuracy. Accuracy monitoring requires ground-truth labels, and
production thresholds should be calibrated on representative data.

Run the Streamlit operator console after starting the API:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/demo.py
```

The console shows health, prediction monitoring, incidents, synthetic
drift/modality alerts, manual approve/reject controls, and MLflow runs. For a
live end-to-end sequence with
the configured API and Ollama, set the token and run
`python scripts/e2e_demo.py`. See [the architecture overview](docs/architecture.md)
for the workflow diagram and deterministic test instructions.

## Fine-tuning safety

The allowlisted drift action performs real Keras Dense-layer LoRA training using
the configured `fracture_model.keras.zip` base model and two-class image dataset.
It writes a new candidate
under `models/candidates/` and logs training metrics and the artifact to MLflow.
It never overwrites or deploys the base model. Review and evaluate candidates
before any manual promotion.

The provided dataset directory is named `models/test`; the training command
uses a deterministic, per-class 80/20 split from that directory. MLflow logs
to the local SQLite tracker and stores run artifacts under `mlartifacts/local_runs`
by default. The validation split is not an independent test evaluation, so its
metrics must not be used to claim unbiased model performance. Configure
`MLOPS_TRAINING_DATA_DIRECTORY` to a dedicated training dataset before
production use.

Routing-service restarts are intentionally manual. The application does not
execute LLM-generated shell commands.
