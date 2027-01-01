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
- `GET /models` lists configured model IDs, versions, classes, and readiness.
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

`POST /predict/image` accepts an image file in the `image` multipart field.
By default it uses the `fracture` model; select another configured model with
`POST /predict/image?model_id=flowers`. The response includes `model_id`,
`model_version`, the predicted class, confidence, and a class-probability map.
The legacy `probability_non_fractured` field is retained for the fracture
classifier and is `null` for other models. Unknown model IDs are rejected.
If confidence is below that model's configured threshold, the API emits an
incident into the normal review workflow. Inference never starts training.

Every successful prediction is recorded in SQLite as metadata only (model ID
and version, predicted class, probabilities, confidence, latency, and
timestamp); image bytes are not retained. Monitoring and drift-alert cooldown
state are isolated by the `(model_id, model_version)` pair. For each pair, the
first `MLOPS_MONITORING_WINDOW_SIZE` predictions (default `50`) still form the
prototype baseline; a further window is compared by class-distribution
distance and mean-confidence drop. These are output-level checks, not
image-feature drift. The model-specific confidence and drift thresholds are
in the YAML config. The existing `MLOPS_MODEL_VERSION` setting continues to
override the fracture model version.

Stage 2 replaces the first-window model-output baseline with an approved
reference set per model. `python -m scripts.build_reference_embeddings --model-id <id>`
stores embeddings only (no images) and calibrates a clean-vs-clean drift
threshold using cross-validated logistic-regression ROC AUC. Runtime predictions
store embeddings alongside the existing metadata, separate by
`(model_id, model_version)`. Input drift requires several consecutive drift
windows before it becomes an incident. Low-confidence predictions are grouped
by model and hourly time window.

Use `python -m scripts.calibrate_temperature --model-id <id> --validation-set <path>`
to fit temperature scaling on validation logits and update the model YAML.
Use `python -m scripts.evaluate_detection --model-id <id> --window-size 20 --trials 100`
for an offline blurred/darkened/wrong-type report. Corruption is applied before
preprocessing. The script uses separate reference, threshold-tuning, and final
test partitions and does not download data or train a model. It additionally
runs 100 valid-image cross-domain windows: Flowers photos against fracture,
and fracture X-rays against Flowers. Invalid bytes remain a separate input-
validation test, and thresholds are not retuned from cross-domain windows.

Use `GET /monitoring/status?model_id=flowers` with `X-API-Token` or select a
model in the console's **Model monitoring** tab to inspect counts, windows,
and drift statistics. Firing alerts receive a `model_id` label; missing IDs
mean `fracture`, while unknown IDs are rejected. The first-window baseline and
thresholds are still prototype settings and should be calibrated on
representative data. Accuracy monitoring requires ground-truth labels.

**Fracture validation warning:** Fracture accuracy figures are invalid for
promotion and clinical performance claims. The `models/test` directory has
289 exact hash overlaps across reconstructed training/test lists, plus
near-duplicate augmented pairs. The fracture drift false-alarm rate is also
not an independent estimate and may be optimistic. Fracture is retained only
as a pipeline demo; it cannot be retrained or promoted.

Model definitions live in [`config/models/`](config/models/), one YAML file
per model. Each config declares its ID, model and reference-set paths, class
names, input size, thresholds, allowed actions, retraining method, adapter,
embedding layer, and `keep_flagged_images` (false by default). Model IDs are
looked up in this configured registry; they are never used to construct paths.
The adapters implement preprocessing, prediction, and embeddings from the
input to the configured classifier head.

The non-medical `flowers` model uses TensorFlow's `flower_photos` dataset and
an EfficientNetB0 ImageNet backbone with a five-class classifier head. Run
`python -m scripts.train_flowers` for the approved one-time setup training run.
It downloads the dataset and pretrained weights, retains the archive's
`LICENSE.txt` (CC BY 2.0 attribution notice), and logs a `model_id=flowers`
MLflow run. Data and weights are ignored by Git. The output is a candidate
under `models/flowers/candidates/`; the configured serving path remains
inactive until an operator manually promotes the candidate. Flowers allows
incident-triggered classifier-head retraining candidates (via
`retrain_candidate` after human approval); it never promotes automatically.
The dataset reference path is configured for Stage 2 embedding monitoring.

Run the Streamlit operator console after starting the API:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/demo.py
```

The console shows health, prediction monitoring, incidents, synthetic
drift/modality alerts, manual approve/reject controls, and MLflow runs. For a
live end-to-end sequence with
the configured API and Ollama, set the token and run
`python -m scripts.e2e_demo`. See [the architecture overview](docs/architecture.md)
for the workflow diagram and deterministic test instructions.

## Fine-tuning safety

The incident workflow pauses before remediation and accepts only a server
configured action name after approval. It builds the execution argument list
from the model's YAML config; no command or path from the LLM is executed.
Fracture is a pipeline demo only: it has no retraining or promotion action,
and drift incidents remain manual. The LoRA script is disabled for fracture.
Flowers permits a classifier-head retraining candidate. Feedback retraining
uses labelled Flowers features plus original frozen-manifest training features,
never frozen-test features:
`python -m scripts.train_flowers_feedback --incident <incident_id>`.
Review candidates with
`python -m scripts.promote_flowers --candidate <path>`, and promote only with
`--promote` after the gate passes. Promotion requires higher frozen-test
accuracy and no class recall worse than the current model. MLflow aliases
`current` and `candidate` are used; rollback with
`python -m scripts.rollback_flowers --version <registered-model-version>`.

The legacy fracture dataset directory is named `models/test`; it is not an
independent test set (289 exact hash overlaps across reconstructed splits),
and fracture retraining is disabled. MLflow logs to the local SQLite tracker
and stores run artifacts under `mlartifacts/local_runs` by default.

## Models, auth, and webhook tokens (Stage 5)

Model binaries are excluded from Git (`.gitignore`) and Docker images
(`.dockerignore`):

- **Flowers model (active ML target):** prepare the clean split with
  `python -m scripts.prepare_flowers_split` (downloads TensorFlow's
  `flower_photos` dataset under `data/flower_photos/` and verifies hashes
  against `data/flower_photos_split_manifest.json`), train the clean candidate
  with `python -m scripts.train_flowers_split`, and evaluate/promote manually
  with `python -m scripts.promote_flowers --candidate <path> [--promote]`.
- **Fracture demo model (pipeline demo only, retraining disabled):** place the
  provided `fracture_model.keras.zip` locally at `models/fracture_model.keras.zip`.
  Do not commit model files to Git.

**Webhook token:** `POST /webhook/alertmanager` requires `MLOPS_WEBHOOK_TOKEN`
(returns `503` if unset, `401` if invalid). Send it as Alertmanager-compatible
`Authorization: Bearer <MLOPS_WEBHOOK_TOKEN>` or `X-Webhook-Token: <MLOPS_WEBHOOK_TOKEN>`.
Do not reuse `MLOPS_API_TOKEN`.

**Named operator accounts:** Approvals, rejections, and feedback labelling
require a **named `operator` session** (the shared `X-API-Token` is read-only
`viewer` access and receives `403` on write actions). Create the first operator
account locally (prompts securely; stores only a salted `scrypt` hash in
`auth.db`):

```powershell
.\.venv\Scripts\python.exe -m scripts.create_user --username admin --role operator
```

Then sign in via `POST /auth/login` with `{"username": "admin", "password": "..."}`
to receive a bearer session token (`Authorization: Bearer <access_token>`).

Routing-service restarts are intentionally manual. The application does not
execute LLM-generated shell commands.
