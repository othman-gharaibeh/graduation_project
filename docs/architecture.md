# Architecture and demo workflow

```mermaid
flowchart LR
    Alertmanager -->|firing webhook| API[FastAPI]
    ImageClient -->|image upload + model_id| Inference[Image inference]
    Inference --> Registry[Model YAML registry]
    Registry --> Adapter[Model adapter]
    Adapter --> Inference
    Inference -->|model_id + version prediction metadata| Monitor[(Prediction history and baseline)]
    Monitor -->|windowed output drift| API
    Inference -->|low-confidence firing alert| API
    API -->|validated model_id| Incidents[(Incident SQLite)]
    API --> Workflow[LangGraph analysis]
    Workflow -->|awaiting approval| Incidents
    Console[Streamlit demo console] -->|health, incidents, decisions, runs| API
    Console -->|synthetic drift/modality alerts| API
    API -->|authenticated approve/reject| Incidents
    API -->|lifecycle run tags| MLflow[(MLflow)]
    Workflow -->|approved execution only| Candidate[Candidate training action]
    Candidate --> MLflow
```

Each model is described by a YAML file under `config/models/` and selected by
its configured ID, never by constructing a path from alert input. An adapter
owns image preprocessing, prediction, and embeddings. Prediction and cooldown
state are keyed by `(model_id, model_version)`. For each key, the first
configured prediction window is still the prototype baseline; subsequent
windows are compared for class mix and mean-confidence changes. Only
prediction metadata is stored. This output-level monitor is not image-feature
drift detection and does not measure accuracy.

Stage 2 adds embedding storage and approved reference sets. A reference set
is built from model embeddings and marked approved outside the prediction
baseline. Logistic regression separates reference embeddings from recent
embedding windows and reports cross-validated ROC AUC; a clean-vs-clean
calibration set establishes the alert threshold. A threshold crossing must
persist for multiple windows before an embedding-drift incident is created.
Low-confidence alerts are grouped per model and time window. Confidence
probabilities can be temperature-scaled using validation logits.

The webhook accepts only firing alerts, validates their model ID, and defaults
missing IDs to `fracture` for compatibility. The workflow analyzes the alert
and pauses before remediation. An authenticated operator can approve or reject
only incidents in `awaiting_approval`; rejected incidents are terminal and
cannot be approved later. Operator decisions are recorded as MLflow runs
tagged with `model_id`. The LLM proposes a configured action name only; server
configuration builds any allowed argument list. Image inference never trains
a model. The Flowers training script writes a candidate for review and does
not change the serving model path.

Fracture accuracy and drift false-alarm estimates are not independent:
`models/test` has 289 exact hash overlaps across reconstructed training/test
lists. Fracture remains in the pipeline only as a demo; retraining and
promotion are disabled and drift incidents require manual handling.

The demo console at `streamlit run app/demo.py` shows service readiness, the
incident queue, synthetic drift/modality alerts, manual decisions, and
authenticated MLflow runs. Start the API first and set `MLOPS_API_TOKEN` in
both processes. The API protects incidents, decisions, and run listing with the
`X-API-Token` header.

For browser-independent acceptance checks, run `python -m unittest discover
-s tests`. The live `python -m scripts.e2e_demo` sequence needs the API,
Ollama, and MLflow available; it rejects a synthetic drift incident, manually
approves a modality mismatch, then checks the corresponding MLflow event tags.
The deterministic tests use isolated SQLite files and mocked LLM chains, and do
not invoke training.
