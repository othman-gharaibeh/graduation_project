# Architecture and demo workflow

```mermaid
flowchart LR
    Alertmanager -->|firing webhook| API[FastAPI]
    ImageClient -->|image upload| Inference[Image inference]
    Inference -->|prediction metadata| Monitor[(Prediction history and baseline)]
    Monitor -->|windowed output drift| API
    Inference -->|low-confidence firing alert| API
    API --> Incidents[(Incident SQLite)]
    API --> Workflow[LangGraph analysis]
    Workflow -->|awaiting approval| Incidents
    Console[Streamlit demo console] -->|health, incidents, decisions, runs| API
    Console -->|synthetic drift/modality alerts| API
    API -->|authenticated approve/reject| Incidents
    API -->|lifecycle run tags| MLflow[(MLflow)]
    Workflow -->|approved execution only| Candidate[Candidate training action]
    Candidate --> MLflow
```

For each model version, the first configured prediction window is the
reference baseline. Subsequent prediction windows are compared for class-mix
and mean-confidence changes; firing drift checks create incidents, subject to
a persistent cooldown. Only prediction metadata is stored. This output-level
monitor is a prototype: image-feature drift requires a suitable feature
representation, and performance monitoring requires ground-truth labels.

The webhook accepts only firing alerts and creates an incident. The workflow
analyzes the alert and pauses before remediation. An authenticated operator can
approve or reject only incidents in `awaiting_approval`; rejected incidents are
terminal and cannot be approved later. Operator decisions are recorded as
tagged MLflow runs. Training remains opt-in: the image inference endpoint only
predicts and raises a firing incident below the configured confidence
threshold; it does not train a model.

The demo console at `streamlit run app/demo.py` shows service readiness, the
incident queue, synthetic drift/modality alerts, manual decisions, and
authenticated MLflow runs. Start the API first and set `MLOPS_API_TOKEN` in
both processes. The API protects incidents, decisions, and run listing with the
`X-API-Token` header.

For browser-independent acceptance checks, run `python -m unittest discover
-s tests`. The live `python scripts/e2e_demo.py` sequence needs the API,
Ollama, and MLflow available; it rejects a synthetic drift incident, manually
approves a modality mismatch, then checks the corresponding MLflow event tags.
The deterministic tests use isolated SQLite files and mocked LLM chains, and do
not invoke training.
