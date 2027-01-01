import asyncio
import hmac
import json
import logging
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

from app.config import (
    APPROVAL_API_TOKEN,
    AUTH_DATABASE,
    CONFIDENCE_THRESHOLD,
    DEFAULT_MODEL_ID,
    FEEDBACK_DATABASE,
    FLAGGED_IMAGE_DIRECTORY,
    INCIDENT_DATABASE,
    MLFLOW_TRACKING_URI,
    MODEL_VERSION,
    MONITORING_ALERT_COOLDOWN_SECONDS,
    MONITORING_CLASS_DISTRIBUTION_THRESHOLD,
    MONITORING_CONFIDENCE_DROP_THRESHOLD,
    MONITORING_WINDOW_SIZE,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    WEBHOOK_API_TOKEN,
)
from app.auth import AuthStore
from app.incidents import IncidentStore
from app.inference import embed_image_for_model, predict_image_for_model
from app.calibration import TemperatureCalibration
from app.feedback import FeedbackStore
from app.image_quality import measure_image_quality
from app.mlflow_events import list_mlflow_runs, log_incident_event
from app.model_config import UnknownModelError, model_registry
from app.monitoring import PredictionMonitor
from app.workflow import mlops_graph


incident_store = IncidentStore(INCIDENT_DATABASE)
feedback_store = FeedbackStore(FEEDBACK_DATABASE, FLAGGED_IMAGE_DIRECTORY)
auth_store = AuthStore(AUTH_DATABASE)
prediction_monitor = PredictionMonitor(
    INCIDENT_DATABASE,
    window_size=MONITORING_WINDOW_SIZE,
    class_distribution_threshold=MONITORING_CLASS_DISTRIBUTION_THRESHOLD,
    confidence_drop_threshold=MONITORING_CONFIDENCE_DROP_THRESHOLD,
)
logger = logging.getLogger(__name__)


def _check_service(url: str) -> dict:
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            return {"status": "ok", "http_status": response.status}
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"status": "unavailable", "error": str(exc)}


def _service_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _check_ollama() -> dict:
    request = urllib.request.Request(_service_url(OLLAMA_BASE_URL, "/api/tags"))
    try:
        with urllib.request.urlopen(request, timeout=2) as response:
            body = json.loads(response.read())
        available_models = [
            item.get("name", "")
            for item in body.get("models", [])
            if isinstance(item, dict)
        ]
        model_loaded = any(
            name == OLLAMA_MODEL or name.split(":", 1)[0] == OLLAMA_MODEL.split(":", 1)[0]
            for name in available_models
        )
        return {
            "status": "ok" if model_loaded else "unavailable",
            "model": OLLAMA_MODEL,
            "available_models": available_models,
        }
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return {"status": "unavailable", "model": OLLAMA_MODEL, "error": str(exc)}


@asynccontextmanager
async def lifespan(_: FastAPI):
    recovery_task = None
    try:
        pending = incident_store.list_by_status(("processing", "approved"))
        if pending:
            async def recover_pending() -> None:
                for incident in pending:
                    try:
                        await asyncio.to_thread(_recover_incident_sync, incident)
                    except Exception:
                        logger.exception(
                            "Failed to recover incident %s",
                            incident["incident_id"],
                        )

            recovery_task = asyncio.create_task(recover_pending())
        yield
    finally:
        if recovery_task is not None:
            await recovery_task
        mlops_graph.checkpointer.conn.close()


def _recover_incident_sync(incident: dict) -> None:
    incident_id = incident["incident_id"]
    config = {"configurable": {"thread_id": incident_id}}
    if incident["status"] == "approved":
        resume_langgraph(incident_id)
        return
    snapshot = mlops_graph.get_state(config)
    if snapshot.values:
        ensure_checkpoint_model_id(incident_id, snapshot.values)
    if snapshot.next and "remediation" in snapshot.next:
        incident_store.update(incident_id, "awaiting_approval", snapshot.values)
        return
    if not snapshot.next and snapshot.values:
        incident_store.update(
            incident_id,
            snapshot.values.get("current_status", "processing_failed"),
            snapshot.values,
        )
        return
    trigger_langgraph(incident_id, incident["alert_payload"], incident["state"])


app = FastAPI(title="Agentic MLOps Webhook", lifespan=lifespan)


if not 0 <= CONFIDENCE_THRESHOLD <= 1:
    raise ValueError("MLOPS_CONFIDENCE_THRESHOLD must be between 0 and 1")


def initial_incident_state(incident_id: str, payload: dict) -> dict:
    labels = payload.setdefault("labels", {})
    if not isinstance(labels, dict):
        raise ValueError("Alert labels must be an object")
    model_id = labels.setdefault("model_id", DEFAULT_MODEL_ID)
    return {
        "incident_id": incident_id,
        "model_id": model_id,
        "alert_payload": payload,
        "incident_type": None,
        "severity": "unknown",
        "root_cause": None,
        "remediation_plan": None,
        "deployment_approved": False,
        "current_status": "ingested",
    }


def trigger_langgraph(
    incident_id: str,
    payload: dict,
    initial_state: Optional[dict] = None,
) -> None:
    config = {"configurable": {"thread_id": incident_id}}
    try:
        snapshot = mlops_graph.get_state(config)
        if snapshot.values:
            ensure_checkpoint_model_id(incident_id, snapshot.values)
            state = mlops_graph.invoke(None, config=config)
        else:
            state = initial_state or initial_incident_state(incident_id, payload)
            model_id = state.get("model_id", DEFAULT_MODEL_ID)
            try:
                model_registry.get(model_id)
            except UnknownModelError as exc:
                raise ValueError(
                    f"Incident '{incident_id}' references unknown model '{model_id}'"
                ) from exc
            state["model_id"] = model_id
            state = mlops_graph.invoke(
                state,
                config=config,
            )
        incident_store.update(
            incident_id,
            "awaiting_approval",
            state,
        )
    except Exception as exc:
        incident_store.update(
            incident_id,
            "processing_failed",
            {"error": str(exc)},
        )
        raise


def resume_langgraph(incident_id: str) -> None:
    config = {"configurable": {"thread_id": incident_id}}
    try:
        snapshot = mlops_graph.get_state(config)
        if snapshot.values:
            ensure_checkpoint_model_id(incident_id, snapshot.values)
        state = mlops_graph.invoke(None, config=config)
        status = state.get("current_status", "resolved")
        incident_store.update(incident_id, status, state)
    except Exception as exc:
        incident_store.update(
            incident_id,
            "remediation_failed",
            {"error": str(exc)},
        )
        raise


def ensure_checkpoint_model_id(
    incident_id: str,
    state: dict,
    graph: Any = None,
) -> str:
    checkpoint_graph = graph or mlops_graph
    model_id = state.get("model_id")
    if model_id is None:
        model_id = DEFAULT_MODEL_ID
        config = {"configurable": {"thread_id": incident_id}}
        snapshot = checkpoint_graph.get_state(config)
        if not snapshot.next:
            state["model_id"] = model_id
            return model_id
        previous_node_by_next = {
            "monitoring": "__start__",
            "root_cause": "monitoring",
            "remediation": "root_cause",
        }
        if len(snapshot.next) != 1 or snapshot.next[0] not in previous_node_by_next:
            raise RuntimeError(
                f"Cannot safely add model_id to checkpoint for incident '{incident_id}'"
            )
        checkpoint_graph.update_state(
            config,
            {"model_id": model_id},
            as_node=previous_node_by_next[snapshot.next[0]],
        )
    try:
        model_registry.get(model_id)
    except UnknownModelError as exc:
        raise ValueError(
            f"Checkpoint for incident '{incident_id}' references unknown model "
            f"'{model_id}'"
        ) from exc
    return model_id


@app.post("/webhook/alertmanager")
async def alertmanager_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_webhook_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_webhook_token(x_webhook_token, authorization)
    payload = await request.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("alerts"), list):
        raise HTTPException(status_code=422, detail="Alert payload must contain an alerts list")
    alerts = payload["alerts"]
    prepared_alerts = []
    for alert in alerts:
        if not isinstance(alert, dict):
            raise HTTPException(status_code=422, detail="Each alert must be an object")
        if alert.get("status") != "firing":
            continue
        labels = alert.get("labels", {})
        if not isinstance(labels, dict):
            raise HTTPException(status_code=422, detail="Alert labels must be an object")
        model_id = labels.get("model_id", DEFAULT_MODEL_ID)
        if not isinstance(model_id, str):
            raise HTTPException(status_code=422, detail="Alert model_id must be a string")
        try:
            model_registry.get(model_id)
        except UnknownModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        normalized_alert = dict(alert)
        normalized_alert["labels"] = dict(labels)
        normalized_alert["labels"]["model_id"] = model_id
        fingerprint = alert.get("fingerprint")
        starts_at = alert.get("startsAt")
        dedup_fp = fingerprint if isinstance(fingerprint, str) and fingerprint else None
        dedup_start = starts_at if isinstance(starts_at, str) and starts_at else None
        prepared_alerts.append((normalized_alert, model_id, dedup_fp, dedup_start))

    incidents = []
    deduplicated = []
    for alert, model_id, fingerprint, starts_at in prepared_alerts:
        if fingerprint and starts_at:
            existing = incident_store.get_by_dedup_key(fingerprint, starts_at)
            if existing is not None:
                incidents.append(existing["incident_id"])
                deduplicated.append(existing["incident_id"])
                continue
        incident_id = str(uuid.uuid4())
        state = initial_incident_state(incident_id, alert)
        try:
            incident_store.create(
                incident_id,
                alert,
                state,
                model_id=model_id,
                fingerprint=fingerprint,
                starts_at=starts_at,
            )
        except sqlite3.IntegrityError:
            existing = (
                incident_store.get_by_dedup_key(fingerprint, starts_at)
                if fingerprint and starts_at
                else None
            )
            if existing is not None:
                incidents.append(existing["incident_id"])
                deduplicated.append(existing["incident_id"])
                continue
            raise
        incidents.append(incident_id)
        background_tasks.add_task(trigger_langgraph, incident_id, alert, state)
    return {
        "status": "Alerts acknowledged",
        "incident_ids": incidents,
        "deduplicated_incident_ids": deduplicated,
    }


def require_webhook_token(
    x_webhook_token: Optional[str],
    authorization: Optional[str] = None,
) -> None:
    if not WEBHOOK_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Webhook is disabled until MLOPS_WEBHOOK_TOKEN is configured",
        )
    candidate: Optional[str] = None
    if authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()
    elif x_webhook_token is not None:
        candidate = x_webhook_token
    if candidate is None or not hmac.compare_digest(
        candidate.encode("utf-8"),
        WEBHOOK_API_TOKEN.encode("utf-8"),
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing webhook token")


def require_api_token(token: Optional[str]) -> None:
    if not APPROVAL_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Incident API is disabled until MLOPS_API_TOKEN is configured",
        )
    if token is None or not hmac.compare_digest(
        token.encode("utf-8"),
        APPROVAL_API_TOKEN.encode("utf-8"),
    ):
        raise HTTPException(status_code=401, detail="Invalid or missing API token")


def require_auth(
    x_api_token: Optional[str],
    authorization: Optional[str],
    required_role: Optional[str] = None,
    allow_shared_token: bool = True,
) -> dict[str, str]:
    actor_info: Optional[dict[str, str]] = None
    if authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization[7:].strip()
        session = auth_store.verify_session(raw_token)
        if session is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session token")
        actor_info = {"actor": session["username"], "role": session["role"]}
    elif x_api_token is not None:
        require_api_token(x_api_token)
        if not allow_shared_token:
            raise HTTPException(
                status_code=403,
                detail="Named operator session is required for this action",
            )
        actor_info = {"actor": "api-token", "role": "viewer"}
    else:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing authentication token",
        )

    if required_role == "operator" and actor_info["role"] != "operator":
        raise HTTPException(
            status_code=403,
            detail="Operator role is required for this action",
        )
    return actor_info


@app.post("/auth/login")
async def login(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=422, detail="Login payload must be an object")
    username = body.get("username")
    password = body.get("password")
    if not isinstance(username, str) or not isinstance(password, str):
        raise HTTPException(status_code=422, detail="Username and password are required")
    session = auth_store.authenticate_user(username, password)
    if session is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return session


@app.get("/audit/logs")
async def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_auth(x_api_token, authorization, required_role="viewer")
    return {"events": auth_store.list_audit_events(limit)}


@app.post("/webhook/approve/{incident_id}")
async def approve_remediation(
    incident_id: str,
    background_tasks: BackgroundTasks,
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    actor_info = require_auth(
        x_api_token,
        authorization,
        required_role="operator",
        allow_shared_token=False,
    )
    incident = incident_store.get(incident_id)
    if incident is None:
        auth_store.record_audit_event(
            incident_id=incident_id,
            action="approve",
            actor=actor_info["actor"],
            role=actor_info["role"],
            outcome="not_found",
        )
        raise HTTPException(status_code=404, detail="Incident not found")
    if not incident_store.claim_approval(incident_id):
        incident = incident_store.get(incident_id)
        status = incident["status"] if incident else "not found"
        auth_store.record_audit_event(
            incident_id=incident_id,
            action="approve",
            actor=actor_info["actor"],
            role=actor_info["role"],
            outcome="conflict",
            detail=f"status={status}",
        )
        raise HTTPException(
            status_code=409,
            detail=f"Incident cannot be approved from status '{status}'",
        )
    incident = incident_store.get(incident_id)
    mlflow_run_id = _record_incident_decision(incident, "incident_approved", "approved")
    auth_store.record_audit_event(
        incident_id=incident_id,
        action="approve",
        actor=actor_info["actor"],
        role=actor_info["role"],
        outcome="approved",
        detail=f"mlflow_run_id={mlflow_run_id}" if mlflow_run_id else None,
    )
    background_tasks.add_task(resume_langgraph, incident_id)
    return {
        "status": "Remediation approved",
        "incident_id": incident_id,
        "mlflow_run_id": mlflow_run_id,
    }


@app.post("/webhook/reject/{incident_id}")
async def reject_remediation(
    incident_id: str,
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    actor_info = require_auth(
        x_api_token,
        authorization,
        required_role="operator",
        allow_shared_token=False,
    )
    incident = incident_store.get(incident_id)
    if incident is None:
        auth_store.record_audit_event(
            incident_id=incident_id,
            action="reject",
            actor=actor_info["actor"],
            role=actor_info["role"],
            outcome="not_found",
        )
        raise HTTPException(status_code=404, detail="Incident not found")
    if not incident_store.claim_rejection(incident_id):
        incident = incident_store.get(incident_id)
        status = incident["status"] if incident else "not found"
        auth_store.record_audit_event(
            incident_id=incident_id,
            action="reject",
            actor=actor_info["actor"],
            role=actor_info["role"],
            outcome="conflict",
            detail=f"status={status}",
        )
        raise HTTPException(
            status_code=409,
            detail=f"Incident cannot be rejected from status '{status}'",
        )
    incident = incident_store.get(incident_id)
    mlflow_run_id = _record_incident_decision(incident, "incident_rejected", "rejected")
    auth_store.record_audit_event(
        incident_id=incident_id,
        action="reject",
        actor=actor_info["actor"],
        role=actor_info["role"],
        outcome="rejected",
        detail=f"mlflow_run_id={mlflow_run_id}" if mlflow_run_id else None,
    )
    return {
        "status": "Remediation rejected",
        "incident_id": incident_id,
        "mlflow_run_id": mlflow_run_id,
    }


def _record_incident_decision(
    incident: Optional[dict],
    event_type: str,
    status: str,
) -> Optional[str]:
    if incident is None:
        return None
    try:
        return log_incident_event(
            incident["incident_id"],
            event_type,
            incident["state"].get("incident_type", ""),
            status,
            model_id=incident["model_id"],
        )
    except Exception:
        logger.exception("Could not record incident decision in MLflow")
        return None


@app.get("/mlflow/runs")
async def get_mlflow_runs(
    limit: int = Query(default=100, ge=1, le=500),
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_auth(x_api_token, authorization, required_role="viewer")
    try:
        return {"runs": list_mlflow_runs(limit)}
    except Exception as exc:
        logger.exception("Could not list MLflow runs")
        raise HTTPException(
            status_code=503,
            detail="MLflow run listing is unavailable",
        ) from exc


@app.get("/feedback/cases")
async def list_feedback_cases(
    limit: int = Query(default=100, ge=1, le=1000),
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_auth(x_api_token, authorization, required_role="viewer")
    return {"cases": feedback_store.list_cases(limit)}


@app.post("/feedback/cases/{case_id}/label")
async def label_feedback_case(
    case_id: str,
    request: Request,
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    actor_info = require_auth(
        x_api_token,
        authorization,
        required_role="operator",
        allow_shared_token=False,
    )
    body = await request.json()
    label = body.get("label") if isinstance(body, dict) else None
    if not isinstance(label, str):
        raise HTTPException(status_code=422, detail="Label must be a string")
    try:
        case = feedback_store.label_case(case_id, label.strip())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if case is None:
        raise HTTPException(status_code=404, detail="Feedback case not found")
    auth_store.record_audit_event(
        incident_id=case.get("incident_id"),
        action="label_feedback_case",
        actor=actor_info["actor"],
        role=actor_info["role"],
        outcome="labelled",
        detail=f"case_id={case_id}",
    )
    return case


@app.get("/models")
async def get_models():
    return {
        "models": [
            {
                "model_id": config.id,
                "model_version": (
                    MODEL_VERSION
                    if config.id == DEFAULT_MODEL_ID
                    else config.model_path.name
                ),
                "class_names": list(config.class_names),
                "ready": config.model_path.is_file(),
                "candidate_available": (
                    config.candidate_model_path is not None
                    and config.candidate_model_path.is_file()
                ),
            }
            for config in model_registry.all()
        ]
    }


@app.post("/predict/image")
async def infer_image(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    model_id: str = Query(default=DEFAULT_MODEL_ID),
):
    try:
        model_config = model_registry.get(model_id)
    except UnknownModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not model_config.model_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Model '{model_id}' is configured but its model file is unavailable",
        )
    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image upload is empty")
    started_at = time.perf_counter()
    try:
        image_quality = measure_image_quality(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not infer image: {exc}") from exc
    try:
        class_probabilities = await asyncio.to_thread(
            predict_image_for_model,
            image_bytes,
            model_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Could not infer image: {exc}") from exc

    temperature = float(getattr(model_config, "temperature", 1.0))
    if temperature != 1.0:
        calibration = TemperatureCalibration(temperature)
        calibrated_values = calibration.calibrate(
            list(class_probabilities.values())
        )
        class_probabilities = {
            class_name: calibrated_values[index]
            for index, class_name in enumerate(class_probabilities)
        }
    try:
        embedding = await asyncio.to_thread(
            embed_image_for_model,
            image_bytes,
            model_id,
        )
    except (ValueError, RuntimeError):
        embedding = None

    label = max(class_probabilities, key=class_probabilities.__getitem__)
    confidence = class_probabilities[label]
    probability_non_fractured = class_probabilities.get("Non-Fractured")
    model_version = (
        MODEL_VERSION if model_id == DEFAULT_MODEL_ID else model_config.model_path.name
    )
    thresholds = model_config.thresholds
    monitoring_status = prediction_monitor.record_prediction(
        model_id=model_id,
        model_version=model_version,
        predicted_class=label,
        confidence=confidence,
        probability_non_fractured=(
            probability_non_fractured if probability_non_fractured is not None else 0.0
        ),
        latency_ms=(time.perf_counter() - started_at) * 1000,
        window_size=prediction_monitor.window_size,
        class_distribution_threshold=thresholds.get(
            "class_distribution_distance",
            MONITORING_CLASS_DISTRIBUTION_THRESHOLD,
        ),
        confidence_drop_threshold=thresholds.get(
            "confidence_drop",
            MONITORING_CONFIDENCE_DROP_THRESHOLD,
        ),
        probabilities=class_probabilities,
        embedding=embedding,
        image_quality=image_quality,
    )
    embedding_drift_status = None
    if embedding is not None:
        recent_embeddings = prediction_monitor.get_recent_embeddings(
            model_id,
            model_version,
            prediction_monitor.window_size,
        )
        embedding_drift_status = prediction_monitor.score_embedding_drift(
            model_id,
            model_version,
            recent_embeddings,
            consecutive_windows_required=2,
        )
        if embedding_drift_status["drift_detected"]:
            monitoring_status["drift_detected"] = True
            monitoring_status["drift_reasons"] = [
                "embedding_reference_drift",
            ]
        monitoring_status["embedding_drift"] = embedding_drift_status

    quality_drift_status = prediction_monitor.score_quality_drift(
        model_id,
        model_version,
        image_quality,
    )
    if quality_drift_status.get("drift_detected"):
        monitoring_status["drift_detected"] = True
        reasons = monitoring_status.setdefault("drift_reasons", [])
        reasons.extend(
            signal
            for signal in ("brightness_drift", "sharpness_drift")
            if signal not in reasons
        )
    monitoring_status["quality_drift"] = quality_drift_status
    incident_id = None
    confidence_threshold = thresholds["confidence"]
    low_confidence = confidence < confidence_threshold
    drift_alert = (
        monitoring_status["drift_detected"]
        and prediction_monitor.claim_drift_alert(
            model_version,
            MONITORING_ALERT_COOLDOWN_SECONDS,
            model_id=model_id,
        )
    )
    if low_confidence or drift_alert:
        alert_name = (
            "model_output_drift"
            if drift_alert
            else "low_image_confidence"
        )
        if low_confidence and not drift_alert:
            now = datetime.now(timezone.utc)
            window_start = now.replace(
                minute=0,
                second=0,
                microsecond=0,
            ).isoformat()
            existing = incident_store.get_low_confidence_for_window(
                model_id,
                window_start,
            )
            incident_id = (
                existing["incident_id"] if existing is not None else str(uuid.uuid4())
            )
            if existing is not None:
                feedback_case = None
                if model_config.keep_flagged_images:
                    feedback_case = feedback_store.create_case(
                        existing["incident_id"],
                        model_id,
                        model_version,
                        embedding,
                        True,
                        image_bytes,
                    )
                return {
                    "model_id": model_id,
                    "model_version": model_version,
                    "predicted_class": label,
                    "confidence": confidence,
                    "class_probabilities": class_probabilities,
                    "probability_non_fractured": probability_non_fractured,
                    "confidence_threshold": confidence_threshold,
                    "incident_id": incident_id,
                    "incident_emitted": False,
                    "incident_grouped": True,
                    "feedback_case": feedback_case,
                    "monitoring": monitoring_status,
                }
        else:
            incident_id = str(uuid.uuid4())
        reasons = monitoring_status["drift_reasons"]
        alert = {
            "status": "firing",
            "labels": {
                "alertname": alert_name,
                "severity": "warning",
                "model_id": model_id,
                "model": model_version,
                "predicted_class": label,
            },
            "annotations": {
                "summary": (
                    "Image classifier output drift detected"
                    if drift_alert
                    else "Image classifier confidence is below the configured threshold"
                ),
                "confidence": confidence,
                "confidence_threshold": confidence_threshold,
                "probability_non_fractured": probability_non_fractured,
                "class_probabilities": class_probabilities,
                "monitoring_status": monitoring_status["status"],
                "drift_detected": monitoring_status["drift_detected"],
                "drift_reasons": reasons,
                "class_distribution_distance": monitoring_status[
                    "class_distribution_distance"
                ],
                "confidence_drop": monitoring_status["confidence_drop"],
            },
        }
        state = initial_incident_state(incident_id, alert)
        incident_store.create(incident_id, alert, state, model_id=model_id)
        feedback_store.create_case(
            incident_id,
            model_id,
            model_version,
            embedding,
            model_config.keep_flagged_images,
            image_bytes if model_config.keep_flagged_images else None,
        )
        background_tasks.add_task(trigger_langgraph, incident_id, alert, state)

    return {
        "model_id": model_id,
        "model_version": model_version,
        "predicted_class": label,
        "confidence": confidence,
        "class_probabilities": class_probabilities,
        "probability_non_fractured": probability_non_fractured,
        "confidence_threshold": confidence_threshold,
        "incident_id": incident_id,
        "incident_emitted": incident_id is not None,
        "monitoring": monitoring_status,
    }


@app.get("/monitoring/status")
async def get_monitoring_status(
    model_id: str = Query(default=DEFAULT_MODEL_ID),
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_auth(x_api_token, authorization, required_role="viewer")
    try:
        model_config = model_registry.get(model_id)
    except UnknownModelError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    model_version = (
        MODEL_VERSION if model_id == DEFAULT_MODEL_ID else model_config.model_path.name
    )
    return prediction_monitor.get_status(
        model_version,
        model_id=model_id,
        window_size=prediction_monitor.window_size,
        class_distribution_threshold=model_config.thresholds.get(
            "class_distribution_distance",
            MONITORING_CLASS_DISTRIBUTION_THRESHOLD,
        ),
        confidence_drop_threshold=model_config.thresholds.get(
            "confidence_drop",
            MONITORING_CONFIDENCE_DROP_THRESHOLD,
        ),
    )


@app.get("/incidents")
async def list_incidents(
    limit: int = Query(default=100, ge=1, le=1000),
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_auth(x_api_token, authorization, required_role="viewer")
    return {"incidents": incident_store.list_all(limit)}


@app.get("/incidents/{incident_id}")
async def get_incident(
    incident_id: str,
    x_api_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    require_auth(x_api_token, authorization, required_role="viewer")
    incident = incident_store.get(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident


@app.get("/health/live")
async def liveness():
    return {"status": "ok"}


@app.get("/health/ready")
def readiness():
    ollama = _check_ollama()
    mlflow_status = "ok"
    if MLFLOW_TRACKING_URI.startswith(("http://", "https://")):
        mlflow = _check_service(_service_url(MLFLOW_TRACKING_URI, "/health"))
        mlflow_status = mlflow["status"]
    elif MLFLOW_TRACKING_URI.startswith(("sqlite:", "file:")):
        mlflow = {"status": "local"}
    else:
        mlflow = {"status": "unverified"}
        mlflow_status = "unverified"
    checks = {"ollama": ollama, "mlflow": mlflow}
    ready = ollama["status"] == "ok" and mlflow_status == "ok"
    return_status = 200 if ready else 503
    from fastapi.responses import JSONResponse

    return JSONResponse(
        status_code=return_status,
        content={"status": "ready" if ready else "not_ready", "checks": checks},
    )
