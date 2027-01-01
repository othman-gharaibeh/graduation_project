"""Read-only diagnostic tools for incident root-cause analysis.

None of these functions modify databases, files, models, or MLflow aliases.
"""

from __future__ import annotations

from typing import Any, Optional

from app.config import (
    DEFAULT_MODEL_ID,
    MODEL_VERSION,
    MONITORING_CLASS_DISTRIBUTION_THRESHOLD,
    MONITORING_CONFIDENCE_DROP_THRESHOLD,
    MONITORING_WINDOW_SIZE,
)
from app.incidents import IncidentStore
from app.model_config import ModelRegistry, model_registry
from app.monitoring import PredictionMonitor


def _model_version(model_id: str, registry: ModelRegistry) -> str:
    config = registry.get(model_id)
    return MODEL_VERSION if model_id == DEFAULT_MODEL_ID else config.model_path.name


def get_prediction_stats(
    model_id: str,
    monitor: Optional[PredictionMonitor] = None,
    registry: ModelRegistry = model_registry,
    window_size: int = MONITORING_WINDOW_SIZE,
) -> dict[str, Any]:
    config = registry.get(model_id)
    if monitor is None:
        return {
            "available": False,
            "model_id": model_id,
            "window_count": 0,
            "mean_confidence": None,
            "confidence_drop": None,
            "class_distribution_distance": None,
            "decode_error_rate": None,
            "class_counts": {},
        }
    model_version = _model_version(model_id, registry)
    status = monitor.get_status(
        model_version,
        model_id=model_id,
        window_size=window_size,
        class_distribution_threshold=config.thresholds.get(
            "class_distribution_distance",
            MONITORING_CLASS_DISTRIBUTION_THRESHOLD,
        ),
        confidence_drop_threshold=config.thresholds.get(
            "confidence_drop",
            MONITORING_CONFIDENCE_DROP_THRESHOLD,
        ),
    )
    current = status.get("current_window") or {}
    return {
        "available": True,
        "model_id": model_id,
        "model_version": model_version,
        "status": status.get("status"),
        "window_count": status.get("prediction_count", 0),
        "mean_confidence": current.get("mean_confidence"),
        "confidence_drop": status.get("confidence_drop"),
        "class_distribution_distance": status.get("class_distribution_distance"),
        "decode_error_rate": 0.0,
        "class_counts": current.get("class_counts", {}),
    }


def get_model_history(
    model_id: str,
    registry: ModelRegistry = model_registry,
    recent_version_change: bool = False,
    days_since_promotion: Optional[int] = None,
) -> dict[str, Any]:
    config = registry.get(model_id)
    return {
        "model_id": model_id,
        "current_version": _model_version(model_id, registry),
        "model_file_present": config.model_path.is_file(),
        "candidate_available": (
            config.candidate_model_path is not None
            and config.candidate_model_path.is_file()
        ),
        "allowed_actions": sorted(config.allowed_actions),
        "retraining_method": config.retraining_method,
        "keep_flagged_images": config.keep_flagged_images,
        "recent_version_change": recent_version_change,
        "days_since_promotion": days_since_promotion,
    }


def get_reference_comparison(
    model_id: str,
    monitor: Optional[PredictionMonitor] = None,
    registry: ModelRegistry = model_registry,
    window_size: int = MONITORING_WINDOW_SIZE,
) -> dict[str, Any]:
    registry.get(model_id)
    if monitor is None:
        return {
            "available": False,
            "model_id": model_id,
            "embedding_auc": None,
            "auc_threshold": None,
            "consecutive_drift_windows": 0,
            "brightness_ratio": None,
            "sharpness_ratio": None,
            "domain_mismatch_likely": False,
        }
    model_version = _model_version(model_id, registry)
    recent_embeddings = monitor.get_recent_embeddings(
        model_id,
        model_version,
        window_size,
    )
    drift = monitor.score_embedding_drift(
        model_id,
        model_version,
        recent_embeddings,
        consecutive_windows_required=2,
    )
    auc = drift.get("auc")
    return {
        "available": drift.get("status") != "no_reference",
        "model_id": model_id,
        "embedding_auc": auc,
        "auc_threshold": drift.get("threshold"),
        "consecutive_drift_windows": drift.get("consecutive_drift_windows", 0),
        "brightness_ratio": None,
        "sharpness_ratio": None,
        "domain_mismatch_likely": bool(auc is not None and auc >= 0.95),
    }


def get_past_incidents(
    model_id: str,
    incident_store: Optional[IncidentStore] = None,
    registry: ModelRegistry = model_registry,
    limit: int = 5,
) -> list[dict[str, Any]]:
    registry.get(model_id)
    if incident_store is None:
        return []
    incidents = incident_store.list_all(limit=max(limit * 5, 25))
    matching: list[dict[str, Any]] = []
    for item in incidents:
        if item.get("model_id") != model_id:
            continue
        state = item.get("state") or {}
        matching.append({
            "incident_id": item["incident_id"],
            "status": item["status"],
            "incident_type": state.get("incident_type"),
            "root_cause": state.get("root_cause"),
            "created_at": item.get("created_at"),
        })
        if len(matching) >= limit:
            break
    return matching


def collect_diagnosis_context(
    model_id: str,
    *,
    monitor: Optional[PredictionMonitor] = None,
    incident_store: Optional[IncidentStore] = None,
    registry: ModelRegistry = model_registry,
    fixture_tools: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    if fixture_tools is not None:
        registry.get(model_id)
        context = {
            "prediction_stats": dict(fixture_tools.get("prediction_stats", {})),
            "model_history": dict(fixture_tools.get("model_history", {})),
            "reference_comparison": dict(fixture_tools.get("reference_comparison", {})),
            "past_incidents": list(fixture_tools.get("past_incidents", [])),
        }
        if "service_status" in fixture_tools:
            context["service_status"] = dict(fixture_tools["service_status"])
        return context

    return {
        "prediction_stats": get_prediction_stats(
            model_id,
            monitor=monitor,
            registry=registry,
        ),
        "model_history": get_model_history(model_id, registry=registry),
        "reference_comparison": get_reference_comparison(
            model_id,
            monitor=monitor,
            registry=registry,
        ),
        "past_incidents": get_past_incidents(
            model_id,
            incident_store=incident_store,
            registry=registry,
        ),
    }
