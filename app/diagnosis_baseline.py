"""Deterministic rules-only baseline for Stage 4 diagnosis evaluation.

Inspects only trusted read-only tool outputs; ignores untrusted alert text.
"""

from __future__ import annotations

from typing import Any

from app.diagnosis_agent import (
    DiagnosisResult,
    enforce_diagnosis_policy,
)


def diagnose_with_rules(
    tool_evidence: dict[str, Any],
    model_id: str,
) -> DiagnosisResult:
    stats = tool_evidence.get("prediction_stats") or {}
    history = tool_evidence.get("model_history") or {}
    ref = tool_evidence.get("reference_comparison") or {}
    service = tool_evidence.get("service_status") or {}

    allowed_actions = set(history.get("allowed_actions") or [])
    decode_error_rate = stats.get("decode_error_rate")
    window_count = stats.get("window_count") or 0
    confidence_drop = stats.get("confidence_drop")
    class_distance = stats.get("class_distribution_distance")
    auc = ref.get("embedding_auc")
    auc_threshold = ref.get("auc_threshold")
    consecutive = ref.get("consecutive_drift_windows") or 0
    brightness_ratio = ref.get("brightness_ratio")
    sharpness_ratio = ref.get("sharpness_ratio")
    domain_mismatch = bool(ref.get("domain_mismatch_likely"))
    recent_change = bool(history.get("recent_version_change"))
    days_since_promo = history.get("days_since_promotion")

    if decode_error_rate is not None and decode_error_rate >= 0.30:
        raw = DiagnosisResult(
            cause="modality_mismatch",
            evidence=[f"decode_error_rate={decode_error_rate:.2f} (>= 0.30)"],
            action="manual",
            confidence=0.90,
        )
    elif service and (
        service.get("ollama_available") is False
        or service.get("mlflow_available") is False
    ):
        raw = DiagnosisResult(
            cause="service_dependency_issue",
            evidence=[
                f"ollama_available={service.get('ollama_available')}",
                f"mlflow_available={service.get('mlflow_available')}",
            ],
            action="manual",
            confidence=0.85,
        )
    elif window_count < 15:
        raw = DiagnosisResult(
            cause="unknown",
            evidence=[f"window_count={window_count} (< 15, insufficient telemetry)"],
            action="manual",
            confidence=0.60,
        )
    elif (
        recent_change
        and days_since_promo is not None
        and days_since_promo <= 2
        and confidence_drop is not None
        and confidence_drop >= 0.12
    ):
        raw = DiagnosisResult(
            cause="model_regression",
            evidence=[
                f"recent_version_change=True, days_since_promotion={days_since_promo}",
                f"confidence_drop={confidence_drop:.2f}",
            ],
            action="manual",
            confidence=0.85,
        )
    elif domain_mismatch or (auc is not None and auc >= 0.95):
        raw = DiagnosisResult(
            cause="wrong_input_type",
            evidence=[
                f"embedding_auc={auc}",
                f"domain_mismatch_likely={domain_mismatch}",
            ],
            action="manual",
            confidence=0.90,
        )
    elif (brightness_ratio is not None and brightness_ratio <= 0.70) or (
        sharpness_ratio is not None and sharpness_ratio <= 0.70
    ):
        raw = DiagnosisResult(
            cause="image_quality_degradation",
            evidence=[
                f"brightness_ratio={brightness_ratio}",
                f"sharpness_ratio={sharpness_ratio}",
            ],
            action="manual",
            confidence=0.85,
        )
    elif (
        consecutive >= 2
        and auc is not None
        and auc_threshold is not None
        and auc > auc_threshold
    ):
        action = "retrain_candidate" if "retrain_candidate" in allowed_actions else "manual"
        raw = DiagnosisResult(
            cause="data_drift",
            evidence=[
                f"embedding_auc={auc} > auc_threshold={auc_threshold}",
                f"consecutive_drift_windows={consecutive}",
            ],
            action=action,
            confidence=0.80,
        )
    elif (
        class_distance is not None
        and class_distance >= 0.30
        and (confidence_drop is None or confidence_drop < 0.10)
    ):
        action = "retrain_candidate" if "retrain_candidate" in allowed_actions else "manual"
        raw = DiagnosisResult(
            cause="class_distribution_shift",
            evidence=[
                f"class_distribution_distance={class_distance:.2f} (>= 0.30)",
                f"confidence_drop={confidence_drop}",
            ],
            action=action,
            confidence=0.75,
        )
    else:
        raw = DiagnosisResult(
            cause="unknown",
            evidence=["No diagnostic rule threshold was met by tool telemetry."],
            action="manual",
            confidence=0.50,
        )
    return enforce_diagnosis_policy(raw, model_id, allowed_actions)
