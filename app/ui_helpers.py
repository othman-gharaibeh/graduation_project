"""Pure Python helpers for the Streamlit operator presentation console."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any


FLOWER_CLASSES = ("daisy", "dandelion", "roses", "sunflowers", "tulips")
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
FORBIDDEN_SAMPLE_PARTS = frozenset({"models", "test", "fractured", "non-fractured"})

STATUS_BADGES: dict[str, tuple[str, str, str]] = {
    "ready": ("[READY]", "#0f5132", "#d1e7dd"),
    "ok": ("[OK]", "#0f5132", "#d1e7dd"),
    "resolved": ("[RESOLVED]", "#0f5132", "#d1e7dd"),
    "approved": ("[APPROVED]", "#0f5132", "#d1e7dd"),
    "gate_passed": ("[GATE PASSED]", "#0f5132", "#d1e7dd"),
    "awaiting_approval": ("[AWAITING APPROVAL]", "#664d03", "#fff3cd"),
    "analyzing": ("[ANALYZING]", "#055160", "#cff4fc"),
    "diagnosis_complete": ("[DIAGNOSED]", "#055160", "#cff4fc"),
    "processing": ("[PROCESSING]", "#055160", "#cff4fc"),
    "manual_action_required": ("[MANUAL ACTION]", "#664d03", "#fff3cd"),
    "unavailable": ("[UNAVAILABLE]", "#842029", "#f8d7da"),
    "not_ready": ("[NOT READY]", "#842029", "#f8d7da"),
    "rejected": ("[REJECTED]", "#842029", "#f8d7da"),
    "processing_failed": ("[FAILED]", "#842029", "#f8d7da"),
    "remediation_failed": ("[FAILED]", "#842029", "#f8d7da"),
    "gate_failed": ("[GATE FAILED]", "#842029", "#f8d7da"),
    "simulated": ("[SIMULATED]", "#432874", "#e2d9f3"),
    "demo_mode": ("[DEMO MODE]", "#432874", "#e2d9f3"),
    "manual": ("[MANUAL ONLY]", "#41464b", "#e2e3e5"),
    "no_data": ("[NO DATA]", "#41464b", "#e2e3e5"),
}


def format_status_badge(status: str) -> tuple[str, str, str]:
    key = str(status or "unknown").strip().lower()
    if key in STATUS_BADGES:
        return STATUS_BADGES[key]
    return (f"[{key.upper().replace('_', ' ')}]", "#41464b", "#e2e3e5")


def list_flower_sample_images(
    sample_dir: Path,
    max_per_class: int = 3,
) -> list[dict[str, str]]:
    """Return local flower sample images only; refuses X-ray/models directories."""
    if not sample_dir.is_dir():
        return []
    resolved = sample_dir.resolve()
    lowered_parts = {part.lower() for part in resolved.parts}
    if lowered_parts & FORBIDDEN_SAMPLE_PARTS:
        raise ValueError(
            "Sample image directory must contain flower photos only, not models/X-rays."
        )
    samples: list[dict[str, str]] = []
    for class_name in FLOWER_CLASSES:
        class_dir = resolved / class_name
        if not class_dir.is_dir():
            continue
        files = sorted(
            path
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for index, path in enumerate(files[:max_per_class], start=1):
            samples.append({
                "label": f"{class_name} #{index} ({path.name})",
                "class_name": class_name,
                "path": str(path),
            })
    return samples


def transform_image_bytes(
    image_bytes: bytes,
    distortion: str,
) -> tuple[bytes, str, str]:
    """Return (payload_bytes, filename, mime_type) for clean or simulated drift."""
    kind = distortion.strip().lower()
    if kind == "clean":
        return image_bytes, "flower_sample.jpg", "image/jpeg"
    if kind == "wrong_type":
        return (
            b"SIMULATED_NON_IMAGE_TEXT_PAYLOAD_FOR_DEMO",
            "simulated_wrong_type.txt",
            "text/plain",
        )

    from PIL import Image, ImageEnhance, ImageFilter

    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        if kind == "blur":
            modified = rgb.filter(ImageFilter.BoxBlur(8))
            filename = "simulated_blur.jpg"
        elif kind == "darken":
            modified = ImageEnhance.Brightness(rgb).enhance(0.25)
            filename = "simulated_darken.jpg"
        else:
            raise ValueError(f"Unsupported simulation distortion: '{distortion}'")
        buffer = io.BytesIO()
        modified.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue(), filename, "image/jpeg"


def build_incident_timeline(incident: dict[str, Any]) -> list[dict[str, str]]:
    """Build an ordered operator-readable timeline for a single incident."""
    state = incident.get("state") or {}
    status = str(incident.get("status") or "processing")
    created_at = str(incident.get("created_at") or "")
    updated_at = str(incident.get("updated_at") or "")
    cause = state.get("incident_type") or "pending"
    action = state.get("remediation_plan") or "pending"
    decision_source = state.get("decision_source") or "rules"
    explanation_status = state.get("explanation_status") or "unavailable"
    evidence = state.get("evidence") or []

    detection_status = "ok"
    diagnosis_status = (
        "processing_failed"
        if status == "processing_failed"
        else ("ok" if state.get("incident_type") else "processing")
    )
    approval_status = (
        "awaiting_approval"
        if status == "awaiting_approval"
        else (
            "rejected"
            if status == "rejected"
            else ("approved" if status in {"approved", "resolved", "manual_action_required", "remediation_failed"} else "processing")
        )
    )
    action_status = (
        status
        if status in {"resolved", "manual_action_required", "rejected", "remediation_failed", "processing_failed"}
        else "processing"
    )

    return [
        {
            "step": "1. Detection",
            "status": detection_status,
            "timestamp": created_at,
            "detail": (
                f"Alert '{(incident.get('alert_payload') or {}).get('labels', {}).get('alertname', 'alert')}' "
                f"received for model '{incident.get('model_id', 'unknown')}'."
            ),
        },
        {
            "step": "2. Rule Monitoring & Diagnosis",
            "status": diagnosis_status,
            "timestamp": created_at,
            "detail": (
                f"Source={decision_source} | cause={cause} | proposed_action={action} "
                f"| evidence_items={len(evidence)}"
            ),
        },
        {
            "step": "3. Advisory LLM Explanation",
            "status": "ok" if explanation_status == "ok" else "unavailable",
            "timestamp": created_at,
            "detail": (
                "Plain-English summary generated without raw alert text."
                if explanation_status == "ok"
                else "Explanation unavailable (rule decision unaffected)."
            ),
        },
        {
            "step": "4. Human Approval Gate",
            "status": approval_status,
            "timestamp": updated_at,
            "detail": (
                "Waiting for a named operator to approve or reject."
                if status == "awaiting_approval"
                else f"Gate state: {status}."
            ),
        },
        {
            "step": "5. Action Result",
            "status": action_status,
            "timestamp": updated_at,
            "detail": (
                "No automated action executed (rejected by operator)."
                if status == "rejected"
                else (
                    "Routed to manual handling (no training run)."
                    if status == "manual_action_required"
                    else (
                        "Allowlisted candidate action completed."
                        if status == "resolved"
                        else f"Current status: {status}."
                    )
                )
            ),
        },
    ]


def build_promotion_comparison_rows(
    promotion: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build per-class recall comparison rows highlighting gains and regressions."""
    current = promotion.get("current_recall") or {}
    candidate = promotion.get("candidate_recall") or {}
    classes = sorted(set(current.keys()) | set(candidate.keys()))
    rows: list[dict[str, Any]] = []
    for class_name in classes:
        curr_val = current.get(class_name)
        cand_val = candidate.get(class_name)
        delta = (
            round((cand_val - curr_val) * 100.0, 2)
            if isinstance(curr_val, (int, float)) and isinstance(cand_val, (int, float))
            else None
        )
        if delta is None:
            outcome = "NO DATA"
        elif delta < 0:
            outcome = "REGRESSED"
        elif delta > 0:
            outcome = "IMPROVED"
        else:
            outcome = "UNCHANGED"
        rows.append({
            "class": class_name,
            "current_recall_pct": round(curr_val * 100.0, 2) if isinstance(curr_val, (int, float)) else None,
            "candidate_recall_pct": round(cand_val * 100.0, 2) if isinstance(cand_val, (int, float)) else None,
            "delta_pp": delta,
            "status": outcome,
        })
    return rows
