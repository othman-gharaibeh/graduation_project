import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

API_BASE_URL = os.getenv("MLOPS_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("MLOPS_API_TOKEN", "")
HEADERS = {"X-API-Token": API_TOKEN}


def api_get(path: str) -> Any:
    response = requests.get(
        f"{API_BASE_URL}{path}",
        headers=HEADERS,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None) -> Any:
    response = requests.post(
        f"{API_BASE_URL}{path}",
        headers=HEADERS,
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Agentic MLOps Console", page_icon="🛠️", layout="wide")
st.title("Agentic MLOps Console")
st.caption(f"API: {API_BASE_URL}")

with st.sidebar:
    st.header("Service health")
    if st.button("Refresh health"):
        st.rerun()
    try:
        health = requests.get(f"{API_BASE_URL}/health/ready", timeout=5)
        st.metric("Readiness", "Ready" if health.ok else "Not ready")
        st.json(health.json())
    except requests.RequestException as exc:
        st.error(f"API unavailable: {exc}")

monitoring_tab, alerts_tab, incidents_tab, runs_tab = st.tabs(
    ["Model monitoring", "Synthetic alerts", "Incidents", "MLflow runs"]
)

with monitoring_tab:
    st.subheader("Prediction monitoring")
    st.caption(
        "The API records prediction metadata, not images. "
        "The first window per model version is the reference baseline."
    )
    if st.button("Refresh monitoring"):
        st.rerun()
    try:
        monitoring = api_get("/monitoring/status")
        st.metric("Monitor status", monitoring["status"])
        count_col, baseline_col, current_col = st.columns(3)
        count_col.metric("Predictions recorded", monitoring["prediction_count"])
        baseline_col.metric("Baseline samples", monitoring["baseline_size"])
        current_col.metric(
            "Comparison-window samples",
            monitoring["comparison_window_size"],
        )
        drift_col, confidence_col = st.columns(2)
        drift_distance = monitoring["class_distribution_distance"]
        confidence_drop = monitoring["confidence_drop"]
        drift_col.metric(
            "Class-distribution distance",
            "Not ready" if drift_distance is None else f"{drift_distance:.3f}",
        )
        confidence_col.metric(
            "Mean-confidence drop",
            "Not ready" if confidence_drop is None else f"{confidence_drop:.3f}",
        )
        if monitoring["drift_detected"]:
            st.warning(
                "Output drift detected: "
                + ", ".join(monitoring["drift_reasons"])
            )
        st.json(
            {
                "model_version": monitoring["model_version"],
                "baseline": monitoring["baseline"],
                "current_window": monitoring["current_window"],
                "thresholds": monitoring["thresholds"],
                "last_drift_alert_at": monitoring["last_drift_alert_at"],
            }
        )
    except requests.RequestException as exc:
        st.error(f"Could not load monitoring status: {exc}")

with alerts_tab:
    st.subheader("Generate a demo incident")
    alert_kind = st.selectbox("Alert type", ["data_drift", "modality_mismatch"])
    if alert_kind == "data_drift":
        alert = {
            "status": "firing",
            "labels": {
                "alertname": "demo_data_drift",
                "severity": "warning",
                "incident_type": "data_drift",
            },
            "annotations": {
                "summary": "Synthetic image feature drift detected",
                "description": "Demo-only drift alert; no model training is run.",
            },
        }
    else:
        alert = {
            "status": "firing",
            "labels": {
                "alertname": "demo_modality_mismatch",
                "severity": "warning",
                "incident_type": "modality_mismatch",
            },
            "annotations": {
                "summary": "Text input routed to an image classifier",
                "description": "Synthetic modality mismatch for manual review.",
            },
        }
    st.json(alert)
    if st.button("Send firing alert"):
        try:
            response = requests.post(
                f"{API_BASE_URL}/webhook/alertmanager",
                json={"alerts": [alert]},
                timeout=10,
            )
            response.raise_for_status()
            st.success(f"Created: {', '.join(response.json()['incident_ids'])}")
        except requests.RequestException as exc:
            st.error(f"Could not create alert: {exc}")

with incidents_tab:
    st.subheader("Incident queue")
    try:
        incidents = api_get("/incidents").get("incidents", [])
        if not incidents:
            st.info("No incidents yet.")
        for incident in incidents:
            title = (
                f"{incident['status']} · "
                f"{incident['alert_payload'].get('labels', {}).get('alertname', 'alert')} · "
                f"{incident['incident_id'][:8]}"
            )
            with st.expander(title):
                st.json(incident)
                if incident["status"] == "awaiting_approval":
                    approve_col, reject_col = st.columns(2)
                    with approve_col:
                        if st.button("Approve", key=f"approve-{incident['incident_id']}"):
                            try:
                                api_post(f"/webhook/approve/{incident['incident_id']}")
                                st.rerun()
                            except requests.RequestException as exc:
                                st.error(f"Approval failed: {exc}")
                    with reject_col:
                        if st.button("Reject", key=f"reject-{incident['incident_id']}"):
                            try:
                                api_post(f"/webhook/reject/{incident['incident_id']}")
                                st.rerun()
                            except requests.RequestException as exc:
                                st.error(f"Rejection failed: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not load incidents: {exc}")

with runs_tab:
    st.subheader("MLflow experiment runs and incident events")
    try:
        runs = api_get("/mlflow/runs").get("runs", [])
        st.dataframe(runs, use_container_width=True, hide_index=True)
    except requests.RequestException as exc:
        st.error(f"Could not load MLflow runs: {exc}")
