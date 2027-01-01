import os
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

API_BASE_URL = os.getenv("MLOPS_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = os.getenv("MLOPS_API_TOKEN", "")
WEBHOOK_TOKEN = os.getenv("MLOPS_WEBHOOK_TOKEN", "")


def auth_headers() -> dict[str, str]:
    session_token = st.session_state.get("auth_token")
    if session_token:
        return {"Authorization": f"Bearer {session_token}"}
    if API_TOKEN:
        return {"X-API-Token": API_TOKEN}
    return {}


def is_operator() -> bool:
    return bool(
        st.session_state.get("auth_token")
        and st.session_state.get("auth_role") == "operator"
    )


def api_get(path: str) -> Any:
    response = requests.get(
        f"{API_BASE_URL}{path}",
        headers=auth_headers(),
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None) -> Any:
    response = requests.post(
        f"{API_BASE_URL}{path}",
        headers=auth_headers(),
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="Agentic MLOps Console", page_icon="🛠️", layout="wide")
st.title("Agentic MLOps Console")
st.caption(f"API: {API_BASE_URL}")

with st.sidebar:
    st.header("Sign in")
    if st.session_state.get("auth_token"):
        st.success(
            f"Signed in as **{st.session_state.get('auth_username')}** "
            f"(`{st.session_state.get('auth_role')}`)"
        )
        if st.button("Sign out"):
            for key in ("auth_token", "auth_username", "auth_role"):
                st.session_state.pop(key, None)
            st.rerun()
    else:
        st.caption(
            "Approving, rejecting, and labelling require a named operator account. "
            "Create one with `python -m scripts.create_user --username admin --role operator`."
        )
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in")
            if submitted:
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/auth/login",
                        json={"username": username, "password": password},
                        timeout=10,
                    )
                    response.raise_for_status()
                    session = response.json()
                    st.session_state["auth_token"] = session["access_token"]
                    st.session_state["auth_username"] = session["username"]
                    st.session_state["auth_role"] = session["role"]
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Sign-in failed: {exc}")

    st.divider()
    st.header("Service health")
    if st.button("Refresh health"):
        st.rerun()
    try:
        health = requests.get(f"{API_BASE_URL}/health/ready", timeout=5)
        st.metric("Readiness", "Ready" if health.ok else "Not ready")
        st.json(health.json())
    except requests.RequestException as exc:
        st.error(f"API unavailable: {exc}")

monitoring_tab, alerts_tab, incidents_tab, feedback_tab, runs_tab = st.tabs(
    ["Model monitoring", "Synthetic alerts", "Incidents", "Flagged cases", "MLflow runs"]
)

with monitoring_tab:
    st.subheader("Prediction monitoring")
    st.caption(
        "The API records prediction metadata, not images. "
        "Monitoring is isolated by model ID and model version."
    )
    if st.button("Refresh monitoring"):
        st.rerun()
    try:
        model_entries = api_get("/models").get("models", [])
        model_ids = [item["model_id"] for item in model_entries]
        selected_model_id = st.selectbox("Model", model_ids, key="monitoring-model")
        monitoring = api_get(f"/monitoring/status?model_id={selected_model_id}")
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
                "model_id": monitoring["model_id"],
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
    try:
        configured_models = api_get("/models").get("models", [])
        model_ids = [item["model_id"] for item in configured_models]
        selected_model_id = (
            st.selectbox("Model ID", model_ids, key="alert-model")
            if model_ids
            else None
        )
        if selected_model_id is None:
            st.error("No configured models are available.")
    except requests.RequestException as exc:
        st.error(f"Could not load configured models: {exc}")
        selected_model_id = None
    alert_kind = st.selectbox("Alert type", ["data_drift", "modality_mismatch"])
    if alert_kind == "data_drift":
        alert = {
            "status": "firing",
            "labels": {
                "alertname": "demo_data_drift",
                "severity": "warning",
                "incident_type": "data_drift",
                "model_id": selected_model_id,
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
                "model_id": selected_model_id,
            },
            "annotations": {
                "summary": "Text input routed to an image classifier",
                "description": "Synthetic modality mismatch for manual review.",
            },
        }
    st.json(alert)
    if not WEBHOOK_TOKEN:
        st.warning("Set `MLOPS_WEBHOOK_TOKEN` in `.env` to send synthetic alerts.")
    if st.button("Send firing alert", disabled=selected_model_id is None or not WEBHOOK_TOKEN):
        try:
            response = requests.post(
                f"{API_BASE_URL}/webhook/alertmanager",
                headers={"Authorization": f"Bearer {WEBHOOK_TOKEN}"},
                json={"alerts": [alert]},
                timeout=10,
            )
            response.raise_for_status()
            st.success(f"Created: {', '.join(response.json()['incident_ids'])}")
        except requests.RequestException as exc:
            st.error(f"Could not create alert: {exc}")

with incidents_tab:
    st.subheader("Incident queue")
    if not is_operator():
        st.info("Sign in as an operator in the sidebar to approve or reject incidents.")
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
                        if st.button(
                            "Approve",
                            key=f"approve-{incident['incident_id']}",
                            disabled=not is_operator(),
                        ):
                            try:
                                api_post(f"/webhook/approve/{incident['incident_id']}")
                                st.rerun()
                            except requests.RequestException as exc:
                                st.error(f"Approval failed: {exc}")
                    with reject_col:
                        if st.button(
                            "Reject",
                            key=f"reject-{incident['incident_id']}",
                            disabled=not is_operator(),
                        ):
                            try:
                                api_post(f"/webhook/reject/{incident['incident_id']}")
                                st.rerun()
                            except requests.RequestException as exc:
                                st.error(f"Rejection failed: {exc}")
    except requests.RequestException as exc:
        st.error(f"Could not load incidents: {exc}")

with feedback_tab:
    st.subheader("Flagged cases")
    if not is_operator():
        st.info("Sign in as an operator in the sidebar to label flagged cases.")
    try:
        cases = api_get("/feedback/cases").get("cases", [])
        if not cases:
            st.info("No flagged cases yet.")
        for case in cases:
            title = (
                f"{case['model_id']} · "
                f"{'labelled' if case['label'] else 'unlabelled'} · "
                f"{case['case_id'][:8]}"
            )
            with st.expander(title):
                st.json(case)
                if case["labelable"] and case["label"] is None:
                    label = st.text_input(
                        "Reviewer label",
                        key=f"feedback-label-{case['case_id']}",
                        disabled=not is_operator(),
                    )
                    if st.button(
                        "Save label",
                        key=f"feedback-save-{case['case_id']}",
                        disabled=not is_operator(),
                    ):
                        try:
                            api_post(
                                f"/feedback/cases/{case['case_id']}/label",
                                {"label": label},
                            )
                            st.success("Label saved and flagged image deleted.")
                            st.rerun()
                        except requests.RequestException as exc:
                            st.error(f"Could not label case: {exc}")
                elif not case["labelable"]:
                    st.warning("This model is configured with image retention off.")
    except requests.RequestException as exc:
        st.error(f"Could not load flagged cases: {exc}")

with runs_tab:
    st.subheader("MLflow experiment runs and incident events")
    try:
        runs = api_get("/mlflow/runs").get("runs", [])
        st.dataframe(runs, use_container_width=True, hide_index=True)
    except requests.RequestException as exc:
        st.error(f"Could not load MLflow runs: {exc}")
