import getpass
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_URL = os.getenv("MLOPS_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
WEBHOOK_TOKEN = os.getenv("MLOPS_WEBHOOK_TOKEN", "")
OPERATOR_USERNAME = os.getenv("MLOPS_OPERATOR_USERNAME", "")
OPERATOR_PASSWORD = os.getenv("MLOPS_OPERATOR_PASSWORD", "")


def sign_in_operator(
    base_url: str = BASE_URL,
    username: str = OPERATOR_USERNAME,
    password: str = OPERATOR_PASSWORD,
) -> dict[str, str]:
    user = username or input("Operator username: ").strip()
    secret = password or getpass.getpass(f"Password for {user}: ")
    if not user or not secret:
        raise SystemExit("Operator username and password are required.")
    response = requests.post(
        f"{base_url}/auth/login",
        json={"username": user, "password": secret},
        timeout=10,
    )
    response.raise_for_status()
    session = response.json()
    if session.get("role") != "operator":
        raise SystemExit(
            f"Account '{user}' has role '{session.get('role')}', not 'operator'."
        )
    return {"Authorization": f"Bearer {session['access_token']}"}


def wait_for_approval(incident_id: str, headers: dict[str, str]) -> dict:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        response = requests.get(
            f"{BASE_URL}/incidents/{incident_id}",
            headers=headers,
            timeout=10,
        )
        response.raise_for_status()
        incident = response.json()
        if incident["status"] == "awaiting_approval":
            return incident
        if incident["status"] not in ("processing",):
            raise RuntimeError(f"Incident {incident_id} reached {incident['status']}")
        time.sleep(1)
    raise TimeoutError(f"Incident {incident_id} did not reach approval in time")


def send_alert(alert: dict, webhook_token: str = WEBHOOK_TOKEN) -> str:
    if not webhook_token:
        raise SystemExit("Set MLOPS_WEBHOOK_TOKEN before running this demo.")
    response = requests.post(
        f"{BASE_URL}/webhook/alertmanager",
        headers={"Authorization": f"Bearer {webhook_token}"},
        json={"alerts": [alert]},
        timeout=10,
    )
    response.raise_for_status()
    incident_ids = response.json()["incident_ids"]
    if len(incident_ids) != 1:
        raise RuntimeError(f"Expected one incident, got {incident_ids}")
    return incident_ids[0]


def main() -> int:
    if not WEBHOOK_TOKEN:
        raise SystemExit("Set MLOPS_WEBHOOK_TOKEN before running this demo.")
    headers = sign_in_operator()

    drift_id = send_alert({
        "status": "firing",
        "labels": {
            "alertname": "e2e_data_drift",
            "severity": "warning",
            "model_id": "flowers",
        },
        "annotations": {
            "summary": "Synthetic data drift for E2E",
            "description": "Deterministic demo; remediation must be rejected.",
        },
    })
    wait_for_approval(drift_id, headers)
    rejected = requests.post(
        f"{BASE_URL}/webhook/reject/{drift_id}",
        headers=headers,
        timeout=10,
    )
    rejected.raise_for_status()

    modality_id = send_alert({
        "status": "firing",
        "labels": {
            "alertname": "e2e_modality_mismatch",
            "severity": "warning",
            "model_id": "flowers",
        },
        "annotations": {
            "summary": "Text routed to an image model",
            "description": "Input text modality does not match the served image classifier.",
        },
    })
    wait_for_approval(modality_id, headers)
    approved = requests.post(
        f"{BASE_URL}/webhook/approve/{modality_id}",
        headers=headers,
        timeout=10,
    )
    approved.raise_for_status()

    runs_response = requests.get(
        f"{BASE_URL}/mlflow/runs",
        headers=headers,
        timeout=10,
    )
    runs_response.raise_for_status()
    runs = runs_response.json()["runs"]
    events = {
        run["tags"].get("incident_id"): run["tags"].get("event_type")
        for run in runs
        if run["tags"].get("event_type")
    }
    expected = {
        drift_id: "incident_rejected",
        modality_id: "incident_approved",
    }
    if any(events.get(incident_id) != event for incident_id, event in expected.items()):
        raise AssertionError(f"Missing MLflow lifecycle events; expected {expected}, got {events}")
    print(f"PASS: rejected drift and manually approved modality incident; MLflow events {expected}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
