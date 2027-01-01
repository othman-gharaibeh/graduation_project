import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parent.parent / ".env")

BASE_URL = os.getenv("MLOPS_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TOKEN = os.getenv("MLOPS_API_TOKEN")
if not TOKEN:
    raise SystemExit("Set MLOPS_API_TOKEN before running this demo.")
HEADERS = {"X-API-Token": TOKEN}


def wait_for_approval(incident_id: str) -> dict:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        response = requests.get(
            f"{BASE_URL}/incidents/{incident_id}",
            headers=HEADERS,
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


def send_alert(alert: dict) -> str:
    response = requests.post(
        f"{BASE_URL}/webhook/alertmanager",
        json={"alerts": [alert]},
        timeout=10,
    )
    response.raise_for_status()
    incident_ids = response.json()["incident_ids"]
    if len(incident_ids) != 1:
        raise RuntimeError(f"Expected one incident, got {incident_ids}")
    return incident_ids[0]


def main() -> int:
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
    wait_for_approval(drift_id)
    rejected = requests.post(
        f"{BASE_URL}/webhook/reject/{drift_id}",
        headers=HEADERS,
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
    wait_for_approval(modality_id)
    approved = requests.post(
        f"{BASE_URL}/webhook/approve/{modality_id}",
        headers=HEADERS,
        timeout=10,
    )
    approved.raise_for_status()

    runs_response = requests.get(
        f"{BASE_URL}/mlflow/runs",
        headers=HEADERS,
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
