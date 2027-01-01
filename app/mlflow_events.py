from typing import Any

from mlflow.tracking import MlflowClient

from app.config import DEFAULT_MODEL_ID, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI


def log_incident_event(
    incident_id: str,
    event_type: str,
    incident_type: str,
    status: str,
    model_id: str = DEFAULT_MODEL_ID,
) -> str:
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(MLFLOW_EXPERIMENT_NAME)
    else:
        experiment_id = experiment.experiment_id

    run = client.create_run(
        experiment_id,
        tags={
            "mlflow.runName": f"{event_type}:{incident_id[:8]}",
            "event_type": event_type,
            "incident_id": incident_id,
            "incident_type": incident_type or "unknown",
            "incident_status": status,
            "model_id": model_id,
        },
    )
    client.set_terminated(run.info.run_id, status="FINISHED")
    return run.info.run_id


def list_mlflow_runs(limit: int = 100) -> list[dict[str, Any]]:
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        return []

    runs = client.search_runs(
        [experiment.experiment_id],
        max_results=limit,
        order_by=["attributes.start_time DESC"],
    )
    return [
        {
            "run_id": run.info.run_id,
            "run_name": run.data.tags.get("mlflow.runName", ""),
            "status": run.info.status,
            "start_time": run.info.start_time,
            "end_time": run.info.end_time,
            "params": run.data.params,
            "metrics": run.data.metrics,
            "tags": run.data.tags,
        }
        for run in runs
    ]
