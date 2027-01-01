import os
from pathlib import Path

from dotenv import load_dotenv

from app.demo_mode import DEMO_MLFLOW_EXPERIMENT_NAME, get_demo_paths


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DEMO_MODE = os.getenv("MLOPS_DEMO_MODE", "0").strip().lower() in {"1", "true", "yes"}
DEMO_ROOT = Path(os.getenv("MLOPS_DEMO_ROOT", BASE_DIR / "demo_runtime"))
DEMO_PATHS = get_demo_paths(BASE_DIR, DEMO_ROOT)

MODEL_DIRECTORY = Path(os.getenv("MLOPS_MODEL_DIRECTORY", BASE_DIR / "models"))
MODEL_CONFIG_DIRECTORY = Path(
    os.getenv("MLOPS_MODEL_CONFIG_DIRECTORY", BASE_DIR / "config" / "models")
)
DEFAULT_MODEL_ID = "fracture"
LORA_SCRIPT = Path(os.getenv("MLOPS_LORA_SCRIPT", BASE_DIR / "lora_finetune.py"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    DEMO_PATHS.mlflow_tracking_uri
    if DEMO_MODE
    else f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}",
)
MLFLOW_ARTIFACT_DIRECTORY = Path(
    os.getenv(
        "MLFLOW_ARTIFACT_DIRECTORY",
        DEMO_PATHS.mlflow_artifact_directory
        if DEMO_MODE
        else BASE_DIR / "mlartifacts" / "local_runs",
    )
)
MLFLOW_EXPERIMENT_NAME = (
    DEMO_MLFLOW_EXPERIMENT_NAME
    if DEMO_MODE
    else "Agentic_MLOps_Remediation_Local"
)
INCIDENT_DATABASE = Path(
    os.getenv(
        "MLOPS_INCIDENT_DATABASE",
        DEMO_PATHS.incident_database if DEMO_MODE else BASE_DIR / "incidents.db",
    )
)
FEEDBACK_DATABASE = Path(
    os.getenv(
        "MLOPS_FEEDBACK_DATABASE",
        DEMO_PATHS.feedback_database if DEMO_MODE else BASE_DIR / "feedback.db",
    )
)
FLAGGED_IMAGE_DIRECTORY = Path(
    os.getenv(
        "MLOPS_FLAGGED_IMAGE_DIRECTORY",
        DEMO_PATHS.flagged_image_directory if DEMO_MODE else BASE_DIR / "data" / "flagged_images",
    )
)
CHECKPOINT_DATABASE = Path(
    os.getenv(
        "MLOPS_CHECKPOINT_DATABASE",
        DEMO_PATHS.checkpoint_database if DEMO_MODE else BASE_DIR / "checkpoints.db",
    )
)
AUTH_DATABASE = Path(
    os.getenv(
        "MLOPS_AUTH_DATABASE",
        DEMO_PATHS.auth_database if DEMO_MODE else BASE_DIR / "auth.db",
    )
)
CONFIDENCE_THRESHOLD = float(os.getenv("MLOPS_CONFIDENCE_THRESHOLD", "0.7"))
APPROVAL_API_TOKEN = os.getenv("MLOPS_API_TOKEN")
WEBHOOK_API_TOKEN = os.getenv("MLOPS_WEBHOOK_TOKEN")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TRAINING_DATA_DIRECTORY = Path(
    os.getenv("MLOPS_TRAINING_DATA_DIRECTORY", MODEL_DIRECTORY / "test")
)
BASE_MODEL_PATH = Path(
    os.getenv("MLOPS_BASE_MODEL", MODEL_DIRECTORY / "fracture_model.keras.zip")
)
MODEL_VERSION = os.getenv("MLOPS_MODEL_VERSION", BASE_MODEL_PATH.name)
MONITORING_WINDOW_SIZE = int(os.getenv("MLOPS_MONITORING_WINDOW_SIZE", "50"))
MONITORING_CLASS_DISTRIBUTION_THRESHOLD = float(
    os.getenv("MLOPS_MONITORING_CLASS_DISTRIBUTION_THRESHOLD", "0.3")
)
MONITORING_CONFIDENCE_DROP_THRESHOLD = float(
    os.getenv("MLOPS_MONITORING_CONFIDENCE_DROP_THRESHOLD", "0.15")
)
MONITORING_ALERT_COOLDOWN_SECONDS = int(
    os.getenv("MLOPS_MONITORING_ALERT_COOLDOWN_SECONDS", "3600")
)
CANDIDATE_MODEL_DIRECTORY = Path(
    os.getenv("MLOPS_CANDIDATE_MODEL_DIRECTORY", MODEL_DIRECTORY / "candidates")
)
TRAINING_EPOCHS = int(os.getenv("MLOPS_TRAINING_EPOCHS", "3"))
TRAINING_BATCH_SIZE = int(os.getenv("MLOPS_TRAINING_BATCH_SIZE", "16"))
LORA_RANK = int(os.getenv("MLOPS_LORA_RANK", "8"))

