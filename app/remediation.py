import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from app.config import LORA_SCRIPT
from app.model_config import ModelConfig


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    stdout: str = ""
    stderr: str = ""


def execute_allowlisted_action(
    action_name: str,
    incident_id: str,
    model_config: ModelConfig,
    lora_script: Path = LORA_SCRIPT,
) -> ExecutionResult:
    if action_name not in model_config.allowed_actions:
        return ExecutionResult(status="manual_action_required")

    if (
        action_name != "retrain_candidate"
        or model_config.retraining_method != "keras_dense_lora"
    ):
        raise ValueError(
            f"Unsupported configured action '{action_name}' for model "
            f"'{model_config.id}'"
        )

    safe_command = [
        sys.executable,
        str(lora_script),
        "--model",
        model_config.model_path.name,
        "--incident",
        incident_id,
    ]
    process = subprocess.run(safe_command, capture_output=True, text=True)
    if process.returncode != 0:
        return ExecutionResult(
            status="remediation_failed",
            stdout=process.stdout,
            stderr=process.stderr,
        )
    return ExecutionResult(status="resolved", stdout=process.stdout)

