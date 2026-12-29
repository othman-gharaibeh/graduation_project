import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExecutionResult:
    status: str
    stdout: str = ""
    stderr: str = ""


def execute_allowlisted_command(command: str, lora_script: Path) -> ExecutionResult:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return ExecutionResult(status="manual_action_required")

    if (
        len(tokens) == 6
        and tokens[0] in ("python", "python3")
        and tokens[1] == "lora_finetune.py"
        and tokens[2] == "--model"
        and tokens[4] == "--incident"
    ):
        safe_command = [sys.executable, str(lora_script), "--model", tokens[3], "--incident", tokens[5]]
        process = subprocess.run(safe_command, capture_output=True, text=True)
        if process.returncode != 0:
            return ExecutionResult(
                status="remediation_failed",
                stdout=process.stdout,
                stderr=process.stderr,
            )
        return ExecutionResult(status="resolved", stdout=process.stdout)

    return ExecutionResult(status="manual_action_required")

