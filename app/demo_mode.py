"""Isolated demo mode paths and guarded reset helper.

When `MLOPS_DEMO_MODE=1`, all mutable runtime state (SQLite databases, MLflow
tracking DB & artifacts, flagged images, and copied models) is confined to
`demo_runtime/`. Resetting demo data refuses to run outside demo mode and
refuses to delete anything outside the resolved demo directory.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


DEMO_DIRECTORY_NAME = "demo_runtime"
DEMO_MLFLOW_EXPERIMENT_NAME = "Agentic_MLOps_Demo_Local"


@dataclass(frozen=True)
class DemoPaths:
    root: Path
    incident_database: Path
    checkpoint_database: Path
    feedback_database: Path
    auth_database: Path
    mlflow_database: Path
    mlflow_artifact_directory: Path
    flagged_image_directory: Path
    models_directory: Path

    @property
    def mlflow_tracking_uri(self) -> str:
        return f"sqlite:///{self.mlflow_database.as_posix()}"


def get_demo_paths(base_dir: Path, demo_root: Path | None = None) -> DemoPaths:
    root = (demo_root or (base_dir / DEMO_DIRECTORY_NAME)).resolve()
    return DemoPaths(
        root=root,
        incident_database=root / "incidents.db",
        checkpoint_database=root / "checkpoints.db",
        feedback_database=root / "feedback.db",
        auth_database=root / "auth.db",
        mlflow_database=root / "mlflow.db",
        mlflow_artifact_directory=root / "mlartifacts",
        flagged_image_directory=root / "flagged_images",
        models_directory=root / "models",
    )


def prepare_demo_model_copy(
    source_model_path: Path,
    demo_paths: DemoPaths,
    *,
    demo_mode: bool,
) -> Path:
    if not demo_mode:
        raise RuntimeError("Demo model copy requires demo mode to be enabled.")
    if not source_model_path.is_file():
        raise FileNotFoundError(f"Source model not found: {source_model_path}")
    demo_paths.models_directory.mkdir(parents=True, exist_ok=True)
    destination = (demo_paths.models_directory / source_model_path.name).resolve()
    if destination.parent != demo_paths.models_directory.resolve():
        raise ValueError("Refusing to write demo model outside demo models directory.")
    if not destination.exists() or destination.stat().st_size != source_model_path.stat().st_size:
        shutil.copy2(source_model_path, destination)
    return destination


def _validate_safe_demo_root(demo_root: Path, base_dir: Path) -> Path:
    resolved_root = demo_root.resolve()
    resolved_base = base_dir.resolve()
    if resolved_root == resolved_base:
        raise ValueError("Refusing to reset project root directory.")
    if resolved_root == resolved_root.parent:
        raise ValueError("Refusing to reset filesystem root directory.")
    if resolved_root.name != DEMO_DIRECTORY_NAME:
        raise ValueError(
            f"Refusing to reset '{resolved_root}'; folder name must be '{DEMO_DIRECTORY_NAME}'."
        )
    try:
        resolved_root.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to reset '{resolved_root}'; it must reside inside '{resolved_base}'."
        ) from exc
    return resolved_root


def reset_demo_data(
    demo_root: Path,
    base_dir: Path,
    *,
    demo_mode: bool,
) -> dict[str, object]:
    """Delete files strictly inside `demo_runtime/`.

    Refuses to run when `demo_mode` is False or when the target folder is not
    a `demo_runtime` subdirectory under `base_dir`.
    """
    if not demo_mode:
        raise RuntimeError(
            "Reset demo data is disabled outside demo mode (set MLOPS_DEMO_MODE=1)."
        )
    safe_root = _validate_safe_demo_root(demo_root, base_dir)
    removed_entries: list[str] = []
    if safe_root.exists():
        for child in sorted(safe_root.iterdir()):
            resolved_child = child.resolve()
            resolved_child.relative_to(safe_root)
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(resolved_child)
            else:
                resolved_child.unlink()
            removed_entries.append(child.name)
    safe_root.mkdir(parents=True, exist_ok=True)
    return {
        "reset": True,
        "demo_root": str(safe_root),
        "removed": removed_entries,
    }
