import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from mlflow.tracking import MlflowClient

from app.config import MLFLOW_TRACKING_URI
from app.model_config import model_registry


REGISTERED_MODEL_NAME = "flowers_classifier"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manually roll back the Flowers current MLflow alias."
    )
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    try:
        version = client.get_model_version(
            REGISTERED_MODEL_NAME,
            args.version,
        )
    except Exception as exc:
        raise SystemExit(
            f"Flowers model version '{args.version}' was not found"
        ) from exc
    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "current",
        version.version,
    )
    parsed = urlparse(version.source)
    if parsed.scheme == "file":
        source = Path(url2pathname(parsed.path))
    else:
        source = Path(version.source)
    if not source.is_file():
        raise SystemExit(
            f"Rollback artifact is unavailable: {version.source}"
        )
    config = model_registry.get("flowers")
    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, config.model_path)
    print(
        json.dumps({
            "registered_model": REGISTERED_MODEL_NAME,
            "alias": "current",
            "version": version.version,
            "serving_model": str(config.model_path),
        }, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
