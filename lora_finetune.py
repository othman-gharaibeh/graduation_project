import argparse

from app.config import BASE_MODEL_PATH, TRAINING_DATA_DIRECTORY
from app.training import train_candidate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deprecated Fracture demo retraining command."
    )
    parser.add_argument("--model", default=BASE_MODEL_PATH.name)
    parser.add_argument("--incident", required=True)
    args = parser.parse_args()
    raise SystemExit(
        "Fracture retraining is disabled; use "
        "python -m scripts.train_flowers_feedback --incident <incident_id>"
    )


if __name__ == "__main__":
    main()
