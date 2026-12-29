import argparse

from app.config import BASE_MODEL_PATH, TRAINING_DATA_DIRECTORY
from app.training import train_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Keras image classifier with LoRA.")
    parser.add_argument("--model", default=BASE_MODEL_PATH.name)
    parser.add_argument("--incident", required=True)
    args = parser.parse_args()
    train_candidate(
        model_name=args.model,
        incident_id=args.incident,
        dataset_directory=TRAINING_DATA_DIRECTORY,
        base_model_path=BASE_MODEL_PATH,
    )


if __name__ == "__main__":
    main()
