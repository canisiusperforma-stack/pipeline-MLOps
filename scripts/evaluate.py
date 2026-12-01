from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from data.schema import CLEAN_TARGET_COLUMN
from models.evaluate import evaluate_saved_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évalue indépendamment un modèle sauvegardé")
    parser.add_argument("--params-file", type=Path, default=Path("params.yaml"))
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-column", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    return parser.parse_args()


def load_yaml_params(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> None:
    args = parse_args()
    params = load_yaml_params(args.params_file)
    evaluation = params.get("evaluation", {})

    model_path = args.model_path or Path(
        evaluation.get("model_path", "models/best_model_pipeline.joblib")
    )
    data_path = args.data_path or Path(evaluation.get("data_path", "data/processed/test.csv"))
    output_dir = args.output_dir or Path(evaluation.get("output_dir", "reports/metrics/evaluation"))
    target_column = args.target_column or evaluation.get("target_column", CLEAN_TARGET_COLUMN)

    threshold = args.threshold
    if threshold is None:
        threshold = evaluation.get("threshold")

    result = evaluate_saved_model(
        model_path=model_path,
        data_path=data_path,
        output_dir=output_dir,
        target_column=target_column,
        threshold=threshold,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
