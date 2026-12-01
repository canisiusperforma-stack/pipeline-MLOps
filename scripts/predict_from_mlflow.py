from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from features.preprocessing import feature_columns
from models.mlflow_integration import (
    DEFAULT_MLFLOW_MODEL_ALIAS,
    DEFAULT_MLFLOW_REGISTERED_MODEL_NAME,
    DEFAULT_MLFLOW_TRACKING_URI,
    load_registered_model,
    model_uri_for_alias,
    model_uri_for_version,
)
from models.train import predict_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Charge un modèle MLflow Registry et prédit")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MLFLOW_REGISTERED_MODEL_NAME)
    parser.add_argument("--alias", type=str, default=DEFAULT_MLFLOW_MODEL_ALIAS)
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_MLFLOW_TRACKING_URI)
    parser.add_argument("--registry-uri", type=str, default=None)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument(
        "--output-csv", type=Path, default=Path("reports/metrics/mlflow_predictions.csv")
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model = load_registered_model(
        model_name=args.model_name,
        alias=None if args.version else args.alias,
        version=args.version,
        tracking_uri=args.tracking_uri,
        registry_uri=args.registry_uri or args.tracking_uri,
    )

    df = pd.read_csv(args.input_csv)
    X = df[feature_columns(df)].copy()

    score = predict_score(model, X)
    prediction = (score >= args.threshold).astype(int)

    output = pd.DataFrame(
        {
            "score": score,
            "prediction": prediction,
            "threshold": args.threshold,
        }
    )
    output = pd.concat([df.reset_index(drop=True), output], axis=1)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_csv, index=False)

    if args.version:
        model_uri = model_uri_for_version(args.model_name, args.version)
    else:
        model_uri = model_uri_for_alias(args.model_name, args.alias)

    print(
        json.dumps(
            {
                "model_uri": model_uri,
                "input_csv": str(args.input_csv),
                "output_csv": str(args.output_csv),
                "n_predictions": int(len(output)),
                "threshold": args.threshold,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
