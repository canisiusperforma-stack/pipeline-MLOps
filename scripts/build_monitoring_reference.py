from __future__ import annotations

import argparse
import json
from pathlib import Path

from monitoring.reference_data import build_reference_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construit data/monitoring/reference.csv")
    parser.add_argument("--input", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/monitoring/reference.csv"))
    parser.add_argument(
        "--model-path", type=Path, default=Path("models/best_model_pipeline.joblib")
    )
    parser.add_argument("--target-column", type=str, default="churn")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--reference-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference = build_reference_data(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model_path if args.model_path.exists() else None,
        target_column=args.target_column,
        random_state=args.random_state,
        reference_size=args.reference_size,
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "n_rows": len(reference),
                "columns": list(reference.columns),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
