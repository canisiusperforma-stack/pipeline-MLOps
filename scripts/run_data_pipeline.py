from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from data.prepare_dataset import prepare_dataset
from data.schema import RANDOM_STATE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline automatisée de préparation Customer Churn"
    )
    parser.add_argument("--params-file", type=Path, default=Path("params.yaml"))
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--interim-dir", type=Path, default=None)
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--random-state", type=int, default=None)
    parser.add_argument("--validation-size", type=float, default=None)
    parser.add_argument("--test-size", type=float, default=None)
    return parser.parse_args()


def load_yaml_params(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def main() -> None:
    args = parse_args()
    params = load_yaml_params(args.params_file)
    data_params = params.get("data", {})

    raw_path = args.raw_path or Path(
        data_params.get("raw_path", "data/raw/telco_customer_churn.csv")
    )
    interim_dir = args.interim_dir or Path(data_params.get("interim_dir", "data/interim"))
    processed_dir = args.processed_dir or Path(data_params.get("processed_dir", "data/processed"))
    reports_dir = args.reports_dir or Path(data_params.get("reports_dir", "reports/metrics"))
    models_dir = args.models_dir or Path(data_params.get("models_dir", "models"))

    result = prepare_dataset(
        raw_path=raw_path,
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        models_dir=models_dir,
        random_state=args.random_state
        if args.random_state is not None
        else data_params.get("random_state", RANDOM_STATE),
        validation_size=args.validation_size
        if args.validation_size is not None
        else data_params.get("validation_size", 0.15),
        test_size=args.test_size
        if args.test_size is not None
        else data_params.get("test_size", 0.15),
    )
    print(json.dumps(result["split_summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
