from __future__ import annotations

import argparse
import json
from pathlib import Path

from monitoring.config import MonitoringConfig
from monitoring.service import MonitoringService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitoring data drift + concept drift Customer Churn"
    )
    parser.add_argument("--reference-data", type=Path, default=None)
    parser.add_argument("--current-data", type=Path, default=None)
    parser.add_argument("--predictions-path", type=Path, default=None)
    parser.add_argument("--ground-truth-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--monitoring-dir", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--min-current-rows", type=int, default=None)
    parser.add_argument("--min-labels", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = MonitoringConfig.from_env()

    if args.monitoring_dir:
        config = MonitoringConfig(
            **{
                **config.__dict__,
                "monitoring_dir": args.monitoring_dir,
                "reference_data_path": args.reference_data or args.monitoring_dir / "reference.csv",
                "predictions_path": args.predictions_path
                or args.monitoring_dir / "predictions.jsonl",
                "ground_truth_path": args.ground_truth_path
                or args.monitoring_dir / "ground_truth.jsonl",
            }
        )
    if args.reports_dir:
        config = MonitoringConfig(**{**config.__dict__, "reports_dir": args.reports_dir})

    service = MonitoringService(config=config)
    report = service.run_monitoring(
        reference_data_path=args.reference_data or service.config.reference_data_path,
        current_data_path=args.current_data,
        predictions_path=args.predictions_path,
        ground_truth_path=args.ground_truth_path,
        output_dir=args.output_dir,
        min_current_rows=args.min_current_rows,
        min_labels=args.min_labels,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
