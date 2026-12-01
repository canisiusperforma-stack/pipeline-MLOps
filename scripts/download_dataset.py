from __future__ import annotations

import argparse
from pathlib import Path

from data.ingest import TELCO_CHURN_URL, download_telco_churn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Télécharge IBM Telco Customer Churn en CSV brut")
    parser.add_argument(
        "--destination", type=Path, default=Path("data/raw/telco_customer_churn.csv")
    )
    parser.add_argument("--url", type=str, default=TELCO_CHURN_URL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = download_telco_churn(args.destination, args.url)
    print(f"Dataset téléchargé: {output}")


if __name__ == "__main__":
    main()
