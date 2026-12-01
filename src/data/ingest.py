from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

TELCO_CHURN_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def download_telco_churn(destination: str | Path, url: str = TELCO_CHURN_URL) -> Path:
    """Télécharge le dataset brut sans modifier les données."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, destination)
    return destination


def read_raw_csv(path: str | Path) -> pd.DataFrame:
    """Lit un CSV brut sans supprimer les lignes."""
    return pd.read_csv(
        path,
        keep_default_na=True,
        na_values=["", " ", "NA", "N/A", "null", "None", "nan", "NaN"],
    )
