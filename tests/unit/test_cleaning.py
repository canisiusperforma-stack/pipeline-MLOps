from __future__ import annotations

import numpy as np
import pandas as pd

from data.clean import clean_telco_churn
from data.schema import REQUIRED_RAW_COLUMNS


def valid_row(**overrides):
    row = {
        "customerID": "CUST-1",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": "358.2",
        "Churn": "No",
    }
    row.update(overrides)
    return row


def test_cleaning_preserves_number_of_rows():
    raw = pd.DataFrame([valid_row(customerID="A"), valid_row(customerID="B", Churn="Yes")])
    cleaned = clean_telco_churn(raw)
    assert len(cleaned) == len(raw)


def test_total_charges_blank_becomes_nan_without_dropping_row():
    raw = pd.DataFrame(
        [
            valid_row(customerID="A", tenure=0, TotalCharges=" "),
            valid_row(customerID="B"),
        ]
    )
    cleaned = clean_telco_churn(raw)
    assert len(cleaned) == 2
    assert np.isnan(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[0, "tenure"] == 0


def test_types_and_binary_target():
    raw = pd.DataFrame(
        [
            valid_row(
                Churn="yes",
                SeniorCitizen="1",
                tenure="3",
                MonthlyCharges="10.5",
                TotalCharges="30.5",
            )
        ]
    )
    cleaned = clean_telco_churn(raw)
    assert cleaned["SeniorCitizen"].dtype == np.dtype("int64")
    assert cleaned["tenure"].dtype == np.dtype("int64")
    assert cleaned["MonthlyCharges"].dtype == np.dtype("float64")
    assert cleaned["TotalCharges"].dtype == np.dtype("float64")
    assert cleaned.loc[0, "Churn"] == "Yes"
    assert cleaned.loc[0, "churn"] == 1


def test_missing_target_rejected():
    raw = pd.DataFrame([valid_row(Churn=None)])
    try:
        clean_telco_churn(raw)
    except ValueError:
        assert True
    else:
        raise AssertionError("Cible manquante non rejetée")


def test_no_dropna_or_drop_duplicates():
    raw = pd.DataFrame(
        [
            valid_row(customerID="A"),
            valid_row(customerID="A"),
            valid_row(customerID="B", TotalCharges=""),
        ]
    )
    cleaned = clean_telco_churn(raw)
    assert len(cleaned) == 3


def test_required_columns():
    assert len(REQUIRED_RAW_COLUMNS) == 21
