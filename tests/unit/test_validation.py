from __future__ import annotations

import pandas as pd
import pytest

from data.clean import clean_telco_churn
from data.validation import (
    DataValidationError,
    validate_cleaned_telco_churn,
    validate_raw_telco_churn,
)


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


def test_raw_validation_accepts_minimal_valid_telco():
    raw = pd.DataFrame([valid_row(customerID="A"), valid_row(customerID="B", Churn="Yes")])
    validate_raw_telco_churn(raw)


def test_raw_validation_rejects_missing_target():
    raw = pd.DataFrame([valid_row(Churn=None)])
    with pytest.raises(DataValidationError):
        validate_raw_telco_churn(raw)


def test_raw_validation_rejects_duplicate_customer_id():
    raw = pd.DataFrame([valid_row(customerID="A"), valid_row(customerID="A")])
    with pytest.raises(DataValidationError):
        validate_raw_telco_churn(raw)


def test_cleaned_validation_accepts_total_charges_nan():
    raw = pd.DataFrame(
        [
            valid_row(customerID="A", TotalCharges=" "),
            valid_row(customerID="B", Churn="Yes"),
        ]
    )
    cleaned = clean_telco_churn(raw)
    validate_cleaned_telco_churn(cleaned)


def test_cleaned_validation_rejects_non_binary_target():
    raw = pd.DataFrame([valid_row(customerID="A"), valid_row(customerID="B", Churn="Yes")])
    cleaned = clean_telco_churn(raw)
    cleaned.loc[0, "churn"] = 2
    with pytest.raises(DataValidationError):
        validate_cleaned_telco_churn(cleaned)
