# Data Dictionary — IBM Telco Customer Churn

Dataset : IBM Telco Customer Churn
Format : CSV
Rows : ~7043
Columns : 21
Target : `Churn` / `churn`
Identifier : `customerID` (not feature)
Random state : 42

## Raw → clean

- Raw file is never modified.
- `TotalCharges` raw blank → NaN → imputed in preprocessing on train only.
- `SeniorCitizen` → int64 0/1.
- `tenure` → int64 months.
- `MonthlyCharges` → float.
- `TotalCharges` → float.
- `Churn` Yes/No → `churn` 1/0.
- No arbitrary row removal.
- Duplicates and outliers are reported, not silently removed.

## Variables

| Column | Type | Meaning |
|---|---|---|
| customerID | string | Unique customer id, excluded from features |
| gender | categorical | Male / Female |
| SeniorCitizen | binary numeric | 0 / 1 |
| Partner | categorical | Yes / No |
| Dependents | categorical | Yes / No |
| tenure | numeric integer | Months as customer, 0 allowed |
| PhoneService | categorical | Yes / No |
| MultipleLines | categorical | Yes / No / No phone service |
| InternetService | categorical | DSL / Fiber optic / No |
| OnlineSecurity | categorical | Yes / No / No internet service |
| OnlineBackup | categorical | Yes / No / No internet service |
| DeviceProtection | categorical | Yes / No / No internet service |
| TechSupport | categorical | Yes / No / No internet service |
| StreamingTV | categorical | Yes / No / No internet service |
| StreamingMovies | categorical | Yes / No / No internet service |
| Contract | categorical | Month-to-month / One year / Two year |
| PaperlessBilling | categorical | Yes / No |
| PaymentMethod | categorical | Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic) |
| MonthlyCharges | numeric float | Monthly bill |
| TotalCharges | numeric float | Total billed, raw blank possible |
| Churn | target | Yes / No |
| churn | target binary | 1 Yes / 0 No, added |

## Features

Excluded : `customerID`, `Churn`, `churn`.
Numeric : `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`.
Categorical : `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`.
