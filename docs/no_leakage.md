# No Data Leakage

- `customerID` excluded.
- target excluded from X.
- raw data not modified.
- `preprocessor.fit` on X_train only.
- median/mode imputer fitted on train only.
- `StandardScaler` fitted on train only.
- `OneHotEncoder` categories fitted on train only.
- `handle_unknown='ignore'`.
- validation/test only transformed.
- stratified split.
- no resampling before split.
- class weights computed on train only.
- no test used for preprocessing decisions in code.
