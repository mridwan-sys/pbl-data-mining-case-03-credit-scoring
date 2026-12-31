Table 1. Discrimination and calibration under repeated stratified cross-validation, before and after isotonic calibration (mean ± standard deviation over 15 folds)

| Model | Calibration | AUC-PR | AUC-ROC | Brier | ECE |
|---|---|---|---|---|---|
| Logistic regression | None | 0.2061 ± 0.0064 | 0.7298 ± 0.0062 | 0.0696 ± 0.0003 | 0.0028 ± 0.0011 |
| Logistic regression | Isotonic | 0.2044 ± 0.0060 | 0.7298 ± 0.0063 | 0.0696 ± 0.0003 | 0.0023 ± 0.0010 |
| Random forest | None | 0.2085 ± 0.0066 | 0.7189 ± 0.0055 | 0.0698 ± 0.0002 | 0.0073 ± 0.0014 |
| Random forest | Isotonic | 0.2093 ± 0.0064 | 0.7200 ± 0.0051 | 0.0696 ± 0.0003 | 0.0028 ± 0.0013 |
| XGBoost | None | 0.2198 ± 0.0065 | 0.7374 ± 0.0058 | 0.0691 ± 0.0004 | 0.0059 ± 0.0011 |
| XGBoost | Isotonic | 0.2241 ± 0.0069 | 0.7401 ± 0.0059 | 0.0688 ± 0.0003 | 0.0041 ± 0.0013 |
| LightGBM | None | 0.2170 ± 0.0076 | 0.7349 ± 0.0067 | 0.0692 ± 0.0004 | 0.0089 ± 0.0015 |
| LightGBM | Isotonic | 0.2216 ± 0.0077 | 0.7374 ± 0.0056 | 0.0689 ± 0.0003 | 0.0046 ± 0.0013 |
