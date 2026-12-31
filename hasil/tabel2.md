Table 2. Threshold sweep with cost, performance, and group fairness measures for calibrated XGBoost (mean per test fold of 20,000 applications over 15 folds; total cost assumes FN:FP = 5:1, in units of one rejected creditworthy applicant; fairness measures compare applicants under 30 and aged 30 or over)

| Threshold | TP | FP | FN | Recall | Precision | Total cost | Selection-rate difference | TPR difference |
|---|---|---|---|---|---|---|---|---|
| 0.10 | 931.9 | 4,295.5 | 682.7 | 0.5772 | 0.1783 | 7,708.8 | 0.2070 | 0.1806 |
| 0.20 | 386.9 | 936.7 | 1,227.7 | 0.2396 | 0.2927 | 7,075.4 | 0.0713 | 0.1163 |
| 0.30 | 131.2 | 204.5 | 1,483.4 | 0.0813 | 0.3918 | 7,621.5 | 0.0182 | 0.0406 |
| 0.40 | 38.4 | 39.3 | 1,576.2 | 0.0238 | 0.4985 | 7,920.3 | 0.0040 | 0.0117 |
| 0.50 | 8.3 | 7.3 | 1,606.3 | 0.0052 | 0.5386 | 8,038.7 | 0.0008 | 0.0055 |
| 0.15 (cost-optimal at 5:1) | 602.6 | 1,956.1 | 1,012.0 | 0.3732 | 0.2356 | 7,016.1 | 0.1273 | 0.1574 |
