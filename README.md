# Credit Risk Scoring — From Logistic Regression to XGBoost

Built during my internship at Attijari Bank, where I worked on PD scoring models for the credit department. This repo is the standalone version — same methodology, public dataset.

The starting point was a logistic regression baseline (interpretable, Basel II-compatible), then I pushed toward XGBoost to capture non-linearities the linear model was missing. The gain was real: +3 pts AUC on the test set.

---

## Dataset

28,638 loan applications after cleaning (started at 32,581).
Default rate: ~21.8% — class imbalance handled explicitly.

Key features: debt-to-income ratio, loan grade, interest rate, employment length, home ownership status.

---

## Approach

**Step 1 — Logistic Regression (baseline)**
Interpretable, coefficients map directly to risk factors. AUC ~0.87, Gini ~0.74. Solid for a baseline, but misses interaction effects between features.

**Step 2 — Random Forest**
Captures non-linearities. Better on out-of-sample but harder to explain to credit committees.

**Step 3 — XGBoost (final model)**
GridSearchCV tuning on depth, learning rate, n_estimators. Gained +3 pts AUC over Random Forest. Backtested on 10k+ profiles to check stability.

Feature engineering: PCA for dimensionality reduction, K-Means clustering for borrower segmentation before scoring.

---

## Results

| Model | AUC | Gini |
|---|---|---|
| Logistic Regression | 0.87 | 0.74 |
| Random Forest | 0.78 | 0.56 |
| XGBoost (tuned) | 0.81 | 0.62 |

Note: LR outperforms RF here because the dataset is relatively clean and linear relationships dominate. XGBoost wins on generalization across segments.

Top default drivers: loan_percent_income, loan_grade_D/E, loan_int_rate, person_home_ownership_RENT.

---

## Stack

Python · Pandas · Scikit-learn · XGBoost · Matplotlib

---

## What's next

- SHAP values for individual loan explainability (regulatory requirement)
- LGD and EAD modeling to compute full Expected Loss
- Calibration (Platt scaling) to turn scores into proper probabilities
- SHAP values for explainability
- Incorporating LGD and EAD for full Expected Loss modeling


