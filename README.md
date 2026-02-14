# Credit Risk Modeling – Probability of Default (Logistic Regression)

## Summary

This project builds a credit risk model to estimate the **Probability of Default (PD)** of borrowers using a structured financial dataset.

A Logistic Regression model was trained with class imbalance handling and evaluated using banking-standard metrics (AUC & Gini).

Key results:
- AUC: ~0.87
- Gini: ~0.74
- Strong economic interpretability of key drivers
- Robust baseline model suitable for banking applications

## Dataset Overview

Dataset size: 32,581 observations  
After cleaning: 28,638 observations  

Main variables:

- Borrower characteristics (age, income, employment length)
- Loan characteristics (amount, interest rate, loan grade)
- Credit history indicators
- Target variable: `loan_status`
  - 0 → Non-default
  - 1 → Default

Default rate: ~21.8%

## Methodology

### Data Cleaning
- Removal of missing interest rates
- Handling missing employment length
- One-hot encoding of categorical variables
- Train/Test split (70/30) with stratification

### Feature Scaling
Numerical variables standardized using StandardScaler to ensure stable convergence.

### Model

Logistic Regression with:
- Class imbalance correction (`class_weight='balanced'`)
- Maximum iterations = 1000
- Random state fixed for reproducibility

## Model Performance

### Confusion Matrix

- Analysis of False Positives & False Negatives
- Particular attention to False Negatives (high credit risk impact)

### ROC Curve & AUC

- AUC ≈ 0.87  
- Good discrimination between default and non-default borrowers

### Banking Metric

Gini coefficient:

Gini = 2 × AUC − 1

Result:

Gini ≈ 0.74

This performance level is considered strong for a baseline PD model.


## Feature Importance (Logistic Coefficients)

Top drivers of default probability:

- loan_percent_income
- loan_grade_D
- loan_grade_E
- loan_int_rate
- person_home_ownership_RENT

Economic interpretation:

- Higher debt-to-income ratio increases default probability
- Lower credit grades significantly increase risk
- Higher interest rates correlate with higher risk
- Renting status associated with higher default probability

The model remains economically coherent and interpretable.

## Technical Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib


## Possible Improvements

- Cross-validation
- Hyperparameter tuning
- XGBoost / Random Forest comparison
- Calibration (Platt scaling / Isotonic regression)
- Feature selection
- SHAP values for explainability
- Incorporating LGD and EAD for full Expected Loss modeling


