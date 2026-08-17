# Loan Approval Prediction

## Project Overview

This project builds a supervised machine-learning model to predict whether a loan application will be approved or rejected based on borrower and loan-related features.

The project focuses on data preprocessing, class-imbalance handling, model comparison, evaluation using multiple classification metrics, threshold selection, and business-oriented interpretation.

## Dataset

The dataset contains 614 loan applications and 13 columns, including:

* Applicant income
* Coapplicant income
* Loan amount
* Loan term
* Credit history
* Education
* Employment status
* Property area
* Loan approval status

The target variable is `Loan_Status`.

* `Y` = Approved
* `N` = Rejected

## Data Preprocessing

The following preprocessing steps were performed:

* Checked dataset structure and data quality.
* Handled missing categorical values using mode imputation.
* Handled missing numerical values using median imputation.
* Removed `Loan_ID` from the model features because it is only an identifier.
* Encoded categorical variables using one-hot encoding.
* Scaled numerical variables using standardization.
* Split the dataset into 80% training and 20% testing data using stratification.

## Class Imbalance Handling

The target distribution was:

* Approved: 422 (68.73%)
* Rejected: 192 (31.27%)

Two imbalance-handling approaches were evaluated:

* Class weights
* SMOTE (Synthetic Minority Over-sampling Technique)

SMOTE was applied only to the training data to avoid data leakage.

## Models Compared

The following models were evaluated:

1. Logistic Regression with class weights
2. Decision Tree with class weights
3. Logistic Regression with SMOTE

## Model Performance

| Model                              | Accuracy | ROC-AUC | F1 - Rejected | F1 - Approved |
| ---------------------------------- | -------: | ------: | ------------: | ------------: |
| Logistic Regression (Class Weight) |     0.84 |   0.854 |          0.73 |          0.88 |
| Decision Tree (Class Weight)       |     0.78 |   0.735 |          0.62 |          0.85 |
| Logistic Regression (SMOTE)        |     0.81 |   0.873 |          0.68 |          0.87 |

Logistic Regression with SMOTE achieved the highest ROC-AUC of 0.873.

## Threshold Selection

The SMOTE Logistic Regression model was evaluated at multiple probability thresholds.

A threshold of **0.45** was selected as the suggested operating point for this case study because it provided a better balance for the rejected class than the default 0.50 threshold.

At a threshold of 0.45:

* Accuracy: 0.86
* Rejected precision: 0.86
* Rejected recall: 0.66
* Rejected F1: 0.75
* Approved precision: 0.86
* Approved recall: 0.95
* Approved F1: 0.91

## Business Interpretation

Credit history was the strongest feature in the fitted Logistic Regression model, indicating that it had a strong association with loan approval predictions.

Other influential features included property area, dependents, marital status, education, loan amount, and applicant income.

These coefficients represent model associations rather than causal relationships. A real lending system would require additional validation, fairness checks, regulatory controls, human review, and cost-sensitive threshold selection before deployment.

## Visualizations

The project includes:

* Model Performance Comparison
* ROC Curve Comparison
* Top 10 Logistic Regression Feature Influences

## Project Structure

```text
Loan-Approval-Prediction/
├── Loan_Approval_Prediction.ipynb
├── loan_prediction.csv
├── G1.png
├── G2.png
├── G3.png
├── README.md
└── .gitignore
```

## Technologies Used

* Python
* Pandas
* NumPy
* scikit-learn
* imbalanced-learn
* Matplotlib
* Jupyter Notebook

## Conclusion

The analysis shows that Logistic Regression with SMOTE provides strong class-separation performance, achieving the highest ROC-AUC among the evaluated models. A threshold of 0.45 provides a useful operating point for this case study, while real-world deployment would require further validation and business, fairness, and regulatory considerations.
