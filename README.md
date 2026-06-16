# Loan Approval Prediction

A machine learning pipeline that predicts whether a loan application will be approved based on applicant financial and demographic data.

---

## Overview

This project covers the full ML workflow — from raw data ingestion and exploratory analysis to feature engineering, model training, and evaluation — using three classification algorithms.

---

## Dataset

**File:** `loan_approval_data.csv`

### Key Features

| Feature | Type | Description |
|---|---|---|
| `Applicant_Income` | Numerical | Primary applicant's income |
| `Coapplicant_Income` | Numerical | Co-applicant's income |
| `Credit_Score` | Numerical | Applicant's credit score |
| `DTI_Ratio` | Numerical | Debt-to-income ratio |
| `Savings` | Numerical | Savings amount |
| `Education_Level` | Categorical | Education qualification |
| `Employment_Status` | Categorical | Employment type |
| `Marital_Status` | Categorical | Marital status |
| `Loan_Purpose` | Categorical | Purpose of the loan |
| `Property_Area` | Categorical | Urban / Semi-urban / Rural |
| `Gender` | Categorical | Applicant's gender |
| `Employer_Category` | Categorical | Category of employer |
| `Loan_Approved` | Target | `Yes` / `No` |

---

## Project Structure

```
├── loan_approval_data.csv    # Raw dataset
└── loan_approval.py          # Main script (full pipeline)
```

---

## Pipeline

### 1. Data Preprocessing
- Loads the CSV and inspects schema with `df.info()`
- Imputes missing values:
  - **Numerical columns** → mean imputation (`SimpleImputer`)
  - **Categorical columns** → most-frequent imputation

### 2. Exploratory Data Analysis (EDA)
- **Class balance** — pie chart of `Loan_Approved` distribution
- **Employer category** — bar chart of employer type counts
- **Income distributions** — histograms for applicant and co-applicant income
- **Box plots** — income, credit score, DTI ratio, and savings split by loan approval
- **Credit score distribution** — histogram with approval hue
- **Correlation heatmap** — all numerical features

### 3. Encoding
- `Education_Level` → Label Encoding (ordinal)
- `Loan_Approved` → Label Encoding (0 / 1)
- `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, `Employer_Category` → One-Hot Encoding (`drop="first"` to avoid multicollinearity)

### 4. Train / Test Split & Scaling
- 80 / 20 split with `random_state=42`
- `StandardScaler` applied to both splits (fit on train only)

### 5. Model Training & Evaluation

Three classifiers are trained and compared:

| Model | Key Notes |
|---|---|
| Logistic Regression | Linear baseline |
| K-Nearest Neighbors | `n_neighbors=5` |
| Gaussian Naive Bayes | Probabilistic; best precision in baseline run |

**Metrics reported for each model:**
- Accuracy, Precision, Recall, F1-Score, Confusion Matrix

### 6. Feature Engineering
Two polynomial features are added to capture non-linear effects:
- `DTI_Ratio_sq` = DTI_Ratio²
- `Credit_Score_sq` = Credit_Score²

The original `DTI_Ratio` and `Credit_Score` columns are then dropped, and all three models are retrained and re-evaluated.

---

## Requirements

```
pandas
numpy
scikit-learn
seaborn
matplotlib
```

Install with:

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

---

## Usage

```bash
python loan_approval.py
```

Ensure `loan_approval_data.csv` is in the same directory before running.

---

## Results Summary

> Naive Bayes achieved the best **precision** in the baseline run, making it the preferred model when minimising false approvals (Type I errors) is the priority. Re-run the script after feature engineering to compare updated scores.

---

## Notes

- `Applicant_ID` is dropped before modelling as it carries no predictive signal.
- One-Hot Encoding uses `drop="first"` to prevent dummy variable trap.
- Scaler is always fit on training data and only *transformed* on test data to prevent data leakage.
