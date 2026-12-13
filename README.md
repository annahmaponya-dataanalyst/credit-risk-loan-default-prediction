# Credit Risk & Loan Default Prediction (Python | Scikit-Learn)

## Business Objective
Financial institutions and lenders lose significant capital to non-performing loans while risking lost revenue if underwriting rules are overly restrictive. This project analyzes **32,581 consumer loan records** to identify the primary financial and behavioral drivers of loan default and compare predictive classification models for credit risk scoring.

## Dataset & Data Cleaning
* **Source:** Public Credit Risk Dataset (`32,581` records, `12` features) covering borrower demographics, income, employment tenure, home ownership, credit history, loan grade, and default status (`loan_status`: `0` = Paid, `1` = Default).
* **Data Wrangling & Quality Control:**
  * Removed unrealistic data-entry outliers (`person_age > 100` up to 144 years; `person_emp_length > 60` up to 123 years).
  * Imputed missing values in `person_emp_length` (`895` rows) and `loan_int_rate` (`3,116` rows) using median imputation to preserve skewed distributions.
  * Removed `165` duplicate records, resulting in **32,409 clean observations** with zero missing values.
* **Feature Engineering:** Created `annual_interest_cost` and `interest_to_income_ratio` to capture annual debt-servicing pressure relative to borrower income.

## Exploratory Data Analysis
![Exploratory Data Analysis](eda_credit_risk.png)

* **Class Imbalance:** Approximately **78.2%** of loans were repaid while **21.8%** defaulted, requiring stratified sampling and ROC-AUC / Precision-Recall evaluation rather than raw accuracy alone.
* **Credit Grade Risk Cliff:** Default rates rise steadily from Grades A–C (~10%-21%) before jumping sharply to nearly **60% in Grade D** and **over 95% in Grade G**.
* **Debt-to-Income Pressure:** Defaulted borrowers exhibit a substantially higher median loan-to-income ratio (~24%) than non-defaulters (~13%).

## Model Performance Comparison
Both models were evaluated on a stratified 20% hold-out test set (`6,482` loans):

| Model | ROC-AUC | Accuracy | Default Precision (Class 1) | Default Recall (Class 1) | Default F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (Class-Balanced) | 0.8722 | 80% | 0.53 | **0.78** | 0.63 |
| **Gradient Boosting Classifier** | **0.9442** | **94%** | **0.96** | 0.74 | **0.84** |

![Model Results and Feature Importance](model_results_credit_risk.png)

## Key Drivers & Business Recommendations
1. **Enforce Debt-to-Income & Interest-Burden Caps:** `loan_percent_income` and the engineered `interest_to_income_ratio` rank among the top predictors of default[cite: 14]. Applicants whose total loan exceeds **25%-30% of annual income** should require secondary affordability verification or reduced principal limits.
2. **Tighten Underwriting for High-Risk Grades & Renter Profiles:** Borrowers in **Loan Grades D-G** and renters (`person_home_ownership_RENT`) show markedly higher default concentrations and should face tiered risk-based pricing or collateral requirements[cite: 13, 14].
3. **Deploy Two-Stage Risk Screening:** Use **Gradient Boosting** (`0.9442` ROC-AUC, `96%` precision) for automated high-confidence risk flagging, while routing borderline applications flagged by the high-recall **Logistic Regression** model (`78%` recall) to manual credit review.

## Tools Used
* **Python:** `pandas`, `NumPy`, `scikit-learn`, `Matplotlib`, `Seaborn`
* **Environment:** Google Colab & GitHub
