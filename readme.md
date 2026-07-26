# 🏦 Credit Risk / Loan Prediction

Predicting whether a loan applicant is likely to **default** (loan_status = 1) or **repay** (loan_status = 0) based on personal, financial, and credit history features.

---

## 📌 Problem Statement

Financial institutions need to assess the risk of lending to an applicant before approving a loan. This project builds a machine learning model that predicts loan default risk using applicant demographic, financial, and credit history data — helping automate and support the loan approval decision process.

---

## 📊 Dataset

The dataset contains information about loan applicants, including:

| Feature | Description |
|---|---|
| `person_age` | Age of the applicant |
| `person_income` | Annual income of the applicant |
| `person_emp_length` | Employment length (in years) |
| `person_home_ownership` | Home ownership status (RENT / OWN / MORTGAGE / OTHER) |
| `loan_intent` | Purpose of the loan (education, medical, personal, etc.) |
| `loan_grade` | Loan grade assigned (A–G) |
| `loan_amnt` | Loan amount requested |
| `loan_int_rate` | Interest rate on the loan |
| `loan_percent_income` | Loan amount as a percentage of income |
| `cb_person_cred_hist_length` | Length of credit history (in years) |
| `loan_status` | **Target variable** — 1 = default, 0 = non-default |

---

## ⚙️ Project Workflow

1. Problem Statement
2. Import Libraries
3. Load Dataset
4. Exploratory Data Analysis (EDA)
5. Data Cleaning
6. Handling Missing Values
7. Encoding Categorical Features
8. Feature Engineering
9. Feature Selection
10. Train-Test Split
11. Feature Scaling
12. Model Training (multiple algorithms)
13. Model Comparison & Evaluation
14. Performance Improvement (hyperparameter tuning)
15. Save Final Model
16. Build Streamlit Web App
17. Deployment

---

## 🧹 Data Cleaning Notes

- Missing values in `person_emp_length` and `loan_int_rate` were handled using **median imputation** (both distributions are right-skewed), with missingness checked against the target variable to rule out non-random patterns before imputing.
- Outliers such as unrealistic `person_age` (e.g., 100+) and `person_emp_length` values were reviewed and treated.
- Categorical features (`person_home_ownership`, `loan_intent`, `loan_grade`) were encoded using **LabelEncoder** before modeling.

---

## 🤖 Models Used

- Decision Tree Classifier
- Random Forest Classifier
- XGBoost Classifier
- Support Vector Machine (SVC)

**Model Selection & Tuning:**
- `train_test_split` for splitting data
- `cross_val_score` (cv=5) for cross-validation
- `RandomizedSearchCV` for hyperparameter tuning

### 📊 Model Results (Test Accuracy & 5-Fold CV Accuracy)

| Model | Test Accuracy | CV Accuracy (mean) |
|---|---|---|
| **Random Forest** | **0.9210** | **0.9011** |
| XGBoost | 0.9152 | 0.9084 |
| Decision Tree | 0.8791 | 0.8489 |
| SVM (SVC) | 0.7970 | 0.8006 |

**Best Model:** Random Forest Classifier — 92.1% test accuracy, ~90.1% average cross-validation accuracy. XGBoost performs comparably and trains faster, making it a strong alternative depending on deployment constraints (SVM was noticeably slower to train — ~1m 43s vs. <1s for the tree-based models — with the lowest accuracy, so it's not a good fit here).

---

## 📈 Evaluation Metrics

- Accuracy Score
- Classification Report (Precision, Recall, F1-score)

*(Since this is a credit risk problem, Recall and F1-score for the default class matter more than plain accuracy — missing a defaulter is costlier than a false alarm.)*

---

## 🖥️ Tech Stack

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn (Decision Tree, Random Forest, SVM, LabelEncoder, model_selection, metrics)
- XGBoost
- Streamlit (for deployment)

---

## 📂 Project Structure

```
credit-risk-prediction/
│
├── data/
│   └── credit_risk_dataset.csv
├── notebooks/
│   └── eda_and_modeling.ipynb
├── model/
│   └── final_model.pkl
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 How to Run

```bash
# Clone the repository
git clone <your-repo-link>
cd credit-risk-prediction

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

---

## 🔮 Future Improvements

- Hyperparameter tuning with GridSearchCV / Optuna
- Handle class imbalance (SMOTE / class weighting)
- Add SHAP/feature importance for model explainability
- Deploy on cloud (Streamlit Cloud / Render / AWS)

---

## 👤 Author

**Shaik Luqman**
*Aspiring AI/ML Engineer*