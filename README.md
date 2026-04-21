# Credit Card Scoring Model: Predicting Loan Default Risk 🏦 💳

This project develops a robust financial risk assessment tool using a dataset of **150,000 applicants**. The goal is to predict the probability of a borrower experiencing "Serious Delinquency" (defaulting) within the next two years, helping banks minimize credit risk.

## 🚀 Key Features
* **Advanced Data Cleaning:** * Performed **Pattern-based Missing Value Analysis** to ensure data integrity during Median Imputation.
    * Implemented a dual outlier strategy: **Domain-specific Clipping** (DebtRatio, RevolvingUtilization) and **Statistical IQR Capping** (MonthlyIncome, Age).
* **Handling Class Imbalance:** Effectively addressed a highly skewed dataset (only 6.6% defaults) using **SMOTE (Synthetic Minority Over-sampling Technique)**.
* **Feature Engineering:** * Created `TotalLate`: Aggregated count of all past-due payment records.
    * Developed `IsRetired`: Binary flag based on age demographics.
    * Engineered `MonthlyBalance`: Calculated disposable income after debt obligations.
* **Optimization:** Used `RandomizedSearchCV` (250 iterations) to fine-tune complex models like XGBoost.

## 🛠️ Tech Stack
* **Language:** Python 3.11
* **Analysis:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **ML Frameworks:** Scikit-learn, **XGBoost**, Imbalanced-learn
* **Serialization:** Joblib (for saving `.pkl` models and scalers)

## 📊 Model Performance
After extensive training and hyperparameter tuning, the **XGBoost** model emerged as the top performer:

| Metric | Result |
| :--- | :--- |
| **Accuracy** | **93.19%** |
| **ROC-AUC Score** | **0.837** |
| **Log Loss** | **0.194** |
| **Training Time** | **~36 Minutes** |

### Confusion Matrix Insights
The model achieved high precision, ensuring that reliable borrowers are correctly identified while flagging high-risk individuals to protect the institution's capital.



## 📂 Project Structure
```text
├── cs-training.csv                 # Raw Financial Dataset
├── graph/                          # Saved EDA, Outlier, and CM Plots
├── best_model_XGBoost.pkl          # Serialized Production-Ready Model
├── Scaler.pkl                      # Saved StandardScaler Object
├── Best Parameters XGBoost.csv     # Log of Optimized Hyperparameters
├── main_code.py                    # Complete Data Science Pipeline
└── README.md                       # Project Documentation