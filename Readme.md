# 💳 Credit Risk / Loan Default Prediction

Predicts whether a bank customer is likely to default / subscribe based on their profile and past marketing campaign interactions, using classification models trained on the **Bank Marketing dataset**. Includes a working **Streamlit UI** for real-time predictions.

---

## 📌 Objective

Predict loan/subscription default risk from historical applicant data using machine learning classification techniques, with a focus on **correctly identifying risky customers** (recall) rather than just maximizing overall accuracy — since in credit risk, missing a defaulter is more costly than a false alarm.

---

## 🗂️ Dataset

- Source: Bank Marketing dataset (client demographic + campaign contact history)
- ~41,000 rows, 60 columns (after one-hot encoding)
- Target: `Loan_Status_label` (0 = repaid/no subscription, 1 = default/subscribed)
- Class distribution: ~89% / 11% (imbalanced)

---

## 🔧 Pipeline

### 1. Data Cleaning
- Removed duplicate rows
- Checked for missing values

### 2. Outlier Handling — a deliberate design decision
Initially applied IQR-based outlier removal on all numeric columns. On investigation, this was found to be actively harmful:
- Behavioral columns (`campaign`, `previous`, `pdays`) are heavily skewed by nature — customers with unusually high contact counts are exactly the **risky edge cases** the model needs to learn, not noise to discard.
- Removing them stripped out the very signal the model needed, lowering recall and f1-score for the minority (risky) class.

**Decision:** Outlier removal is only meaningful for genuine measurement variables (e.g. `age`), not for behavioral/frequency features in this context. Keeping the full distribution improved Decision Tree F1-score for the risk class from 0.27 → 0.43.

### 3. Feature Engineering
- **`was_contacted_before`**: binary flag derived from `pdays` (which uses a placeholder value of 999 to mean "never contacted" — not a genuine numeric distance). This became the single most important feature for the Decision Tree model (importance ≈ 0.40).
- **`total_contacts`**: `campaign + previous`, a combined measure of total outreach.

### 4. Class Imbalance
Handled via `class_weight='balanced'` in each model — applied only through model training (not by duplicating/removing rows), avoiding data leakage from the test set.

### 5. Models Trained
| Model | Why |
|---|---|
| Logistic Regression | Interpretable, standard baseline for financial risk modelling, gives probability outputs |
| Polynomial Logistic Regression | Captures non-linear feature interactions |
| Decision Tree (GridSearchCV tuned) | Non-linear, handles mixed feature types well |

### 6. Evaluation
Accuracy alone is misleading on imbalanced data — a model predicting "no risk" for everyone would score ~89% accuracy while catching zero actual defaulters. Evaluated primarily on **precision, recall, and F1-score for the minority (risk) class**, and ROC-AUC.

---

## 📊 Results (test set)

| Model | Accuracy | Recall (Risk class) | F1 (Risk class) |
|---|---|---|---|
| Logistic Regression | 0.78 | **0.58** | 0.37 |
| Polynomial LR | 0.77 | 0.57 | 0.36 |
| Decision Tree | **0.86** | 0.45 | **0.43** |

**Trade-off:** Logistic Regression catches more actual risky customers (higher recall) at the cost of more false alarms. Decision Tree is more accurate overall but misses more risky cases. All three models are exposed in the UI so the trade-off is explicit rather than hidden behind a single "best" model.

---

## 🖥️ Streamlit App

A UI (`app.py`) that:
- Takes customer profile inputs (age, job, education, contact history, etc.)
- Lets the user choose which of the 3 trained models to use
- Outputs a risk probability, Low/Medium/High category, and the exact feature vector sent to the model

### Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```
Make sure `credit_risk_model_bundle.pkl` (saved from the notebook) is in the same folder as `app.py`.

---

## 🧠 Key Takeaways / Talking Points

- Outlier removal is not always beneficial — in anomaly/risk-detection problems, "outliers" are often the exact cases you're trying to detect.
- Accuracy is a misleading metric on imbalanced datasets; recall/F1 on the minority class matter more for this problem.
- Feature engineering (`was_contacted_before`) improved model efficiency and interpretability even where it didn't change raw predictive metrics — the derived feature captured the same signal in a cleaner form.
- `GridSearchCV` results should always be scored on a metric aligned with the actual business objective (`f1`/`recall`), not blindly on `accuracy`.

---

## 🛠️ Tech Stack
Python, pandas, scikit-learn, Streamlit, joblib

## 📁 Files
```
├── app.py                          # Streamlit UI
├── requirements.txt                # Dependencies
├── credit_risk_model_bundle.pkl    # Saved models + scaler + poly transformer
└── notebook.ipynb                  # Full EDA, feature engineering, model training
```