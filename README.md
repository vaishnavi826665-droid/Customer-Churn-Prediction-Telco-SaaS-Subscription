#Customer Churn Prediction Using Logistic Regression (ML)                                                                                   
### Logistic Regression | IE 7275: Data Mining in Engineering — Northeastern University

---

## What it does
Predicts whether a telecom SaaS customer will churn using Logistic Regression — enabling product teams to proactively target at-risk customers with retention strategies before they cancel.

---

## Problem Statement
Customer churn is one of the most critical metrics in SaaS. Acquiring a new customer costs 5-7x more than retaining one. This model outputs a churn probability score (0.0 to 1.0) per customer so the product team can prioritize retention efforts efficiently.

---

## Dataset
**Telco Customer Churn** — IBM Sample Data Sets / Kaggle

| Property | Value |
|---|---|
| Records | 7,043 customer rows |
| Features | 21 columns (20 features + 1 target) |
| Target | Churn: Yes / No (binary classification) |
| Churn rate | ~26.5% (class imbalance) |
| Missing values | 11 in TotalCharges — imputed with median |

**Feature categories:**
- Demographics — Gender, SeniorCitizen, Partner, Dependents
- Subscription — Tenure, Contract type, MonthlyCharges, TotalCharges
- Services — PhoneService, InternetService, OnlineSecurity, TechSupport, Streaming
- Billing — PaymentMethod, PaperlessBilling

---

## Pipeline

```
Raw Data (7,043 records)
    |
    +---> Median imputation (TotalCharges)
    +---> Binary encoding (Yes/No columns)
    +---> One-hot encoding (Contract, InternetService, PaymentMethod)
    +---> StandardScaler normalization (tenure, charges)
    |
    +---> Train/Test Split (80/20, stratified)
    |
    +---> Logistic Regression (class_weight='balanced')
    |
    +---> Evaluate (Recall, AUC-ROC, F1, Confusion Matrix)
    |
    +---> Extract churn drivers (model coefficients)
```

---

## OKR Targets

| Key Result | Target | Result | Status |
|---|---|---|---|
| Recall (minimize missed churners) | >= 78% | 76.9% | Near target |
| AUC-ROC | >= 0.85 | 0.788 | Near target |
| Top 5 churn drivers identified | 5 features | 5 features | Met |

---

## Results

| Metric | Score |
|---|---|
| Accuracy | 70.6% |
| Recall | 76.9% |
| Precision | 55.7% |
| F1-Score | 64.6% |
| AUC-ROC | 0.788 |

> Note: `class_weight='balanced'` trades accuracy for recall — correctly prioritizes catching churners over overall accuracy. Missing a churner costs more than a false alarm.

---

## Top Churn Drivers

| Rank | Feature | Coefficient | Direction | PM Action |
|---|---|---|---|---|
| 1 | Month-to-month contract | +2.76 | Increases churn | Offer annual upgrade at month 3 |
| 2 | Online Security add-on | -0.92 | Reduces churn | Nudge at onboarding |
| 3 | Fiber optic internet | +0.68 | Increases churn | NPS survey for fiber users |
| 4 | One-year contract | +0.65 | Mixed | Encourage 2-year contracts |
| 5 | Tenure | -0.53 | Reduces churn | Customer success at months 2 & 6 |

---

## ML Concepts Applied

| Concept | Where Used |
|---|---|
| Logistic Regression | Binary classification — outputs churn probability per customer |
| class_weight='balanced' | Handles 26.5% class imbalance automatically |
| StandardScaler | Z-score normalization — tenure, charges on equal scale |
| One-hot encoding | Converts categorical features to numeric model inputs |
| AUC-ROC | Better metric than accuracy for imbalanced classification |

---

## How to Run

### Google Colab (recommended)
Upload `Churn_Prediction.ipynb` to [colab.research.google.com](https://colab.research.google.com)

### Local
```bash
pip install pandas scikit-learn matplotlib seaborn
python churn_model.py
```

---

## Tools
`Python` · `scikit-learn` · `pandas` · `matplotlib` · `seaborn` · `Google Colab` · `GitHub`

---

## Files
```
├── churn_model.py         # Full model — preprocessing, training, evaluation, visualization
├── Churn_Prediction.ipynb # Google Colab notebook
└── README.md
```

---

## Author
**Vaishnavi Pabba**  
MS Engineering Management — Northeastern University, Boston MA  
IE 7275: Data Mining in Engineering  
pabba.va@northeastern.edu
