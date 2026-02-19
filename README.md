# 💹 FinanceIQ — Personal Finance ML Dashboard

A powerful, dark-themed machine learning dashboard built with **Streamlit** that predicts whether a user will meet their monthly savings goal, based on personal finance data.

---

## 📸 Features

| Tab | What it does |
|-----|-------------|
| 📋 **Data Overview** | KPI cards, dataset preview, descriptive statistics, missing value analysis |
| 📊 **EDA** | Distribution histograms, correlation heatmap, income type plots, violin plots |
| 🤖 **ML Model** | RandomForest training, accuracy metrics, confusion matrix, feature importance |
| 🎯 **Predict** | Live prediction form — enter a user's financial profile and get instant results |

---

## 🗂️ Project Structure

```
📁 Al Financial Stress Predictor for Middle-Class Families/
│
├── app.py                                  # Main Streamlit application
├── personal_finance_tracker_dataset.csv   # Dataset (required)
└── README.md                              # This file
```

---

## ⚙️ Requirements

Make sure you have **Python 3.8+** installed.

### Install dependencies

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

---

## 🚀 How to Run

> ⚠️ **IMPORTANT:** Never run with `python app.py` — always use `streamlit run`

```bash
streamlit run app.py
```

If your path has spaces, wrap it in quotes:

```powershell
streamlit run "c:\Users\arish\OneDrive\Desktop\Al Financial Stress Predictor for Middle-Class Families\app.py"
```

Your browser will automatically open at `http://localhost:8501`

---

## 📂 Dataset

The app expects a CSV file uploaded via the **sidebar file uploader** when the app opens.

### Required Columns

| Column | Type | Description |
|--------|------|-------------|
| `monthly_income` | Numeric | Total monthly earnings |
| `monthly_expense_total` | Numeric | Total monthly spending |
| `savings_rate` | Numeric | Proportion of income saved (0.0 – 1.0) |
| `budget_goal` | Numeric | Target savings amount |
| `credit_score` | Numeric | Credit score (300 – 900) |
| `debt_to_income_ratio` | Numeric | Debt divided by income |
| `income_type` | Categorical | e.g. Salaried, Freelance, Business |
| `financial_scenario` | Categorical | e.g. Stable, Struggling, Growing |
| `savings_goal_met` | Binary (0/1) | **Target variable** — 1 = goal met, 0 = not met |

---

## 🤖 ML Model Details

| Property | Value |
|----------|-------|
| Algorithm | Random Forest Classifier |
| Trees | 100 (adjustable in sidebar) |
| Test Split | 20% (adjustable in sidebar) |
| Target | `savings_goal_met` (binary classification) |
| Encoding | One-hot encoding for categorical columns |
| Imputation | Median for numeric, `'Unknown'` for categorical |

---

## 🎯 How to Use the Predict Tab

1. Go to the **🎯 Predict** tab
2. Enter the user's financial profile:

| Field | Min | Max | Default |
|-------|-----|-----|---------|
| Monthly Income | 0 | 5,00,000 | 50,000 |
| Monthly Expense Total | 0 | 5,00,000 | 35,000 |
| Savings Rate | 0.0 | 1.0 | 0.30 |
| Budget Goal | 0 | 5,00,000 | 15,000 |
| Credit Score | 300 | 900 | 700 |
| Debt to Income Ratio | 0.0 | 5.0 | 0.35 |

3. Select **Income Type** and **Financial Scenario** from the dropdowns
4. Click **🔮 Predict Now**
5. The model returns:
   - ✅ **Savings Goal: MET** or ❌ **Savings Goal: NOT MET**
   - Confidence percentage
   - Probability bar chart

---

## 🎨 Tech Stack

| Layer | Library |
|-------|---------|
| Frontend | Streamlit + Custom CSS |
| ML Model | scikit-learn (RandomForestClassifier) |
| Data Processing | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Fonts | Playfair Display + DM Sans (Google Fonts) |
| Theme | Dark editorial luxury |

---

## 🐛 Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `missing ScriptRunContext` | Ran with `python app.py` | Use `streamlit run app.py` instead |
| `NoneType has no attribute 'getvalue'` | Same wrong launch command | Use `streamlit run app.py` |
| `module 'matplotlib.cm' has no attribute 'mako'` | `mako` is seaborn-only, not a matplotlib cmap | Use `viridis` / `plasma` instead |
| `no extension` error | Spaces in path + `[ARGUMENTS]` typed literally | Wrap full path in quotes, remove `[ARGUMENTS]` |

---

## 💡 Quick Tips

- The **sidebar** lets you adjust number of trees, test split size, color palette, and toggle pair plots
- The model is **cached** — it only retrains when you upload a new file
- All **missing values** are automatically handled before training
- The prediction uses the **same preprocessing** (one-hot encoding + column alignment) as training

---
