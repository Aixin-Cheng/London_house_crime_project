# 🏠 Predicting House Price Variation from Localized Crime Statistics in London Boroughs

An end-to-end data science project built with **Python**, **Pandas**, and **Scikit-learn**, powered by Metropolitan Police crime data and HM Land Registry house price records.

---

## 📌 Overview

This project investigates whether publicly available crime statistics can predict house price variation across London boroughs. Using **4.52 million crime records** and **375,000+ property transactions** spanning 2022–2025, a multiple linear regression model is trained to explain **34% of median house price variation** using crime-related features alone — outperforming a naive baseline by ~20%.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📂 Multi-file loading | Automatically loads and merges 48 monthly crime CSVs and 4 annual house price files |
| 🧹 Data cleaning | Handles nulls, drops irrelevant columns, standardises borough names from LSOA codes |
| 🔗 Smart merging | Inner join on district + month ensures no mismatched or missing borough-period records |
| 📊 Aggregation | Three-table aggregation pipeline: total crime, crime by type, and house prices by borough-month |
| 🤖 Regression model | OLS linear regression with time-based train/test split (2022–2024 train, 2025 test) |
| 📈 Visualisations | Scatter plots, bar charts, correlation heatmaps, actual vs predicted plots, coefficient bar charts |

---

## 🗂️ Project Structure

```
london-crime-house-prices/
├── Crime data/                  # Raw monthly crime CSVs (48 files, 2022–2025)
├── house data/                  # Raw annual house price CSVs (4 files)
├── Extracted Data/
│   ├── crime_monthly.csv        # Total crime count per borough per month
│   ├── crime_types.csv          # 14 crime category columns per borough per month
│   ├── house_monthly.csv        # Avg price, median price, sales count per borough per month
│   └── model_df.csv             # Final merged model dataset (1,518 rows)
└── notebook.ipynb               # Main analysis notebook (Google Colab)
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
seaborn
matplotlib
pathlib
glob
```

Install all dependencies with:

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

> The notebook was developed in **Google Colab** with data stored in Google Drive.

---

## 🚀 Usage

**1. Clone the repository**

```bash
git clone https://github.com/your-username/london-crime-house-prices.git
cd london-crime-house-prices
```

**2. Update the file paths** at the top of each loading cell to point to your local data directories:

```python
# Crime data
crime_path = "/your/path/to/Crime data/*.csv"

# House price data
house_pth = Path("/your/path/to/house data")
```

**3. Run all cells in order.** The notebook will:
- Load and clean both datasets
- Aggregate to borough-month level
- Merge and build the model table
- Train and evaluate the linear regression model
- Produce all visualisations

---

## 🔧 Methodology

### Step 1 — Data Loading & Cleaning

```python
import pandas as pd
import glob
from pathlib import Path

# Load and merge 48 crime CSVs
crime_path = "/content/drive/MyDrive/Colab Notebooks/Crime data/*.csv"
crime_list = [pd.read_csv(f) for f in glob.glob(crime_path)]
merged_crime = pd.concat(crime_list, ignore_index=True)

# Drop Context column (100% null) and fill missing outcomes
merged_crime = merged_crime.drop(columns=["Context"], errors="ignore")
merged_crime["Last outcome category"] = (
    merged_crime["Last outcome category"].fillna("Outcome not recorded")
)

# Extract borough name from LSOA: "Barking and Dagenham 001A" → "BARKING AND DAGENHAM"
merged_crime["district"] = (
    merged_crime["lsoa name"]
    .str.extract(r"^([A-Za-z ]+)", expand=False)
    .str.upper().str.strip()
)

# Filter house prices to Greater London only (3.33M → 375K rows)
london_df = merged_house[
    merged_house["county"].astype(str).str.strip().str.upper().eq("GREATER LONDON")
].copy()
```

### Step 2 — Feature Engineering

```python
# Shared monthly time key
london_df["year_month"]    = london_df["date"].dt.to_period("M").dt.start_time
merged_crime["year_month"] = merged_crime["month"].dt.to_period("M").dt.start_time

# Aggregate: house prices by borough-month  →  1,518 rows
house_monthly = (
    london_df.groupby(["district", "year_month"])
    .agg(avg_price=("price", "mean"), median_price=("price", "median"), sales_count=("price", "count"))
    .reset_index()
)

# Aggregate: total crime by borough-month  →  7,732 rows
crime_monthly = (
    merged_crime.groupby(["district", "year_month"])
    .size().reset_index(name="crime_count")
)

# Aggregate: crime by type  →  7,732 rows × 14 crime category columns
crime_types = (
    merged_crime.groupby(["district", "year_month", "crime type"])
    .size().unstack(fill_value=0).reset_index()
)

# Inner join on district + year_month  →  1,518 rows covering 32 boroughs
model_df = (
    house_monthly
    .merge(crime_monthly, on=["district", "year_month"], how="inner")
    .merge(crime_types,  on=["district", "year_month"], how="inner")
)
```

### Step 3 — Model Training & Evaluation

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# Features and target
features = [
    "crime_count", "Burglary", "Robbery",
    "Violence and sexual offences", "Vehicle crime",
    "Criminal damage and arson", "Theft from the person", "sales_count"
]
X = model_df[features]
y = model_df["median_price"]

# Time-based split — avoids data leakage from future months
model_df = model_df.sort_values("year_month")
train = model_df[model_df["year_month"] < "2025-01"]
test  = model_df[model_df["year_month"] >= "2025-01"]

X_train, y_train = train[features], train["median_price"]
X_test,  y_test  = test[features],  test["median_price"]

# Impute from training mean only (no leakage into test set)
X_train = X_train.fillna(X_train.mean())
X_test  = X_test.fillna(X_train.mean())

# Train and predict
model  = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # £109,334
mae  = mean_absolute_error(y_test, y_pred)           # £83,248
r2   = r2_score(y_test, y_pred)                      # 0.3416
```

---

## 📊 Results

| Metric | Value |
|---|---|
| RMSE — Model | **£109,334** |
| RMSE — Naive baseline | £135,974 |
| MAE | £83,248 |
| R² | **0.34** |

The model reduces prediction error by **~20%** compared to a naive mean-prediction baseline.

### Regression Coefficients

| Feature | Coefficient (£ per incident / month) | Effect |
|---|---|---|
| Violence and sexual offences | −£985 | ↓ strongest price suppressor |
| Criminal damage and arson | −£957 | ↓ suppresses price |
| Robbery | −£239 | ↓ suppresses price |
| sales_count | −£108 | ↓ suppresses price |
| Vehicle crime | −£84 | ↓ suppresses price |
| Theft from the person | −£53 | ↓ suppresses price |
| crime_count | +£194 | ↑ multicollinearity artefact |
| Burglary | +£551 | ↑ confounding (wealthy boroughs) |

---

## 💡 Key Findings

1. **Crime does predict house prices.** The model outperforms the naive baseline (R² = 0.34, RMSE £109K vs £136K), confirming that crime carries a genuine predictive signal.

2. **Crime type matters more than total crime count.** Violent crime (−£985/incident) and criminal damage (−£957/incident) have the strongest suppressive effect on prices.

3. **Burglary shows a counter-intuitive positive coefficient.** This is a confounding effect — wealthy boroughs attract more burglary because there are more valuable targets, not because burglary drives prices up.

4. **34% of price variance is explained by crime alone.** The remaining 66% requires additional features: transport links, school ratings, and property characteristics.

---

## ⚠️ Limitations

| Issue | Detail |
|---|---|
| **Multicollinearity** | Crime types are highly correlated (0.66–0.89). Ridge or LASSO regression would address this. |
| **Confounding variables** | Transport, schools, greenspace, and property size are not included. |
| **Spatial resolution** | Borough-level averages mask significant within-borough variation. LSOA-level modelling would be more granular. |
| **Outlier boroughs** | City of London and Kensington & Chelsea have atypical pricing dynamics that may distort results. |
| **Crime reporting bias** | Recorded crime ≠ actual crime. Under-reporting introduces systematic bias in some boroughs. |
| **Model complexity** | Linear regression assumes linear relationships. Non-linear models may better capture interaction effects. |

---

## 🚀 Future Work

- **Regularised regression** — apply Ridge or LASSO to address multicollinearity between crime types
- **LSOA-level modelling** — use LSOA codes already in the data for street-level granularity
- **Richer feature set** — integrate TfL accessibility scores, Ofsted ratings, greenspace indices, and property attributes from Zoopla/Rightmove
- **Non-linear models** — explore Random Forest and XGBoost to capture interaction effects between crime categories
- **Temporal modelling** — use ARIMA or Prophet to model price trends explicitly rather than treating time as a categorical feature

---

## 🔗 Data Sources

- [data.police.uk](https://data.police.uk/data/) — Metropolitan Police crime data (open licence)
- [HM Land Registry Price Paid Data](https://www.gov.uk/government/statistical-data-sets/price-paid-data-downloads) — property transaction data (Open Government Licence v3.0)
