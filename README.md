# 🧹 Data Cleaning & Optimization in Python
### A Complete End-to-End Data Preprocessing Workflow

---

## 📌 Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset Description](#dataset-description)
3. [ML Problem Statement](#ml-problem-statement)
4. [Project Structure](#project-structure)
5. [Requirements](#requirements)
6. [Step 1 — Load & Explore Data](#step-1--load--explore-data)
7. [Step 2 — Handle Missing Values](#step-2--handle-missing-values)
8. [Step 3 — Handle Outliers](#step-3--handle-outliers)
9. [Step 4 — Categorical Encoding](#step-4--categorical-encoding)
10. [Step 5 — Feature Engineering & Extraction](#step-5--feature-engineering--extraction)
11. [Step 6 — Feature Scaling](#step-6--feature-scaling)
12. [Step 7 — Feature Selection](#step-7--feature-selection)
13. [Step 8 — PCA](#step-8--pca)
14. [Step 9 — Preprocessing Pipeline](#step-9--preprocessing-pipeline)
15. [Results Summary](#results-summary)
16. [How to Run](#how-to-run)

---

## 📖 Project Overview

This project demonstrates a **complete, production-ready data preprocessing and optimization workflow** using Python and Scikit-Learn. The goal is to take a raw, messy HR dataset and transform it into clean, well-engineered features ready for machine learning — covering every major preprocessing technique from outlier treatment to full pipeline automation.

| Property | Details |
|---|---|
| **Domain** | Human Resources / Employee Analytics |
| **ML Problem** | Binary Classification |
| **Target Variable** | `churn` (0 = Stay, 1 = Leave) |
| **Dataset Size** | 1,000 rows × 18 columns |
| **Tools** | Python, Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn |
| **Environment** | Google Colab / Jupyter Notebook |

---

## 📊 Dataset Description

### File
```
employee_hr_dataset.csv
```

### Overview
The dataset simulates a real-world **Employee HR & Attrition** dataset from an Indian company. It contains demographic information, job details, performance metrics, and a binary churn label. The dataset was intentionally designed with real-world imperfections — missing values, outliers, mixed data types — to make it ideal for practising data cleaning.

### Column Reference

| Column | Type | Description | Notes |
|---|---|---|---|
| `employee_id` | String | Unique employee identifier | Format: EMP0001–EMP1000 |
| `age` | Integer | Employee age | Range: 18–75 |
| `gender` | Categorical | Gender | Male / Female / Non-binary |
| `city` | Categorical | Work location | 7 Indian cities |
| `education_level` | Ordinal | Highest qualification | High School → PhD |
| `department` | Categorical | Department | 6 departments |
| `employment_type` | Categorical | Contract type | Full-time / Part-time / Contract |
| `experience_years` | Integer | Years of experience | Range: 0–34 |
| `hire_date` | Date String | Date of joining | Format: YYYY-MM-DD |
| `salary` | Float | Annual salary (₹) | ⚠️ Contains outliers + 50 missing |
| `hours_per_week` | Float | Weekly working hours | ⚠️ Contains outliers |
| `training_hours` | Float | Training hours attended | ⚠️ 50 missing values |
| `performance_score` | Float | Performance rating (1–10) | ⚠️ Contains outliers + 50 missing |
| `satisfaction_level` | Float | Job satisfaction (0–1) | ⚠️ 50 missing values |
| `engagement_score` | Integer | Likert scale (1–5) | Clean |
| `projects_completed` | Integer | Number of projects done | Clean |
| `promotion_last_5years` | Binary | Got promoted (0/1) | Clean |
| `churn` | Binary | **Target** — left company (0/1) | ~32.4% churn rate |

### Intentional Data Quality Issues

| Issue | Affected Columns | Count |
|---|---|---|
| Missing Values (5%) | `salary`, `training_hours`, `performance_score`, `satisfaction_level` | 50 each |
| High Outliers | `salary` (up to ₹4,00,000), `performance_score` (up to 18.0) | ~30 rows |
| Low Outliers | `salary` (₹5,000), `hours_per_week` (2 hrs) | ~20 rows |
| Right Skew | `training_hours` | Exponential distribution |
| Mixed Types | `hire_date` | String → needs parsing |
| Class Imbalance | `churn` | 67.6% No Churn / 32.4% Churn |

### Statistical Highlights

```
salary            →  Mean: ₹76,550  |  Std: ₹40,830  |  Max: ₹4,00,000 (outlier)
performance_score →  Mean: 6.55     |  Max: 18.0 (outlier)
hours_per_week    →  Mean: 42.6     |  Min: 2.0 (outlier)  |  Max: 120.0 (outlier)
training_hours    →  Right-skewed, exponential distribution
churn             →  32.4% positive class (moderately imbalanced)
```

---

## 🎯 ML Problem Statement

### Problem Type
> **Binary Classification**

### Objective
Predict whether an employee will **leave the company (churn = 1)** or **stay (churn = 0)** based on their demographic profile, job characteristics, and performance metrics.

### Why Binary Classification?
The target variable `churn` has exactly two possible outcomes:

| Value | Meaning | Count | % |
|---|---|---|---|
| `0` | Employee stays | ~676 | 67.6% |
| `1` | Employee leaves | ~324 | 32.4% |

### Business Value
- Early identification of at-risk employees
- Reduction in recruitment and onboarding costs
- Data-driven HR intervention strategies
- Workforce planning and retention policy design

### Evaluation Metrics Used
| Metric | Why It Matters Here |
|---|---|
| **Accuracy** | Overall correctness |
| **F1 Score** | Balances precision & recall for imbalanced classes |
| **ROC-AUC** | Model's ability to distinguish churners from non-churners |
| **Confusion Matrix** | Visualise true/false positives and negatives |

### Models Evaluated (inside Pipeline)
- Logistic Regression
- Random Forest Classifier
- Random Forest + PCA
- Logistic Regression + SelectKBest

---

## 📁 Project Structure

```
project/
│
├── employee_hr_dataset.csv       ← Raw dataset (download & upload to Colab)
├── best_pipeline.pkl             ← Saved best pipeline (generated in Step 9)
└── notebook.ipynb                ← Main Colab notebook with all 9 steps
```

---

## ⚙️ Requirements

### Install all libraries in one cell:
```python
pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib
```

### Library Reference

| Library | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 1.5 | Data loading, manipulation |
| `numpy` | ≥ 1.23 | Numerical operations |
| `scipy` | ≥ 1.9 | Z-Score computation |
| `scikit-learn` | ≥ 1.2 | All ML preprocessing & models |
| `matplotlib` | ≥ 3.6 | Base visualisations |
| `seaborn` | ≥ 0.12 | Statistical visualisations |
| `joblib` | ≥ 1.2 | Pipeline serialisation |

### Load Dataset in Google Colab
```python
# Option 1 — Upload directly
from google.colab import files
uploaded = files.upload()
df = pd.read_csv('employee_hr_dataset.csv')

# Option 2 — From Google Drive
from google.colab import drive
drive.mount('/content/drive')
df = pd.read_csv('/content/drive/MyDrive/employee_hr_dataset.csv')
```

---

## Step 1 — Load & Explore Data

**Goal:** Understand the dataset structure before any transformation.

### What We Do
- Load CSV and confirm shape (1000 rows × 18 columns)
- Inspect data types, non-null counts, and sample rows
- Compute statistical summaries for numerical and categorical columns
- Identify missing values, duplicates, and unique category counts
- Visualise distributions (histograms, boxplots, count plots, heatmap)

### Key Findings
| Observation | Detail |
|---|---|
| Missing values | 4 columns have exactly 50 NaNs each (5%) |
| Outliers visible | `salary`, `hours_per_week`, `performance_score` boxplots show extremes |
| Skewed column | `training_hours` is right-skewed (exponential-like) |
| Target balance | `churn` = 32.4% positive class |
| No duplicates | 0 duplicate rows found |

### Outputs
- Histograms for all 9 numerical columns
- Boxplots showing outlier overview
- Count plots for all categorical columns
- Correlation heatmap
- Missing value heatmap

---

## Step 2 — Handle Missing Values

**Goal:** Impute missing values using the appropriate strategy per column.

### Strategy Decision
Before imputing, distributions are checked to choose between Mean and Median:

| Column | Skewness | Strategy | Reason |
|---|---|---|---|
| `salary` | High (right) | **Median** | Outliers pull mean up |
| `training_hours` | High (right) | **Median** | Exponential distribution |
| `performance_score` | Moderate | **Median** | Outliers distort mean |
| `satisfaction_level` | ~0 (symmetric) | **Mean** | Symmetric, mean is safe |

### Implementation
```python
df_clean = df.copy()
df_clean['salary'].fillna(df['salary'].median(), inplace=True)
df_clean['training_hours'].fillna(df['training_hours'].median(), inplace=True)
df_clean['performance_score'].fillna(df['performance_score'].median(), inplace=True)
df_clean['satisfaction_level'].fillna(df['satisfaction_level'].mean(), inplace=True)
```

### Outputs
- Missing value bar chart before treatment
- Distribution comparison (before vs after) for all 4 columns
- Final imputation summary table

---

## Step 3 — Handle Outliers

**Goal:** Detect and treat outliers using Z-Score and IQR methods.

### Target Columns
`salary`, `hours_per_week`, `performance_score`

### Method 1 — Z-Score
```
Formula  :  Z = (X - Mean) / Std
Threshold:  |Z| > 3  →  Outlier
Best for :  Normally distributed data
```

### Method 2 — IQR
```
Formula  :  Lower = Q1 - 1.5 × IQR  |  Upper = Q3 + 1.5 × IQR
Best for :  Skewed data (no normality assumption)
```

### Treatment Strategy
**Capping (Winsorization)** — values beyond boundaries are clipped to the boundary value. Rows are preserved, extremes are limited.

### Z-Score vs IQR Comparison

| | Z-Score | IQR |
|---|---|---|
| Assumes normality | ✅ Yes | ❌ No |
| Best for | Symmetric data | Skewed data |
| Sensitivity | Lower | Higher |
| **Our data verdict** | Misses some | ✅ Better choice |

### Final Choice
**IQR Capping** — chosen because `salary` and `training_hours` are right-skewed.

### Outputs
- Boxplots for all 9 numerical columns (with outlier count per plot)
- Z-Score scatter plots per column
- Boxplots — Before vs Z-Score vs IQR
- Histograms — Before vs Z-Score vs IQR

---

## Step 4 — Categorical Encoding (Topic 2)

**Goal:** Convert text categories into numerical representations.

### Column Classification

| Column | Type | Encoding Method |
|---|---|---|
| `gender` | Nominal | One-Hot Encoding |
| `city` | Nominal | One-Hot Encoding |
| `department` | Nominal | One-Hot Encoding |
| `employment_type` | Nominal | One-Hot Encoding |
| `education_level` | Ordinal | Ordinal Encoding |
| `promotion`, `churn` | Binary | Already 0/1 |

### One-Hot Encoding — Sparse vs Dense

```python
# Sparse (memory-efficient — stores only 1s)
ohe_sparse = OneHotEncoder(sparse_output=True, drop='first')

# Dense (stores all values including 0s)
ohe_dense = OneHotEncoder(sparse_output=False, drop='first')
```

| Format | Memory | Stores | Best For |
|---|---|---|---|
| **Sparse** | ✅ Low | Only 1s | Many categories |
| **Dense** | ❌ High | All values | Few categories |

### Ordinal Encoding
```
High School → 0   |   Bachelor → 1   |   Master → 2   |   PhD → 3
```

### Outputs
- Category distribution bar charts (before encoding)
- Sparse vs Dense matrix visualisation
- Memory usage comparison bar chart
- Ordinal encoding before vs after
- Full correlation heatmap after encoding

---

## Step 5 — Feature Engineering & Extraction (Topic 6c)

**Goal:** Create new meaningful features from existing columns.

### Features Created

#### 📅 Date Extraction (from `hire_date`)
| Feature | Formula |
|---|---|
| `tenure_years` | (Today - hire_date).days / 365.25 |
| `hire_year` | hire_date.year |
| `hire_month` | hire_date.month |
| `hire_quarter` | hire_date.quarter |

#### ⚡ Ratio Features
| Feature | Formula | Insight |
|---|---|---|
| `salary_per_exp` | salary / (experience + 1) | Pay efficiency |
| `productivity_ratio` | projects / (hours + 1) | Output per hour |
| `training_per_tenure` | training / (tenure + 1) | Learning investment |
| `wellbeing_score` | satisfaction × 0.6 + engagement/5 × 0.4 | Combined wellbeing |

#### 🚩 Binary Flag Features
| Feature | Threshold | Meaning |
|---|---|---|
| `is_high_performer` | performance_score ≥ 7.5 | Top performer |
| `is_overworked` | hours_per_week ≥ 55 | Burnout risk |
| `is_senior` | experience_years ≥ 20 | Senior employee |
| `is_low_satisfaction` | satisfaction_level < 0.35 | Disengaged |
| `is_well_trained` | training_hours ≥ 40 | Well-trained |

#### 📦 Binned Features
| Feature | Bins | Labels |
|---|---|---|
| `age_group` | [0,25,35,45,55,100] | Early Career → Executive |
| `salary_tier` | [0,40K,70K,100K,∞] | Low → Premium |
| `tenure_bucket` | [0,1,3,5,10,∞] | New Hire → Veteran |

### Outputs
- Tenure distribution histogram + hires per year
- Ratio feature distributions
- Flag feature bar charts (0 vs 1 split)
- Binned feature bar charts
- All new features vs churn target (boxplots + churn rate bars)

---

## Step 6 — Feature Scaling (Topic 3)

**Goal:** Normalise feature ranges so no single feature dominates due to scale.

### Methods Compared

| Method | Formula | Output Range | Best For |
|---|---|---|---|
| **Min-Max** | (X - Xmin) / (Xmax - Xmin) | [0, 1] | KNN, Neural Nets |
| **Standardization** | (X - Mean) / Std | (-∞, +∞), μ=0 | PCA, SVM, LinReg |
| **Robust** | (X - Median) / IQR | (-∞, +∞) | Noisy/Outlier data |

### Columns Scaled (12 total)
`age`, `experience_years`, `salary`, `hours_per_week`, `training_hours`, `performance_score`, `satisfaction_level`, `projects_completed`, `tenure_years`, `salary_per_exp`, `productivity_ratio`, `wellbeing_score`

### Final Choice
**StandardScaler** — selected because:
- Required for PCA (Step 8)
- Works best with Logistic Regression and SVM
- Data already IQR-capped in Step 3

### Outputs
- Distributions — Original vs all 3 methods (4×4 grid)
- Boxplots — side-by-side all 3 methods
- Range comparison bar chart
- Statistical summary heatmap per method
- Deep dive on `salary` — histogram + boxplot across all methods

---

## Step 7 — Feature Selection (Topic 4a)

**Goal:** Identify the most informative features and remove redundant ones.

### Methods Used

#### Method 1 — Correlation-Based
- Compute Pearson correlation between each feature and `churn`
- Drop features with |correlation| > 0.80 between each other (multicollinearity)

#### Method 2 — SelectKBest (ANOVA F-test)
```python
selector = SelectKBest(score_func=f_classif, k=10)
```
- Scores each feature statistically against target
- Keeps top 10 by F-Score (p < 0.05)

#### Method 3 — Random Forest Importance
```python
rf = RandomForestClassifier(n_estimators=150, max_depth=8)
```
- Gini impurity-based importance per feature
- Threshold: importance > 0.03

#### Method 4 — Recursive Feature Elimination (RFE)
```python
rfe = RFE(estimator=LogisticRegression(), n_features_to_select=10)
```
- Iteratively removes weakest features
- Model-driven wrapper method

### Consensus Voting
Features selected by **≥ 3 out of 4 methods** are kept as the final feature set.

```
Voting: 4/4 = 🔴 Strong  |  3/4 = 🟢 Consensus  |  2/4 = 🟡 Weak  |  1/4 = ⬜ Drop
```

### Outputs
- Feature–target correlation horizontal bar chart
- Full feature–feature correlation heatmap
- SelectKBest F-Score and P-Value charts
- Random Forest importance bar chart
- RFE ranking bar chart
- Voting summary chart across all 4 methods

---

## Step 8 — PCA (Topic 4b)

**Goal:** Reduce dimensionality while retaining maximum variance.

### What is PCA?
Principal Component Analysis transforms correlated features into a smaller set of uncorrelated **principal components** that capture the most variance in the data.

### Process
```
Input Features (scaled) → Fit PCA → Scree Plot → Choose n_components → Transform
```

### Variance Thresholds

| Threshold | Components Needed |
|---|---|
| 90% variance | Computed dynamically |
| 95% variance | Computed dynamically |
| 99% variance | Computed dynamically |

### Key Outputs

| Output | Description |
|---|---|
| **Scree Plot** | Variance explained per component (find the "elbow") |
| **Cumulative Variance** | How many PCs to reach 90/95/99% |
| **Loadings Heatmap** | Contribution of each original feature to each PC |
| **Biplot** | Data points + feature arrows in PC space |
| **2D Scatter** | PC1 vs PC2 coloured by churn |
| **3D Scatter** | PC1 vs PC2 vs PC3 (if ≥ 3 components) |
| **Reconstruction Error** | Information lost by dimensionality reduction |

### Dimension Reduction Result
```
Original Features  → PCA Components (90% variance retained)
Reduction          → ~X% fewer dimensions
```

---

## Step 9 — Preprocessing Pipeline (Topic 5)

**Goal:** Automate the entire preprocessing workflow in a reproducible, production-ready pipeline.

### Pipeline Architecture

```
RAW DataFrame (with missing values, mixed types)
         │
         ▼
┌──────────────── ColumnTransformer ────────────────┐
│                                                    │
│  Numerical  →  Imputer (median)  →  StandardScaler│
│  Nominal    →  Imputer (mode)    →  OneHotEncoder  │
│  Ordinal    →  Imputer (mode)    →  OrdinalEncoder │
│                                                    │
└────────────────────────────────────────────────────┘
         │
         ▼
  [Optional] PCA  /  SelectKBest
         │
         ▼
    CLASSIFIER
         │
         ▼
  Predict / Predict_proba → Churn (0 / 1)
```

### Pipelines Evaluated

| Pipeline | Components |
|---|---|
| Pipeline 1 | Preprocessor + Logistic Regression |
| Pipeline 2 | Preprocessor + Random Forest |
| Pipeline 3 | Preprocessor + PCA + Random Forest |
| Pipeline 4 | Preprocessor + SelectKBest + Logistic Regression |

### Cross-Validation
- **Strategy:** 5-Fold Stratified K-Fold
- **Metrics:** Accuracy, F1 Score, ROC-AUC
- **Train vs Test comparison** to check for overfitting

### Key Pipeline Features

| Feature | Detail |
|---|---|
| Handles missing values | ✅ Automatically via `SimpleImputer` |
| Handles encoding | ✅ OHE + Ordinal inside pipeline |
| Handles scaling | ✅ `StandardScaler` inside pipeline |
| Prevents data leakage | ✅ `fit` only on train, `transform` on test |
| Reproducible | ✅ `random_state=42` everywhere |
| Saveable | ✅ `joblib.dump()` / `joblib.load()` |
| Works on raw data | ✅ End-to-end from raw CSV to prediction |

### Save & Load Pipeline
```python
import joblib

# Save
joblib.dump(best_pipe, 'best_pipeline.pkl')

# Load & predict on new raw data
pipeline = joblib.load('best_pipeline.pkl')
predictions = pipeline.predict(new_data_raw)
```

### Outputs
- Scikit-Learn rich Pipeline diagram (rendered in Colab)
- Cross-validation bar charts (Accuracy / F1 / ROC-AUC)
- Train vs Test accuracy comparison (overfitting check)
- Confusion matrices (standard + normalised)
- Per-fold score bar chart
- End-to-end prediction on 3 new raw employees

---

## 📈 Results Summary

### Pipeline Comparison (5-Fold CV)

| Pipeline | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | ~CV score | ~CV score | ~CV score |
| Random Forest | ~CV score | ~CV score | ~CV score |
| PCA + Random Forest | ~CV score | ~CV score | ~CV score |
| SelectKBest + LR | ~CV score | ~CV score | ~CV score |

> Actual scores are printed at runtime in Step 9.

### What Was Accomplished

| Step | Technique | Output |
|---|---|---|
| Step 1 | EDA | Clean understanding of data |
| Step 2 | Median/Mean Imputation | Zero missing values |
| Step 3 | IQR Capping | Outliers treated |
| Step 4 | OHE + Ordinal Encoding | All categoricals encoded |
| Step 5 | Feature Engineering | +13 new features |
| Step 6 | StandardScaler | All features on same scale |
| Step 7 | Consensus Voting (4 methods) | Optimal feature subset |
| Step 8 | PCA (90% variance) | Reduced dimensions |
| Step 9 | Scikit-Learn Pipeline | Production-ready model |

---

## 🚀 How to Run

### Step 1 — Open Google Colab
Go to [colab.research.google.com](https://colab.research.google.com) and create a new notebook.

### Step 2 — Install Libraries
```python
!pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib
```

### Step 3 — Upload Dataset
```python
from google.colab import files
uploaded = files.upload()   # select employee_hr_dataset.csv
```

### Step 4 — Run Each Step
Run each step sequentially in separate cells. Each step builds on the previous:

```
Step 1 → df
Step 2 → df_clean
Step 3 → df_clean (updated)
Step 4 → df_encoded
Step 5 → df_feat
Step 6 → df_scaled
Step 7 → X_selected, consensus_features
Step 8 → df_pca
Step 9 → best_pipeline.pkl
```

### Step 5 — Download Pipeline
```python
from google.colab import files
files.download('best_pipeline.pkl')
```

---

## 👤 Author Notes

- All visualisations use a consistent color theme (`#5C6BC0`, `#26A69A`, `#FFA726`, `#EF5350`)
- Every chart has clean spines, subtle grid lines, and value annotations
- `random_state=42` used throughout for reproducibility
- Pipeline prevents data leakage by fitting only on training data

---

*Generated as part of a Data Cleaning & Optimization practice project using Python.*
