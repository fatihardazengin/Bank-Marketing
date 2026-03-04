# CLAUDE.md — Bank Marketing Analysis

## Project Overview

This is a data science / machine learning project analyzing direct marketing campaigns of a Portuguese banking institution. The goal is to predict whether a client will subscribe to a term deposit (target variable `y`).

- **Original Kaggle notebook**: https://www.kaggle.com/code/fatihardazengin/bank-marketing
- **Accompanying report**: https://fatihardazengin.com/Documents/CS_210_Project_Report.pdf
- **Platform**: Originally developed and executed on Kaggle

---

## Repository Structure

```
Bank-Marketing/
└── bank-marketing-in-progress.ipynb   # Single Jupyter notebook (all analysis)
```

There are no additional Python scripts, requirements files, or data files in the repo. The dataset is sourced from Kaggle at runtime:

```
/kaggle/input/bank-marketing/bank-additional-full.csv   # semicolon-delimited, 41,188 rows × 21 cols
/kaggle/input/bank-marketing/bank-additional-names.txt  # column descriptions
```

---

## Dataset

| Property | Value |
|---|---|
| Source | UCI / Kaggle Bank Marketing dataset |
| Rows | 41,188 |
| Columns | 21 (20 features + 1 target) |
| Separator | `;` (semicolon) |
| No missing values | all columns have 41,188 non-null entries |

### Feature Reference

**Client demographics**
| Column | Type | Description |
|---|---|---|
| `age` | int | Client age |
| `job` | object | Job type (12 categories) |
| `marital` | object | Marital status: divorced/married/single/unknown |
| `education` | object | Education level (8 categories) |
| `default` | object | Credit in default: no/yes/unknown |
| `housing` | object | Has housing loan: no/yes/unknown |
| `loan` | object | Has personal loan: no/yes/unknown |

**Campaign contact info**
| Column | Type | Description |
|---|---|---|
| `contact` | object | Contact type: cellular/telephone |
| `month` | object | Last contact month |
| `day_of_week` | object | Last contact day |
| `duration` | int | Call duration (seconds) — **excluded from models** |
| `campaign` | int | Contacts in this campaign |
| `pdays` | int | Days since last contact (999 = never contacted) |
| `previous` | int | Contacts before this campaign |
| `poutcome` | object | Previous campaign outcome |

**Socioeconomic indicators**
| Column | Type | Description |
|---|---|---|
| `emp.var.rate` | float | Employment variation rate (quarterly) |
| `cons.price.idx` | float | Consumer price index (monthly) |
| `cons.conf.idx` | float | Consumer confidence index (monthly) |
| `euribor3m` | float | Euribor 3-month rate (daily) |
| `nr.employed` | float | Number of employees (quarterly) |

**Target**
| Column | Description |
|---|---|
| `y` | Has client subscribed a term deposit? (`yes`/`no`, encoded as `1`/`0` for ML) |

### Important Note on `duration`
The `duration` column **must be dropped** for any realistic predictive model. It is only known after the call ends, so including it causes data leakage. The notebook correctly excludes it in the ML section.

---

## Notebook Structure

The notebook (`bank-marketing-in-progress.ipynb`) follows this top-to-bottom analysis pipeline:

### 1. Setup & Data Loading
- Imports: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy.stats`, `random`, `math`, `os`
- Two DataFrames created from the same CSV:
  - `bdata` — primary working DataFrame; `y` later encoded in-place (`yes→1`, `no→0`)
  - `nbdata` — copy used for numeric encoding of categorical columns for visualization

### 2. Exploratory Data Analysis (EDA)
- `bdata.describe()` — statistical summary of numeric columns
- **Distribution plots** (bar charts): job, marital, education
- **KDE plots** (`sns.kdeplot`): age vs default, housing, loan, y, marital, job, education
- **Relationship analysis**:
  - Education vs default (`nbdata` with `default` encoded: no→0, yes→1, unknown→2)
  - Marital status vs housing loan (`nbdata` with `housing` encoded: no→0, yes→1, unknown→2)
- **Histograms** for all `float64` columns (using `sns.distplot`)
- **Pie charts** for all `object` columns
- **Scatter matrix**: age, duration, campaign
- **Histograms** for all numeric columns: `bdata.hist()`
- **Box plots**: age by marital, housing, education

### 3. Statistical Analysis
- **T-tests** (`scipy.stats.ttest_1samp`):
  - H0: mean age = 40 (full dataset) → fail to reject
  - H0: mean age = 40 (deposit subscribers only) → results invalid (see Known Issues)
  - H0: mean age = 40 (high school education subgroup) → reject
- **Pearson correlation heatmap**: numeric columns only
- **Chi-square tests** (`scipy.stats.chi2_contingency`): all pairs of categorical columns vs each other and vs `y`

### 4. Machine Learning
- **Preprocessing**: `pd.get_dummies()` on all columns except `y` and `duration`; 75/25 train/val split (`random_state=0`)
- **Model**: `RandomForestRegressor(random_state=31)` — see Known Issues
- **Evaluation**: Mean Absolute Error (~0.1617)
- **Feature importance**: built-in `.feature_importances_` + `eli5.PermutationImportance`
- **Top features** (by importance): age, nr.employed, euribor3m

---

## Research Questions Addressed

| # | Question | Method | Conclusion |
|---|---|---|---|
| 1 | Is avg age of deposit subscribers 40? | One-sample t-test | Cannot reject H0 (p=0.64) |
| 2 | Relationship between education and default? | Bar chart (catplot) | Default rate increases as education level decreases |
| 3 | Relationship between marital status and home loan? | Bar chart (catplot) | Single people have highest housing loan rates |
| 4 | Relationship between age and housing/personal loan? | KDE plots | Both peak in 30s, housing loan much more common |
| 5 | Factors affecting term deposit subscription? | Random Forest feature importance | age, nr.employed, euribor3m are top 3 |

---

## Known Issues & Bugs

These are existing issues in the notebook that should be corrected in future work:

1. **Wrong estimator type**: `RandomForestRegressor` is used for a binary classification task. Should be `RandomForestClassifier` to produce proper probabilities and class predictions.

2. **T-test order bug**: The cell `bdata[bdata["y"]==1]` runs *before* `y` is encoded to integers (`yes→1`, `no→0`). Since `y` is still a string at that point, the filter returns an empty DataFrame, causing NaN statistics and a misleading rejection of H0.

3. **Feature importance shape mismatch**: `forest_model.feature_importances_` returns 62 values but `train_X.columns` has a different count (the DataFrame construction with `pd.get_dummies` on the already-partially-encoded `bdata` produces more columns than expected). This causes the `importance_df` to be incorrect.

4. **Deprecated API**: `sns.distplot()` is deprecated in Seaborn ≥ 0.12. Replace with `sns.histplot()` or `sns.kdeplot()`.

5. **Unused import**: `from seaborn import load_dataset` and `from sklearn.linear_model import LogisticRegression` are imported but never used; the logistic regression section is only scaffolded (commented out).

---

## Development Conventions

### Notebook Style
- Each major section is separated by a Markdown header cell
- Visualizations use Seaborn with a global figure size: `sns.set(rc={'figure.figsize':(14,7)})`
- Random colors chosen with `random.choice(sns.color_palette("bright"))`
- Hypothesis tests follow the pattern: print limits, statistic, p-value, then a plain-English conclusion

### Data Mutation Pattern
- `bdata` is modified in-place throughout the notebook (e.g., `bdata.y = bdata.y.replace(...)`)
- `nbdata` is a separate copy used only for numeric-encoded categorical visualizations; it is encoded incrementally (default, then housing) rather than all at once

### Encoding
- Target `y`: `yes → 1`, `no → 0` (via `.replace()`)
- Categorical `default` in `nbdata`: `no → 0`, `yes → 1`, `unknown → 2`
- Categorical `housing` in `nbdata`: `yes → 1`, `no → 0`, `unknown → 2`
- ML features: `pd.get_dummies()` applied to all remaining columns at model-building time

### Model Evaluation
- Train/validation split: 75% / 25%, `random_state=0`
- Primary metric: Mean Absolute Error (MAE)
- Feature importance: both intrinsic (`feature_importances_`) and permutation-based (`eli5`)

---

## Running the Notebook

This notebook was designed for the **Kaggle kernel environment**. To run it locally:

1. Download the dataset from Kaggle (`bank-additional-full.csv`) and update the `pd.read_csv` path.
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn scipy eli5
   ```
3. Launch Jupyter and open `bank-marketing-in-progress.ipynb`.
4. Run cells top-to-bottom; note that cells must be run in order due to in-place mutations on `bdata`.

> There is no automated test suite, linter configuration, or CI pipeline in this repository.

---

## Git History

| Commit | Message |
|---|---|
| `dce7d01` | Kaggle Notebook \| Bank Marketing \| Version 6 |
| `0ec515e` | Kaggle Notebook \| Bank Marketing (In Progress) \| Version 5 |
| `2def93b` | Kaggle Notebook \| Bank Marketing (In Progress) \| Version 2 |
