# Student Final Grade Prediction (Regression)

A foundational supervised machine learning project comparing **Linear Regression** and **Random Forest Regressor** to predict students' final Mathematics grades (`G3`, scale 0–20) using the [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance).

> **Notebook:** [Open in Google Colab](https://colab.research.google.com/drive/1oVgfHsCD9SBQdN7POMIn2g0Yg8Qa1rZL?usp=sharing) | **Code:** [`notebooks/student_grade_prediction.ipynb`](notebooks/student_grade_prediction.ipynb)

## Project Overview
The goal of this project is to build and evaluate an end-to-end regression workflow—from automated data loading and preprocessing to model training, error analysis, and algorithm comparison.

- **Dataset:** UCI Student Performance (`student-mat.csv`), **395 rows × 33 columns**, with zero missing values across all columns.
- **Features (`X`):** `studytime` (weekly study time, scale 1–4), `failures` (past class failures), `absences` (number of school absences), `G1` (first-period grade, 0–20), and `G2` (second-period grade, 0–20).
- **Target (`y`):** `G3` (final Mathematics grade, 0–20).
- **Data Split (`random_state=42`):** 70% Training (276 rows) | 15% Validation (59 rows) | 15% Testing (60 rows).

## Tech Stack
- **Language:** Python
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `requests`, `zipfile`
- **Platform:** Google Colab

## Model Performance

| Model | Dataset | MAE | RMSE | R² Score |
| :--- | :--- | :---: | :---: | :---: |
| **Linear Regression** | Validation (59 rows) | `1.386` | `2.337` | `0.772` |
| **Linear Regression** | Test (60 rows) | `1.187` | `1.785` | `0.841` |
| **Random Forest Regressor** | Test (60 rows) | **`1.019`** | **`1.613`** | **`0.870`** |

**Linear Regression Feature Coefficients:**

| Feature | Coefficient |
| :--- | :---: |
| `G2` | `+0.975` |
| `G1` | `+0.155` |
| `absences` | `+0.033` |
| `studytime` | `-0.093` |
| `failures` | `-0.388` |

## Visualization
![Actual vs Predicted Values](images/actual_vs_predicted.png)

## Key Insights & Error Analysis
- **Model Comparison:** Random Forest outperformed Linear Regression across all test metrics—reducing MAE by `0.168` points and explaining `87%` of the variance in `G3` (`R² = 0.870`). Its tree-based ensemble structure captures non-linear patterns and feature interactions better than a strict linear fit.
- **Negative Predictions & Outliers at `G3 = 0`:** On the test set, Linear Regression predicted negative scores for certain zero-grade students (for example, actual `0` predicted as `-0.46`, with a minimum test prediction of `-1.85`), while other actual `0` cases were predicted between roughly `5` and nearly `8`. Because negative grades are impossible in practice, these large errors heavily inflate `RMSE (1.785)` compared to `MAE (1.187)`.
- **Interpreting Coefficients Critically (Correlation ≠ Causation):** While `G2` (`+0.975`) and `G1` (`+0.155`) strongly dominate the prediction and `failures` pulls grades down (`-0.388`), `studytime` shows a slight negative coefficient (`-0.093`) and `absences` a slight positive one (`+0.033`). This does not imply skipping class boosts grades; rather, those minor effects are overshadowed by prior exam performance (`G1`/`G2`) and statistical variance within a relatively small sample (395 rows).
- **Evaluation Note:** Random Forest was evaluated on the test set using default hyperparameters (`random_state=42`) without tuning on the validation split.

## Future Improvements
- Compare model performance **without `G1` and `G2`** to frame the problem as an early-semester at-risk student detector.
- Perform hyperparameter tuning on Random Forest using the validation set or cross-validation.
- Clip Linear Regression outputs to the valid `[0, 20]` grade range and plot Random Forest `feature_importances_`.

## Reference
Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T)
