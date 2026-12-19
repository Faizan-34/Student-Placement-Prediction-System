# Student Placement Prediction System

An end-to-end placement analytics project based on `student_placement_prediction_dataset_2026.csv`. It includes dataset inspection, exploratory analysis, preprocessing, four model comparisons, hyperparameter tuning, feature importance, and an interactive student prediction dashboard.

## Run it

Use Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
streamlit run app.py
```

The CSV is expected beside `train.py`. To use another file:

```powershell
python -m src.train --data "C:\path\to\student_data.csv"
```

Training writes the selected model and reports to `artifacts/`. The dashboard can show dataset exploration without trained artifacts; training is needed for model results and predictions. Use `python -m src.train --skip-tuning` for a faster baseline comparison.

## Project workflow

1. **Load and inspect:** The dashboard shows initial, final, and random records, dimensions, types, unique values, missing-value counts, exact and ID duplicates, and descriptive statistics. It also flags numeric observations outside 1.5×IQR for review without automatically deleting valid extremes.
2. **Clean and prepare:** Numeric missing values are median-imputed; categorical missing values use the most-frequent value. The provided data has no missing cells. Exact duplicate records are reported, not automatically removed, to avoid discarding valid observations.
3. **Prevent leakage:** `student_id` and `salary_package_lpa` are excluded from predictors. `placement_status` is mapped to `Not Placed = 0` and `Placed = 1`.
4. **Explore:** The dashboard compares placement rates by gender, branch, college tier, and volunteer experience; compares key numeric fields by outcome; and displays numeric correlations. These comparisons are descriptive and do not establish cause.
5. **Split:** An 80:20 train/test split uses random state 42 and stratifies on placement status. Preprocessing is fitted within each model pipeline using training data only.
6. **Encode and scale:** Numeric fields are median-imputed and standardized. Categorical fields are most-frequent-imputed and one-hot encoded with support for unseen categories. Scaling benefits Logistic Regression, Linear SVM, and KNN; it is not required by Random Forest but is shared by the pipeline.
7. **Train and compare:** Logistic Regression, Random Forest, a calibrated Linear Support Vector Machine, and K-Nearest Neighbors are evaluated using accuracy, macro F1, precision, recall, and F1 for both classes. Macro F1 gives the placed and not-placed classes equal weight. Inspect each class's recall because accuracy can hide missed at-risk students.
8. **Analyze errors:** The dashboard shows the best baseline model's confusion matrix. False positives are not-placed students predicted placed; false negatives are placed students predicted not placed. Which error matters more depends on the intended intervention.
9. **Feature importance:** Random Forest impurity-based importances are exported. Importance indicates predictive contribution in this fitted model, not causation, and can be split among correlated predictors.
10. **Tune:** A small GridSearchCV is run on the best baseline model using three-fold cross-validation and macro F1. The tuned model is assessed on the held-out test set; the untouched test results are reported rather than assumed to improve.
11. **Predict and assess risk:** The dashboard accepts all pre-placement feature values and returns a predicted class and estimated placed probability. Risk bands are high (>= 0.70), moderate (>= 0.45), and low (< 0.45). Recommendations compare selected numeric values with historical placed-student medians and are preparation suggestions, not guarantees.
12. **Limitations and conclusion:** Historical patterns may not persist and may reflect access, institutional, or demographic bias. This is a decision-support demonstration, not a hiring/admissions decision-maker. A college should validate calibration and fairness, monitor drift, and keep a human in the loop before operational use.

## Outputs

- `artifacts/placement_model.joblib`: selected fitted preprocessing/model pipeline.
- `artifacts/training_summary.json`: dataset profile, split, per-model class metrics, confusion matrices, and tuning results.
- `artifacts/model_comparison.csv`: baseline model metric table.
- `artifacts/feature_importance.csv`: Random Forest feature importances.

## Verify

```powershell
python -m unittest discover -s tests -v
```
