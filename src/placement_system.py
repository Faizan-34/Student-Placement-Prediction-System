from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "student_placement_prediction_dataset_2026.csv"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "placement_model.joblib"
SUMMARY_PATH = ARTIFACT_DIR / "training_summary.json"
TARGET = "placement_status"
EXCLUDED_FEATURES = {"student_id", "salary_package_lpa", TARGET}
CATEGORICAL_FEATURES = [
    "gender",
    "branch",
    "college_tier",
    "volunteer_experience",
]
LABELS = ["Not Placed", "Placed"]
TARGET_MAP = {"Not Placed": 0, "Placed": 1}
RANDOM_STATE = 42


def load_dataset(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the supplied placement dataset."""
    data = pd.read_csv(path)
    required = {
        "student_id",
        "age",
        "gender",
        "cgpa",
        "branch",
        "college_tier",
        "internships_count",
        "projects_count",
        "certifications_count",
        "coding_skill_score",
        "aptitude_score",
        "communication_skill_score",
        "logical_reasoning_score",
        "hackathons_participated",
        "github_repos",
        "linkedin_connections",
        "mock_interview_score",
        "attendance_percentage",
        "backlogs",
        "extracurricular_score",
        "leadership_score",
        "volunteer_experience",
        "sleep_hours",
        "study_hours_per_day",
        TARGET,
        "salary_package_lpa",
    }
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    unexpected_labels = set(data[TARGET].dropna().unique()).difference(TARGET_MAP)
    if unexpected_labels:
        raise ValueError(f"Unexpected {TARGET} values: {sorted(unexpected_labels)}")
    if data[TARGET].isna().any():
        raise ValueError(f"{TARGET} contains missing values.")
    if data.empty:
        raise ValueError("Dataset contains no student records.")
    return data


def feature_target_split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate pre-placement predictors from the binary placement outcome."""
    features = data.drop(columns=[column for column in EXCLUDED_FEATURES if column in data])
    target = data[TARGET].map(TARGET_MAP).astype("int8")
    if TARGET in features or "student_id" in features or "salary_package_lpa" in features:
        raise ValueError("Target, identifier, or post-placement salary leaked into features.")
    return features, target


def dataset_summary(data: pd.DataFrame) -> dict[str, Any]:
    features, target = feature_target_split(data)
    numeric = data.select_dtypes(include=np.number)
    quartiles = numeric.quantile([0.25, 0.75])
    spread = quartiles.loc[0.75] - quartiles.loc[0.25]
    outlier_counts = (
        (numeric < quartiles.loc[0.25] - 1.5 * spread)
        | (numeric > quartiles.loc[0.75] + 1.5 * spread)
    ).sum()
    return {
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "column_names": list(data.columns),
        "dtypes": {key: str(value) for key, value in data.dtypes.items()},
        "missing_values": {key: int(value) for key, value in data.isna().sum().items()},
        "duplicate_rows": int(data.duplicated().sum()),
        "duplicate_student_ids": int(data["student_id"].duplicated().sum()),
        "numeric_iqr_outlier_counts": {
            key: int(value)
            for key, value in outlier_counts.items()
            if key not in {"student_id", "salary_package_lpa"}
        },
        "target_counts": {
            "Not Placed": int((target == 0).sum()),
            "Placed": int((target == 1).sum()),
        },
        "class_balance": {
            key: float(value)
            for key, value in target.map({0: "Not Placed", 1: "Placed"})
            .value_counts(normalize=True)
            .items()
        },
        "feature_columns": list(features.columns),
        "numeric_summary": numeric.describe().round(3).to_dict(),
        "unique_values": {
            column: sorted(data[column].dropna().astype(str).unique().tolist())
            for column in CATEGORICAL_FEATURES + [TARGET]
            if column in data
        },
    }


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    categorical = [column for column in CATEGORICAL_FEATURES if column in features.columns]
    numeric = [column for column in features.columns if column not in categorical]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical),
        ],
        remainder="drop",
    )


def make_models(features: pd.DataFrame) -> dict[str, Pipeline]:
    classifiers = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=160,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=LinearSVC(
                dual="auto",
                max_iter=3000,
                random_state=RANDOM_STATE,
            ),
            method="sigmoid",
            cv=3,
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=9,
            weights="distance",
            algorithm="kd_tree",
            n_jobs=-1,
        ),
    }
    return {
        name: Pipeline(
            [
                ("preprocessor", make_preprocessor(features)),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def evaluate_model(model: Pipeline, features: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
    predictions = model.predict(features)
    report = classification_report(
        target,
        predictions,
        labels=[0, 1],
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(target, predictions)),
        "macro_f1": float(f1_score(target, predictions, average="macro", zero_division=0)),
        "precision_not_placed": float(precision_score(target, predictions, pos_label=0, zero_division=0)),
        "recall_not_placed": float(recall_score(target, predictions, pos_label=0, zero_division=0)),
        "f1_not_placed": float(f1_score(target, predictions, pos_label=0, zero_division=0)),
        "precision_placed": float(precision_score(target, predictions, pos_label=1, zero_division=0)),
        "recall_placed": float(recall_score(target, predictions, pos_label=1, zero_division=0)),
        "f1_placed": float(f1_score(target, predictions, pos_label=1, zero_division=0)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }


def tuning_grid(model_name: str) -> dict[str, list[Any]]:
    grids = {
        "Logistic Regression": {
            "classifier__C": [0.5, 1.0, 2.0],
        },
        "Random Forest": {
            "classifier__n_estimators": [120, 200],
            "classifier__min_samples_leaf": [1, 3],
        },
        "Support Vector Machine": {
            "classifier__estimator__C": [0.5, 1.0],
        },
        "K-Nearest Neighbors": {
            "classifier__n_neighbors": [5, 11],
        },
    }
    return grids[model_name]


def train_project(
    data: pd.DataFrame,
    *,
    tune: bool = True,
    artifact_dir: str | Path = ARTIFACT_DIR,
) -> dict[str, Any]:
    features, target = feature_target_split(data)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    fitted_models: dict[str, Pipeline] = {}
    evaluations: dict[str, dict[str, Any]] = {}
    for name, model in make_models(features).items():
        model.fit(x_train, y_train)
        fitted_models[name] = model
        evaluations[name] = evaluate_model(model, x_test, y_test)

    best_name = max(evaluations, key=lambda name: evaluations[name]["macro_f1"])
    best_model = fitted_models[best_name]
    tuned_evaluation = None
    best_parameters: dict[str, Any] = {}
    best_cv_score = None

    if tune:
        search = GridSearchCV(
            estimator=make_models(features)[best_name],
            param_grid=tuning_grid(best_name),
            scoring="f1_macro",
            cv=3,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        best_model = search.best_estimator_
        best_parameters = search.best_params_
        best_cv_score = float(search.best_score_)
        tuned_evaluation = evaluate_model(best_model, x_test, y_test)

    rf_model = fitted_models["Random Forest"]
    transformed_names = rf_model.named_steps["preprocessor"].get_feature_names_out()
    importances = rf_model.named_steps["classifier"].feature_importances_
    feature_importance = (
        pd.DataFrame({"feature": transformed_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    placed_medians = (
        features.loc[target == 1]
        .select_dtypes(include=np.number)
        .median()
        .to_dict()
    )
    summary = {
        "dataset": dataset_summary(data),
        "split": {
            "train_rows": int(len(x_train)),
            "test_rows": int(len(x_test)),
            "test_size": 0.2,
            "random_state": RANDOM_STATE,
            "stratified": True,
        },
        "model_evaluations": evaluations,
        "best_model_name": best_name,
        "best_model_evaluation": evaluations[best_name],
        "tuning": {
            "performed": tune,
            "best_parameters": best_parameters,
            "best_cv_macro_f1": best_cv_score,
            "holdout_evaluation": tuned_evaluation,
        },
        "placed_student_numeric_medians": {
            key: float(value) for key, value in placed_medians.items()
        },
    }
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out / MODEL_PATH.name)
    feature_importance.to_csv(out / "feature_importance.csv", index=False)
    pd.DataFrame.from_dict(evaluations, orient="index").drop(
        columns=["classification_report", "confusion_matrix"]
    ).to_csv(out / "model_comparison.csv", index_label="model")
    (out / SUMMARY_PATH.name).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def risk_category(placed_probability: float) -> str:
    if placed_probability >= 0.70:
        return "High Placement Probability"
    if placed_probability >= 0.45:
        return "Moderate Placement Probability"
    return "Low Placement Probability"


def placement_recommendations(
    student: dict[str, Any], placed_medians: dict[str, float]
) -> list[str]:
    """Compare selected skills to historical placed-student medians, not causal rules."""
    comparisons = {
        "cgpa": ("Strengthen academic performance and core subject preparation", True),
        "internships_count": ("Seek relevant internship or practical experience", True),
        "projects_count": ("Build and clearly document practical projects", True),
        "certifications_count": ("Consider relevant, skill-backed certifications", True),
        "coding_skill_score": ("Practice coding and problem-solving consistently", True),
        "aptitude_score": ("Practice quantitative and aptitude assessments", True),
        "communication_skill_score": ("Practice concise verbal and written communication", True),
        "logical_reasoning_score": ("Practice logical reasoning questions", True),
        "mock_interview_score": ("Do mock interviews and review feedback", True),
        "attendance_percentage": ("Improve class attendance where feasible", True),
        "backlogs": ("Prioritize clearing outstanding academic backlogs", False),
    }
    recommendations = []
    for column, (message, higher_is_better) in comparisons.items():
        if column not in student or column not in placed_medians:
            continue
        value = float(student[column])
        benchmark = float(placed_medians[column])
        if (higher_is_better and value < benchmark) or (
            not higher_is_better and value > benchmark
        ):
            recommendations.append(message)
    return recommendations[:5]


def load_trained_artifacts(
    artifact_dir: str | Path = ARTIFACT_DIR,
) -> tuple[Pipeline, dict[str, Any]]:
    out = Path(artifact_dir)
    model_path = out / MODEL_PATH.name
    summary_path = out / SUMMARY_PATH.name
    if not model_path.exists() or not summary_path.exists():
        raise FileNotFoundError(
            f"Trained model files were not found in {out}. Run `python train.py` first."
        )
    model = joblib.load(model_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return model, summary
