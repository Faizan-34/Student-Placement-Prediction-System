from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.placement_system import (
    ARTIFACT_DIR,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODEL_PATH,
    SUMMARY_PATH,
    feature_target_split,
    load_dataset,
    load_trained_artifacts,
    placement_recommendations,
    risk_category,
)

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


@st.cache_resource
def get_artifacts():
    return load_trained_artifacts()


@st.cache_data
def get_summary():
    if not SUMMARY_PATH.exists():
        return None
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@st.cache_data
def get_importances() -> pd.DataFrame | None:
    path = ARTIFACT_DIR / "feature_importance.csv"
    return pd.read_csv(path) if path.exists() else None


def show_data_exploration(data: pd.DataFrame) -> None:
    st.header("Dataset exploration")
    summary = get_summary()
    target_counts = data["placement_status"].value_counts()
    metric_cols = st.columns(4)
    metric_cols[0].metric("Students", f"{len(data):,}")
    metric_cols[1].metric("Columns", str(len(data.columns)))
    metric_cols[2].metric("Placed", f"{target_counts.get('Placed', 0):,}")
    metric_cols[3].metric("Not placed", f"{target_counts.get('Not Placed', 0):,}")

    with st.expander("Dataset inspection"):
        first, last, random = st.tabs(["First rows", "Last rows", "Random sample"])
        first.dataframe(data.head())
        last.dataframe(data.tail())
        random.dataframe(data.sample(min(10, len(data)), random_state=42))
        st.subheader("Types, missing values, and duplicates")
        inspection = pd.DataFrame(
            {
                "data_type": data.dtypes.astype(str),
                "missing": data.isna().sum(),
                "unique_values": data.nunique(dropna=False),
            }
        )
        st.dataframe(inspection)
        st.write(f"Exact duplicate rows: {data.duplicated().sum():,}")
        st.dataframe(data.describe(include="all").transpose())

    if summary:
        with st.expander("Unusual numeric observations (IQR rule)"):
            outlier_counts = summary["dataset"]["numeric_iqr_outlier_counts"]
            st.write(
                "Counts outside 1.5×IQR are screening flags, not automatic errors; "
                "valid extremes are retained."
            )
            st.dataframe(
                pd.Series(outlier_counts, name="observations_outside_IQR").to_frame()
            )

    st.subheader("Placement outcome")
    count_col, rate_col = st.columns(2)
    count_col.bar_chart(target_counts)
    count_col.caption(
        "The dataset has a moderately balanced target; stratified splitting preserves this ratio."
    )

    categorical = st.selectbox(
        "Compare outcomes across a category",
        ["branch", "college_tier", "gender", "volunteer_experience"],
    )
    rates = (
        data.groupby(categorical, observed=True)["placement_status"]
        .apply(lambda values: (values == "Placed").mean() * 100)
        .sort_values(ascending=False)
        .rename("placement_rate_percent")
    )
    rate_col.bar_chart(rates)
    rate_col.caption(
        "Observed historical placement rates; group differences are associations, not causes."
    )

    numeric_features = [
        "cgpa",
        "internships_count",
        "projects_count",
        "coding_skill_score",
        "aptitude_score",
        "communication_skill_score",
        "logical_reasoning_score",
        "mock_interview_score",
        "attendance_percentage",
        "backlogs",
        "certifications_count",
        "hackathons_participated",
        "github_repos",
        "leadership_score",
        "study_hours_per_day",
    ]
    selected = st.selectbox("Compare a numeric feature by placement", numeric_features)
    grouped = data.groupby("placement_status", observed=True)[selected].agg(
        ["mean", "median"]
    )
    st.bar_chart(grouped)
    st.caption(
        "Means and medians are descriptive comparisons, not evidence of causation."
    )

    st.subheader("Numeric feature correlation")
    correlation_data = data.select_dtypes(include="number").drop(
        columns=["student_id", "salary_package_lpa"], errors="ignore"
    )
    correlation_data["placement_status"] = data["placement_status"].map(
        {"Not Placed": 0, "Placed": 1}
    )
    correlation = correlation_data.corr(numeric_only=True)
    fig, axis = plt.subplots(figsize=(12, 8))
    image = axis.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    axis.set_xticks(range(len(correlation.columns)))
    axis.set_xticklabels(correlation.columns, rotation=90, fontsize=7)
    axis.set_yticks(range(len(correlation.columns)))
    axis.set_yticklabels(correlation.columns, fontsize=7)
    fig.colorbar(image, ax=axis, shrink=0.8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Placement status is shown as 0 = Not Placed and 1 = Placed. Pearson "
        "correlation measures linear association only and does not establish causality."
    )
    if summary:
        st.info(
            f"Missing cells: {sum(summary['dataset']['missing_values'].values()):,}. "
            f"Exact duplicate rows: {summary['dataset']['duplicate_rows']:,}. "
            f"Duplicate student IDs: {summary['dataset']['duplicate_student_ids']:,}. "
            "The preprocessing pipeline uses median imputation for numeric fields, "
            "most-frequent imputation for categories, one-hot encoding, and numeric scaling."
        )


def show_model_performance() -> None:
    st.header("Model comparison and evaluation")
    if not SUMMARY_PATH.exists():
        st.warning(
            "Train the models first. From the project folder run `python train.py`."
        )
        return
    summary = get_summary()
    evaluations = summary["model_evaluations"]
    comparison = pd.DataFrame(evaluations).T.drop(
        columns=["classification_report", "confusion_matrix"]
    )
    st.dataframe(comparison.style.format("{:.3f}"))
    st.caption(
        "Macro F1 gives both classes equal weight. Review each class's recall as well: "
        "low recall for Not Placed means students at risk may be missed."
    )

    best_name = summary["best_model_name"]
    best = summary["best_model_evaluation"]
    st.subheader(f"Best baseline: {best_name}")
    st.write(
        f"Test macro F1: {best['macro_f1']:.3f}; accuracy: {best['accuracy']:.3f}."
    )
    matrix = pd.DataFrame(
        best["confusion_matrix"],
        index=["Actual Not Placed", "Actual Placed"],
        columns=["Predicted Not Placed", "Predicted Placed"],
    )
    st.write("Confusion matrix")
    st.dataframe(matrix)
    st.caption(
        "False positives are students predicted placed who were not placed; "
        "false negatives are placed students predicted not placed. The more costly "
        "error depends on how the college uses the result."
    )

    tuning = summary["tuning"]
    if tuning["performed"]:
        st.subheader("Hyperparameter tuning")
        tuned = tuning["holdout_evaluation"]
        st.write(
            f"Selected model: {best_name}. Best 3-fold CV macro F1: "
            f"{tuning['best_cv_macro_f1']:.3f}. "
            f"Baseline holdout macro F1: {best['macro_f1']:.3f}; "
            f"tuned holdout macro F1: {tuned['macro_f1']:.3f}."
        )
        st.json(tuning["best_parameters"])
        if tuned["macro_f1"] > best["macro_f1"]:
            st.success("Tuning improved holdout macro F1.")
        else:
            st.info(
                "Tuning did not improve holdout macro F1; complexity is not a guarantee of improvement."
            )

    importances = get_importances()
    if importances is not None:
        st.subheader("Random Forest feature importance")
        st.bar_chart(importances.head(15).set_index("feature")["importance"])
        st.caption(
            "Tree-based impurity importance describes this fitted model; it does not "
            "show causation and can distribute importance across correlated features."
        )


def add_numeric_input(column: str, values: pd.Series, default: float) -> float | int:
    minimum = float(values.min())
    maximum = float(values.max())
    default = min(max(default, minimum), maximum)
    is_count = column in {
        "age",
        "internships_count",
        "projects_count",
        "certifications_count",
        "hackathons_participated",
        "github_repos",
        "linkedin_connections",
        "backlogs",
    }
    if is_count:
        return int(
            st.number_input(
                column.replace("_", " ").title(),
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(round(default)),
                step=1,
            )
        )
    return float(
        st.number_input(
            column.replace("_", " ").title(),
            min_value=minimum,
            max_value=maximum,
            value=float(default),
            step=0.1,
        )
    )


def show_prediction(data: pd.DataFrame) -> None:
    st.header("Predict placement readiness")
    st.warning(
        "This is a decision-support estimate from historical data, not a guarantee "
        "or a substitute for human review. Do not use it as the sole basis for "
        "student opportunities."
    )
    if not MODEL_PATH.exists():
        st.info(
            "Train the models first. From the project folder run `python train.py`."
        )
        return
    model, summary = get_artifacts()
    features, _ = feature_target_split(data)
    placed_medians = summary["placed_student_numeric_medians"]
    defaults = features.median(numeric_only=True).to_dict()
    categories = {
        column: sorted(features[column].dropna().astype(str).unique())
        for column in CATEGORICAL_FEATURES
        if column in features
    }
    defaults_categorical = {
        column: str(features[column].mode().iloc[0]) for column in categories
    }

    with st.form("student_prediction"):
        values = {}
        columns = st.columns(3)
        for index, column in enumerate(features.columns):
            with columns[index % 3]:
                if column in categories:
                    options = categories[column]
                    default = defaults_categorical[column]
                    values[column] = st.selectbox(
                        column.replace("_", " ").title(),
                        options,
                        index=options.index(default),
                    )
                else:
                    values[column] = add_numeric_input(
                        column, features[column], defaults[column]
                    )
        submitted = st.form_submit_button("Estimate placement probability")

    if submitted:
        student = pd.DataFrame([values], columns=features.columns)
        probability = float(model.predict_proba(student)[0][1])
        predicted = "Placed" if probability >= 0.5 else "Not Placed"
        st.subheader(predicted)
        st.metric("Estimated placement probability", f"{probability:.1%}")
        st.progress(probability)
        st.info(risk_category(probability))
        recommendations = placement_recommendations(values, placed_medians)
        st.subheader("Potential preparation areas")
        if recommendations:
            for recommendation in recommendations:
                st.write(f"- {recommendation}")
        else:
            st.write(
                "The selected numeric indicators are at or above the historical "
                "placed-student median benchmarks used here."
            )
        st.caption(
            "Benchmarks and recommendations are descriptive comparisons with "
            "historical placed students, not causal findings or guaranteed outcomes."
        )


def main() -> None:
    st.title("🎓 Student Placement Prediction System")
    st.caption(
        "Placement analytics, model evaluation, and pre-placement student risk insights"
    )
    try:
        data = get_dataset()
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load the placement dataset: {error}")
        st.stop()

    page = st.sidebar.radio(
        "Project workspace",
        ["Overview & EDA", "Model performance", "Student prediction"],
    )
    if page == "Overview & EDA":
        show_data_exploration(data)
    elif page == "Model performance":
        show_model_performance()
    else:
        show_prediction(data)


if __name__ == "__main__":
    main()
