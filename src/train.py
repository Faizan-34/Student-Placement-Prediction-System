import argparse

from src.placement_system import DATA_PATH, load_dataset, train_project


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the student placement prediction models."
    )
    parser.add_argument(
        "--data",
        default=str(DATA_PATH),
        help="Path to the placement CSV file.",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip GridSearchCV and compare baseline models only.",
    )
    args = parser.parse_args()

    data = load_dataset(args.data)
    summary = train_project(data, tune=not args.skip_tuning)
    print(f"Records: {summary['dataset']['rows']:,}")
    print(
        "Target counts: "
        f"{summary['dataset']['target_counts']['Placed']:,} placed, "
        f"{summary['dataset']['target_counts']['Not Placed']:,} not placed"
    )
    print(f"Training rows: {summary['split']['train_rows']:,}")
    print(f"Test rows: {summary['split']['test_rows']:,}")
    print(f"Best baseline model by macro F1: {summary['best_model_name']}")
    print(
        "Baseline test macro F1: " f"{summary['best_model_evaluation']['macro_f1']:.4f}"
    )
    if summary["tuning"]["performed"]:
        tuned = summary["tuning"]["holdout_evaluation"]
        print(
            f"Best cross-validation macro F1: {summary['tuning']['best_cv_macro_f1']:.4f}"
        )
        print(f"Best parameters: {summary['tuning']['best_parameters']}")
        print(f"Tuned holdout macro F1: {tuned['macro_f1']:.4f}")
    print("Saved model and reports to artifacts/.")


if __name__ == "__main__":
    main()
