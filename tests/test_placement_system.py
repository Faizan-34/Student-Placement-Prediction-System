import tempfile
import unittest

import pandas as pd

from src.placement_system import (
    feature_target_split,
    placement_recommendations,
    risk_category,
    train_project,
)


class PlacementSystemTests(unittest.TestCase):
    def test_feature_target_split_excludes_identifier_and_post_placement_salary(self):
        data = pd.DataFrame(
            {
                "student_id": [1, 2, 3, 4],
                "cgpa": [8.0, 6.0, 9.0, 7.0],
                "salary_package_lpa": [12.0, 0.0, 15.0, 0.0],
                "placement_status": ["Placed", "Not Placed", "Placed", "Not Placed"],
            }
        )

        features, target = feature_target_split(data)

        self.assertEqual(list(features.columns), ["cgpa"])
        self.assertEqual(target.tolist(), [1, 0, 1, 0])

    def test_risk_category_thresholds(self):
        self.assertEqual(risk_category(0.70), "High Placement Probability")
        self.assertEqual(risk_category(0.45), "Moderate Placement Probability")
        self.assertEqual(risk_category(0.449), "Low Placement Probability")

    def test_recommendations_compare_to_placed_student_benchmarks(self):
        student = {
            "cgpa": 7.0,
            "internships_count": 2,
            "backlogs": 1,
            "gender": "Female",
        }
        medians = {"cgpa": 8.0, "internships_count": 1.0, "backlogs": 0.0}

        self.assertEqual(
            placement_recommendations(student, medians),
            [
                "Strengthen academic performance and core subject preparation",
                "Prioritize clearing outstanding academic backlogs",
            ],
        )

    def test_training_saves_comparable_models_and_prediction_pipeline(self):
        count = 80
        data = pd.DataFrame(
            {
                "student_id": range(count),
                "cgpa": [5.0 + (index % 10) * 0.5 for index in range(count)],
                "internships_count": [index % 4 for index in range(count)],
                "branch": ["CSE" if index % 2 else "IT" for index in range(count)],
                "placement_status": [
                    "Placed" if index % 2 else "Not Placed" for index in range(count)
                ],
                "salary_package_lpa": [
                    12.0 if index % 2 else 0.0 for index in range(count)
                ],
            }
        )

        with tempfile.TemporaryDirectory() as output:
            summary = train_project(data, tune=False, artifact_dir=output)

        self.assertEqual(summary["split"]["train_rows"], 64)
        self.assertEqual(summary["split"]["test_rows"], 16)
        self.assertEqual(len(summary["model_evaluations"]), 4)
        self.assertFalse(summary["tuning"]["performed"])


if __name__ == "__main__":
    unittest.main()
