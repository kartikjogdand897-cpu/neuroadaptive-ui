"""Pure-Python behavior classifier for user interaction patterns."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Dict, List


FEATURE_COLUMNS = [
    "session_duration_min",
    "click_rate_per_min",
    "scroll_depth_pct",
    "navigation_changes",
    "error_count",
    "help_requests",
]

TARGET_COLUMN = "behavior_profile"


@dataclass
class TrainingReport:
    """Simple container for training metrics."""

    train_rows: int
    test_rows: int
    accuracy: float


class BehaviorClassifier:
    """Train and use a lightweight KNN-style behavior classifier."""

    def __init__(self, data_path: str) -> None:
        self.data_path = Path(data_path)
        self.training_rows: List[Dict[str, object]] = []
        self.label_order: List[str] = []
        self.feature_ranges: Dict[str, tuple[float, float]] = {}
        self.training_report: TrainingReport | None = None

    def load_data(self) -> List[Dict[str, object]]:
        """Load and validate the training dataset."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.data_path}")

        with self.data_path.open("r", newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            rows = list(reader)

        if not rows:
            raise ValueError("Dataset is empty.")

        missing_columns = [column for column in FEATURE_COLUMNS + [TARGET_COLUMN] if column not in rows[0]]
        if missing_columns:
            raise ValueError(
                f"Dataset is missing required columns: {', '.join(missing_columns)}"
            )

        parsed_rows: List[Dict[str, object]] = []
        for row in rows:
            parsed_rows.append(
                {
                    **{feature: float(row[feature]) for feature in FEATURE_COLUMNS},
                    TARGET_COLUMN: row[TARGET_COLUMN],
                }
            )

        return parsed_rows

    def train(self) -> TrainingReport:
        """Fit the model and store a lightweight evaluation report."""
        data = self.load_data()
        split_index = max(1, int(len(data) * 0.75))
        training_data = data[:split_index]
        test_data = data[split_index:]

        self.training_rows = training_data
        self.label_order = sorted({str(row[TARGET_COLUMN]) for row in data})
        self.feature_ranges = self._calculate_feature_ranges(data)

        correct_predictions = 0
        for row in test_data:
            expected = str(row[TARGET_COLUMN])
            predicted, _ = self._predict_from_rows(row, training_data)
            if predicted == expected:
                correct_predictions += 1

        accuracy = correct_predictions / len(test_data) if test_data else 1.0

        self.training_report = TrainingReport(
            train_rows=len(training_data),
            test_rows=len(test_data),
            accuracy=accuracy,
        )
        return self.training_report

    def predict(self, user_metrics: Dict[str, float]) -> Dict[str, object]:
        """Predict a behavior profile for one user."""
        self._ensure_trained()

        prediction, probabilities = self._predict_from_rows(user_metrics, self.training_rows)
        confidence = max(probabilities.values())

        return {
            "profile": prediction,
            "confidence": float(confidence),
            "probabilities": probabilities,
            "summary": self._build_summary(user_metrics, prediction),
        }

    def _ensure_trained(self) -> None:
        if self.training_report is None:
            raise RuntimeError("Model has not been trained yet. Call train() first.")

    def _calculate_feature_ranges(
        self, rows: List[Dict[str, object]]
    ) -> Dict[str, tuple[float, float]]:
        ranges: Dict[str, tuple[float, float]] = {}
        for feature in FEATURE_COLUMNS:
            values = [float(row[feature]) for row in rows]
            ranges[feature] = (min(values), max(values))
        return ranges

    def _predict_from_rows(
        self, user_metrics: Dict[str, object], rows: List[Dict[str, object]], k: int = 3
    ) -> tuple[str, Dict[str, float]]:
        neighbors = sorted(
            (
                (
                    self._distance(user_metrics, row),
                    str(row[TARGET_COLUMN]),
                )
                for row in rows
            ),
            key=lambda item: item[0],
        )[:k]

        votes = {label: 0 for label in self.label_order}
        for _, label in neighbors:
            votes[label] += 1

        total_votes = sum(votes.values()) or 1
        probabilities = {
            label: vote_count / total_votes for label, vote_count in votes.items()
        }
        prediction = max(probabilities, key=probabilities.get)
        return prediction, probabilities

    def _distance(
        self, user_metrics: Dict[str, object], training_row: Dict[str, object]
    ) -> float:
        squared_sum = 0.0
        for feature in FEATURE_COLUMNS:
            minimum, maximum = self.feature_ranges[feature]
            scale = maximum - minimum or 1.0
            user_value = (float(user_metrics[feature]) - minimum) / scale
            training_value = (float(training_row[feature]) - minimum) / scale
            squared_sum += (user_value - training_value) ** 2
        return sqrt(squared_sum)

    def _build_summary(self, metrics: Dict[str, float], profile: str) -> str:
        """Create a human-readable explanation of the prediction."""
        if profile == "focused_user":
            return (
                "High engagement, deep scrolling, and low friction suggest a user "
                "who is confidently moving through the interface."
            )
        if profile == "explorer_user":
            return (
                "Frequent navigation changes and active clicking suggest a curious "
                "user exploring many parts of the interface."
            )
        return (
            "Higher errors or help requests suggest a user who benefits from extra "
            "guidance and a simplified interface."
        )
