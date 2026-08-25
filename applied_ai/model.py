"""Train, persist, and load a simple Iris classification model.

This module is intentionally small so it can serve as a reference for the
Applied AI Course: it shows the full lifecycle of an applied model, from
training on a dataset to persisting an artifact that a service can load.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Persisted model artifact location (created by `train`).
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "iris_model.joblib"

# Human-readable names for the four Iris measurements, in model input order.
FEATURE_NAMES = (
    "sepal_length_cm",
    "sepal_width_cm",
    "petal_length_cm",
    "petal_width_cm",
)


@dataclass
class TrainingResult:
    """Summary of a training run."""

    accuracy: float
    n_train: int
    n_test: int
    model_path: Path


def build_pipeline() -> Pipeline:
    """Create the model pipeline (scaling + random forest classifier)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(n_estimators=200, random_state=42),
            ),
        ]
    )


def train(model_path: Path = MODEL_PATH, random_state: int = 42) -> TrainingResult:
    """Train the Iris classifier and persist it to ``model_path``."""
    dataset = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        dataset.data,
        dataset.target,
        test_size=0.2,
        stratify=dataset.target,
        random_state=random_state,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    accuracy = float(pipeline.score(x_test, y_test))

    # Keep the class label names alongside the estimator so the API can map
    # numeric predictions back to species names without reloading the dataset.
    pipeline.target_names_ = list(dataset.target_names)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    return TrainingResult(
        accuracy=accuracy,
        n_train=len(x_train),
        n_test=len(x_test),
        model_path=model_path,
    )


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load the persisted model, training it first if the artifact is missing."""
    if not model_path.exists():
        train(model_path)
    return joblib.load(model_path)
