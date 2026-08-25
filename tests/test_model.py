"""Tests for the Iris model training/loading lifecycle."""

from __future__ import annotations

from applied_ai.model import FEATURE_NAMES, load_model, train


def test_train_produces_accurate_model(tmp_path):
    model_path = tmp_path / "iris_model.joblib"
    result = train(model_path=model_path)

    assert model_path.exists()
    assert result.n_train == 120
    assert result.n_test == 30
    # Iris is an easy dataset; a healthy pipeline should clear this bar.
    assert result.accuracy >= 0.9


def test_load_model_trains_when_missing(tmp_path):
    model_path = tmp_path / "iris_model.joblib"
    assert not model_path.exists()

    model = load_model(model_path=model_path)

    assert model_path.exists()
    # setosa-like measurements should predict class 0.
    prediction = model.predict([[5.1, 3.5, 1.4, 0.2]])
    assert int(prediction[0]) == 0
    assert len(FEATURE_NAMES) == 4
