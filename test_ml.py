import numpy as np
import pytest

from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    save_model,
    train_model,
)


@pytest.fixture
def training_data():
    """Return a small binary classification dataset."""
    features = np.array([[0], [0], [0], [1], [1], [1]])
    labels = np.array([0, 0, 0, 1, 1, 1])
    return features, labels


def test_model_learns_simple_pattern(training_data):
    """The classifier predicts both classes on a separable dataset."""
    features, labels = training_data
    model = train_model(features, labels)

    predictions = inference(model, np.array([[0], [1]]))

    np.testing.assert_array_equal(predictions, [0, 1])


def test_compute_model_metrics():
    """Precision, recall, and F1 match the expected binary metrics."""
    labels = np.array([1, 1, 1, 0, 0])
    predictions = np.array([1, 0, 0, 1, 0])

    precision, recall, f1 = compute_model_metrics(labels, predictions)

    assert (precision, recall, f1) == pytest.approx((0.5, 1 / 3, 0.4))


def test_model_save_and_load_preserve_predictions(training_data, tmp_path):
    """A reloaded model produces the same predictions as the original."""
    features, labels = training_data
    model = train_model(features, labels)
    model_path = tmp_path / "model.pkl"

    save_model(model, model_path)
    reloaded_model = load_model(model_path)

    np.testing.assert_array_equal(
        inference(reloaded_model, features),
        inference(model, features),
    )
