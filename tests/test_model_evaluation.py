import numpy as np
import pytest

from src.model_evaluation import classification_metrics, detailed_classification_report


def test_classification_metrics_are_macro_averaged() -> None:
    predictions = np.array([[4.0, 1.0], [0.1, 3.0], [2.0, 1.0]])
    labels = np.array([0, 1, 1])
    metrics = classification_metrics(predictions, labels)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert 0 <= metrics["macro_f1"] <= 1


def test_detailed_report_contains_all_labels() -> None:
    predictions = np.array([[4.0, 1.0], [0.1, 3.0]])
    labels = np.array([0, 1])
    report = detailed_classification_report(predictions, labels, ["sadness", "joy"])
    assert set(report["per_class"]) == {"sadness", "joy"}
    assert report["confusion_matrix"] == [[1, 0], [0, 1]]
