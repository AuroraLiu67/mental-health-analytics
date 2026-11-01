from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def classification_metrics(
    predictions: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    predicted_labels = np.argmax(predictions, axis=-1)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        labels,
        predicted_labels,
        average="macro",
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, predicted_labels)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
    }


def detailed_classification_report(
    predictions: np.ndarray,
    labels: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    predicted_labels = np.argmax(predictions, axis=-1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predicted_labels,
        labels=list(range(len(label_names))),
        zero_division=0,
    )
    return {
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(label_names)
        },
        "confusion_matrix": confusion_matrix(
            labels,
            predicted_labels,
            labels=list(range(len(label_names))),
        ).tolist(),
    }
