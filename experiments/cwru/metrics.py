"""Classification metrics shared by CWRU baseline experiments."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def classification_metrics(
    targets: np.ndarray, predictions: np.ndarray, class_names: list[str]
) -> dict[str, object]:
    targets = np.asarray(targets, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if (
        targets.ndim != 1
        or predictions.shape != targets.shape
        or targets.size == 0
        or not class_names
    ):
        raise ValueError("Targets and predictions must be matching non-empty vectors.")

    labels = np.arange(len(class_names))
    if (
        np.any(targets < 0)
        or np.any(targets >= len(class_names))
        or np.any(predictions < 0)
        or np.any(predictions >= len(class_names))
    ):
        raise ValueError("Targets or predictions are outside the configured classes.")

    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=labels, zero_division=0
    )
    return {
        "sample_count": int(targets.size),
        "accuracy_percent": float(accuracy_score(targets, predictions) * 100),
        "balanced_accuracy_percent": float(
            balanced_accuracy_score(targets, predictions) * 100
        ),
        "macro_f1_percent": float(
            f1_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
            * 100
        ),
        "per_class": [
            {
                "label": label,
                "class_name": class_names[label],
                "support": int(support[label]),
                "precision_percent": float(precision[label] * 100),
                "recall_percent": float(recall[label] * 100),
                "f1_percent": float(f1[label] * 100),
            }
            for label in range(len(class_names))
        ],
        "confusion_matrix_labels": class_names,
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=labels
        ).tolist(),
    }
