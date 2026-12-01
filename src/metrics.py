from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def collect_labels(dataset) -> np.ndarray:
    return np.concatenate([labels.numpy() for _, labels in dataset], axis=0)


def evaluate_predictions(model, dataset, class_names: list[str]):
    probabilities = model.predict(dataset, verbose=0)
    true_labels = collect_labels(dataset)
    predicted_labels = probabilities.argmax(axis=1)
    metrics = {
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "macro_precision": float(precision_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true_labels, predicted_labels, average="weighted", zero_division=0)),
    }
    report = pd.DataFrame(classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )).transpose()
    predictions = pd.DataFrame({
        "true_index": true_labels,
        "true_label": [class_names[i] for i in true_labels],
        "predicted_index": predicted_labels,
        "predicted_label": [class_names[i] for i in predicted_labels],
        "confidence": probabilities.max(axis=1),
    })
    for index, name in enumerate(class_names):
        predictions[f"probability_{name}"] = probabilities[:, index]
    matrix = confusion_matrix(true_labels, predicted_labels, labels=list(range(len(class_names))))
    return metrics, report, predictions, matrix


def save_confusion_matrix(matrix: np.ndarray, class_names: list[str], output: str | Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set_xticks(range(len(class_names)), labels=class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)), labels=class_names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Validation confusion matrix")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", color="white" if matrix[row, column] > threshold else "black")
    figure.tight_layout()
    figure.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(figure)
