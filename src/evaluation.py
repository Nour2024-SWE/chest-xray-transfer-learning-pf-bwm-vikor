import time
import numpy as np
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, confusion_matrix
)


CRITERIA_NAMES = [
    "Accuracy", "Sensitivity", "Specificity", "Precision",
    "F1-Score", "AUC", "Time(ms)"
]


def evaluate_model(model, x_test, y_test, warmup=5, repetitions=50):
    probabilities = model.predict(x_test, verbose=0).reshape(-1)
    predictions = (probabilities >= 0.5).astype(np.int32)

    accuracy = accuracy_score(y_test, predictions)
    sensitivity = recall_score(y_test, predictions, zero_division=0)
    precision = precision_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities) if len(np.unique(y_test)) == 2 else float("nan")

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    sample = np.expand_dims(x_test[0], axis=0)
    for _ in range(warmup):
        model.predict(sample, verbose=0)

    start = time.perf_counter()
    for _ in range(repetitions):
        model.predict(sample, verbose=0)
    elapsed = time.perf_counter() - start
    average_ms = (elapsed / repetitions) * 1000.0

    return [
        accuracy, sensitivity, specificity, precision,
        f1, auc, average_ms
    ]
