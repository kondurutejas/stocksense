"""Expand the learning history and score untouched chronological predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit


def splits(size: int, window: int, fraction: float, folds: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Reserve a final holdout and purge one label endpoint at every boundary."""
    if window < 1 or folds < 2 or not 0 < fraction < 1:
        raise ValueError("Use a positive window, at least two folds and a fraction between 0 and 1.")
    eligible = np.arange(window - 1, size)
    cut = int(len(eligible) * (1 - fraction))
    development, holdout = eligible[:max(0, cut - 1)], eligible[cut:]
    if len(development) < 5 * (folds + 1) or len(holdout) < 2:
        raise ValueError("Too few sessions for this configuration. Select a longer date range.")
    result = [("Walk-forward", development[a], development[b]) for a, b in
              TimeSeriesSplit(n_splits=folds, gap=1).split(development)]
    return result + [("Holdout", development, holdout)]


def score(actual: pd.Series, probability: pd.Series, threshold: float = 0.5) -> dict[str, float]:
    """Score class probabilities at the supplied decision threshold."""
    pred = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, pred, labels=[0, 1]).ravel()
    return {"Samples": len(actual), "Accuracy": accuracy_score(actual, pred),
            "Precision": precision_score(actual, pred, zero_division=0),
            "Recall": recall_score(actual, pred, zero_division=0),
            "F1": f1_score(actual, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(actual, probability) if actual.nunique() == 2 else np.nan,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}
