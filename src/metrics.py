"""Metrics, scorers and the shared repeated-CV evaluation routine."""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from src import config as C


def fault_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of true faults (label != normal) that are flagged as *some* fault."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fault = y_true != C.NORMAL_LABEL
    return float((y_pred[fault] != C.NORMAL_LABEL).mean())


def false_alarm_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Share of truly normal samples that are flagged as a fault."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    normal = y_true == C.NORMAL_LABEL
    return float((y_pred[normal] != C.NORMAL_LABEL).mean())


METRIC_NAMES = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "fault_recall", "false_alarm"]

SCORERS = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(precision_score, average="macro", zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "fault_recall": make_scorer(fault_recall),
    # greater_is_better=True only so the raw rate is returned (not negated).
    "false_alarm": make_scorer(false_alarm_rate),
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """All headline metrics for one set of predictions."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "fault_recall": fault_recall(y_true, y_pred),
        "false_alarm": false_alarm_rate(y_true, y_pred),
    }


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Per-class precision / recall / F1 / support."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(C.CLASS_NAMES)), average=None, zero_division=0
    )
    return pd.DataFrame({"class": C.CLASS_NAMES, "precision": p, "recall": r, "f1": f, "support": s})


def cv_splitter() -> RepeatedStratifiedKFold:
    """The one CV scheme used for every model comparison (5 folds x 3 repeats)."""
    return RepeatedStratifiedKFold(n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS, random_state=C.RANDOM_STATE)


def repeated_cv(model: BaseEstimator, X: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Run the shared repeated CV and return per-fold scores for every metric.

    Folds run in parallel across cores, so the model itself should use n_jobs=1.
    Because every model sees the identical folds, per-fold scores are paired and
    can be fed to the corrected resampled t-test.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = cross_validate(clone(model), X, y, cv=cv_splitter(), scoring=SCORERS, n_jobs=-1)
    return {m: res[f"test_{m}"] for m in METRIC_NAMES}


def summarize_cv(name: str, scores: dict[str, np.ndarray]) -> dict[str, float | str]:
    """Flatten per-fold scores into mean/std columns for a results table."""
    row: dict[str, float | str] = {"model": name}
    for m in METRIC_NAMES:
        row[f"{m}_mean"] = float(np.mean(scores[m]))
        row[f"{m}_std"] = float(np.std(scores[m], ddof=1))
    return row
