"""Quick model comparison with stratified 5-fold CV on the training split.

The data is split 80/20 (stratified, random_state=42); the 20 % test part is
NOT touched here, it is held out for the final evaluation in phase 2.
All models are scored with stratified 5-fold CV on the 80 % training part.

Reported per model (mean ± std over the 5 folds):
  * accuracy, macro F1
  * fault recall: share of true fault samples (labels 1-3) that are predicted
    as *some* fault, i.e. faults not missed as "normal"
  * mean fit time per fold and prediction time per sample (batch prediction)
  * serialized model size after one fit on the full training split

Usage (from the project root):
    python src/quick_check.py
"""

import pickle
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "NEV_fault_dataset.csv"
TAB_DIR = ROOT / "results" / "tables"

LABEL_COL = "Fault Label"
NORMAL = 0
RANDOM_STATE = 42


def fault_recall(y_true, y_pred) -> float:
    """Fraction of fault samples (label != NORMAL) not predicted as NORMAL."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    is_fault = y_true != NORMAL
    return float((y_pred[is_fault] != NORMAL).mean())


def build_models() -> dict:
    """Candidate models. Scale-sensitive models get a StandardScaler in a Pipeline
    so the scaler is fit only on each training fold (no leakage into validation)."""
    rs = RANDOM_STATE
    models = {
        "Dummy (most_frequent)": DummyClassifier(strategy="most_frequent"),
        "Dummy (stratified)": DummyClassifier(strategy="stratified", random_state=rs),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "DecisionTree": DecisionTreeClassifier(random_state=rs),
        "RandomForest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=rs),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=200, n_jobs=-1, random_state=rs),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=rs),
        "SVC (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        "KNeighbors": make_pipeline(StandardScaler(), KNeighborsClassifier()),
        "MLP (64,32)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=rs),
        ),
    }
    # Optional gradient-boosting libraries: skip cleanly if not installed.
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(n_jobs=-1, random_state=rs, eval_metric="mlogloss")
    except ImportError:
        print("xgboost not installed - skipping XGBoost")
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(n_jobs=-1, random_state=rs, verbose=-1)
    except ImportError:
        print("lightgbm not installed - skipping LightGBM")
    return models


def main() -> None:
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=LABEL_COL).to_numpy()
    y = df[LABEL_COL].round().astype(int).to_numpy()

    # Hold out 20 % for the final test in phase 2; only X_train is used below.
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Training split: {X_train.shape[0]} samples, class counts {np.bincount(y_train).tolist()}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {"accuracy": "accuracy", "f1_macro": "f1_macro", "fault_recall": make_scorer(fault_recall)}
    n_val = len(y_train) / cv.get_n_splits()  # validation samples per fold

    rows = []
    for name, model in build_models().items():
        with warnings.catch_warnings():
            # Dummy classifiers produce zero-division warnings for unpredicted classes.
            warnings.simplefilter("ignore")
            res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

        # Model size: fit once on the whole training split and measure the pickle.
        fitted = clone(model).fit(X_train, y_train)
        size_kb = len(pickle.dumps(fitted)) / 1024

        # score_time covers predict() for all three scorers (3 predictions per fold).
        pred_us = res["score_time"].mean() / 3 / n_val * 1e6

        rows.append({
            "model": name,
            "acc_mean": res["test_accuracy"].mean(), "acc_std": res["test_accuracy"].std(),
            "f1_mean": res["test_f1_macro"].mean(), "f1_std": res["test_f1_macro"].std(),
            "fault_rec_mean": res["test_fault_recall"].mean(), "fault_rec_std": res["test_fault_recall"].std(),
            "fit_s": res["fit_time"].mean(),
            "pred_us_per_sample": pred_us,
            "size_kb": size_kb,
        })
        print(f"  done: {name}")

    table = pd.DataFrame(rows).sort_values("f1_mean", ascending=False)
    table.to_csv(TAB_DIR / "quick_check_cv.csv", index=False, float_format="%.6f")

    # Pretty print as mean ± std.
    pretty = pd.DataFrame({
        "model": table["model"],
        "accuracy": [f"{m:.4f} ± {s:.4f}" for m, s in zip(table.acc_mean, table.acc_std)],
        "macro F1": [f"{m:.4f} ± {s:.4f}" for m, s in zip(table.f1_mean, table.f1_std)],
        "fault recall": [f"{m:.4f} ± {s:.4f}" for m, s in zip(table.fault_rec_mean, table.fault_rec_std)],
        "fit (s)": table.fit_s.map(lambda v: f"{v:.3f}"),
        "pred (µs/sample)": table.pred_us_per_sample.map(lambda v: f"{v:.2f}"),
        "size (KB)": table.size_kb.map(lambda v: f"{v:.1f}"),
    })
    print("\nStratified 5-fold CV on the 80 % training split (sorted by macro F1):")
    print(pretty.to_string(index=False))
    print(f"\nSaved raw numbers to {(TAB_DIR / 'quick_check_cv.csv').relative_to(ROOT)}")
    print("Note: RF, ExtraTrees, XGBoost and LightGBM use all CPU cores (n_jobs=-1); the other models run on one.")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"Total runtime: {time.perf_counter() - t0:.1f} s")
