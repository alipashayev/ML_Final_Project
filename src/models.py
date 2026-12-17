"""Model factories and cost measurement (size, complexity, latency, training time).

Cost protocol (identical for every model):
  * size        = bytes of joblib.dump(model) (uncompressed);
  * latency     = predict() on ONE row at a time, n_jobs=1 and all thread pools
                  limited to 1 thread, LATENCY_WARMUP untimed calls followed by
                  LATENCY_CALLS timed calls; median and p99 in microseconds;
  * throughput  = samples/s when predicting the whole test-sized batch at once (1 thread);
  * train time  = median of TRAIN_TIME_RUNS fits, once with 1 thread and once with all cores.
Latency is measured through the Python/scikit-learn API, so for small models it
is dominated by per-call framework overhead rather than by the model arithmetic.
"""

import io
import time
from typing import Any

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src import config as C

RS = C.RANDOM_STATE


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------
def make_rf(**params: Any) -> RandomForestClassifier:
    """Random forest with project defaults (n_jobs=1; parallelism happens at CV level)."""
    return RandomForestClassifier(**{"n_estimators": 200, "n_jobs": 1, "random_state": RS, **params})


def make_xgb(**params: Any) -> XGBClassifier:
    """XGBoost with project defaults."""
    return XGBClassifier(**{"n_jobs": 1, "random_state": RS, "eval_metric": "mlogloss", **params})


def make_dt(**params: Any) -> DecisionTreeClassifier:
    """Single CART decision tree."""
    return DecisionTreeClassifier(**{"random_state": RS, **params})


def base_models() -> dict[str, BaseEstimator]:
    """Models of the main comparison, default hyperparameters (as in phase 1).

    Scale-sensitive models carry a StandardScaler inside a Pipeline so the
    scaler is fit on training folds only.
    """
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "DecisionTree": make_dt(),
        "RandomForest": make_rf(),
        "XGBoost": make_xgb(),
        "LightGBM": LGBMClassifier(n_jobs=1, random_state=RS, verbose=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RS),
        "SVC (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
        "MLP (64,32)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=RS),
        ),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    }


# ---------------------------------------------------------------------------
# Threading helpers
# ---------------------------------------------------------------------------
def set_n_jobs(model: BaseEstimator, n_jobs: int) -> BaseEstimator:
    """Set every *n_jobs parameter of a model / pipeline in place and return it."""
    keys = [k for k in model.get_params() if k == "n_jobs" or k.endswith("__n_jobs")]
    if keys:
        model.set_params(**{k: n_jobs for k in keys})
    return model


def final_estimator(model: BaseEstimator) -> BaseEstimator:
    """Last step of a Pipeline, or the model itself."""
    return model.steps[-1][1] if isinstance(model, Pipeline) else model


# ---------------------------------------------------------------------------
# Size and complexity
# ---------------------------------------------------------------------------
def model_size_bytes(model: BaseEstimator) -> int:
    """Serialized size in bytes (joblib, no compression)."""
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes


def _sk_tree_stats(trees: list) -> tuple[int, int, int]:
    """(n_trees, total nodes, max depth) for a list of sklearn Tree objects."""
    return len(trees), int(sum(t.node_count for t in trees)), int(max(t.max_depth for t in trees))


def complexity(model: BaseEstimator) -> dict[str, float]:
    """Structural complexity: trees, total nodes, max depth and/or parameter count.

    For tree ensembles a 'node' is any split or leaf. For multiclass boosting
    the number of trees is n_rounds x n_classes (one tree per class per round).
    """
    est = final_estimator(model)
    out = {"n_trees": np.nan, "total_nodes": np.nan, "max_depth": np.nan, "n_params": np.nan}
    if isinstance(est, DecisionTreeClassifier):
        out.update(zip(["n_trees", "total_nodes", "max_depth"], _sk_tree_stats([est.tree_])))
    elif isinstance(est, RandomForestClassifier):
        out.update(zip(["n_trees", "total_nodes", "max_depth"], _sk_tree_stats([e.tree_ for e in est.estimators_])))
    elif isinstance(est, XGBClassifier):
        dump = est.get_booster().get_dump()
        # One line per node; leading tabs = depth of that node.
        depths = [len(line) - len(line.lstrip("\t")) for tree in dump for line in tree.splitlines() if line.strip()]
        out.update(n_trees=len(dump), total_nodes=len(depths), max_depth=max(depths))
    elif isinstance(est, LGBMClassifier):
        info = est.booster_.dump_model()["tree_info"]
        out.update(n_trees=len(info), total_nodes=sum(2 * t["num_leaves"] - 1 for t in info),
                   max_depth=max(_lgbm_depth(t["tree_structure"]) for t in info))
    elif isinstance(est, HistGradientBoostingClassifier):
        preds = [p for it in est._predictors for p in it]
        out.update(n_trees=len(preds), total_nodes=sum(len(p.nodes) for p in preds),
                   max_depth=max(p.get_max_depth() for p in preds))
    elif isinstance(est, LogisticRegression):
        out["n_params"] = est.coef_.size + est.intercept_.size
    elif isinstance(est, MLPClassifier):
        out["n_params"] = sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)
    elif isinstance(est, SVC):
        # Stored support vectors plus their dual coefficients and intercepts.
        out["n_params"] = est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size
    elif isinstance(est, KNeighborsClassifier):
        out["n_params"] = est._fit_X.size  # the whole training set is the model
    return out


def _lgbm_depth(node: dict, depth: int = 0) -> int:
    """Depth (in edges) of a LightGBM tree from its JSON structure."""
    if "left_child" not in node:
        return depth
    return max(_lgbm_depth(node["left_child"], depth + 1), _lgbm_depth(node["right_child"], depth + 1))


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def single_sample_latency(model: BaseEstimator, X: np.ndarray) -> dict[str, float]:
    """Median and p99 latency (µs) of predict() on one row, single-threaded."""
    set_n_jobs(model, 1)
    rows = [X[i % len(X)].reshape(1, -1) for i in range(C.LATENCY_WARMUP + C.LATENCY_CALLS)]
    times = np.empty(C.LATENCY_CALLS)
    with threadpool_limits(limits=1):
        for r in rows[: C.LATENCY_WARMUP]:
            model.predict(r)
        for i, r in enumerate(rows[C.LATENCY_WARMUP:]):
            t0 = time.perf_counter_ns()
            model.predict(r)
            times[i] = time.perf_counter_ns() - t0
    return {"latency_median_us": float(np.median(times) / 1e3), "latency_p99_us": float(np.percentile(times, 99) / 1e3)}


def batch_throughput(model: BaseEstimator, X: np.ndarray) -> float:
    """Samples per second for one predict() on the whole batch X, single-threaded (median of runs)."""
    set_n_jobs(model, 1)
    times = []
    with threadpool_limits(limits=1):
        model.predict(X)  # warm-up
        for _ in range(C.THROUGHPUT_RUNS):
            t0 = time.perf_counter()
            model.predict(X)
            times.append(time.perf_counter() - t0)
    return float(len(X) / np.median(times))


def training_time(model: BaseEstimator, X: np.ndarray, y: np.ndarray, all_cores: bool) -> float:
    """Median wall-clock fit time (s) over TRAIN_TIME_RUNS fits.

    all_cores=False: n_jobs=1 and every thread pool limited to 1 (fair comparison).
    all_cores=True : n_jobs=-1 and no thread limit (how fast it can train here).
    Models without a parallel implementation get the same setting in both cases.
    """
    times = []
    for _ in range(C.TRAIN_TIME_RUNS):
        m = set_n_jobs(clone(model), -1 if all_cores else 1)
        with threadpool_limits(limits=None if all_cores else 1):
            t0 = time.perf_counter()
            m.fit(X, y)
            times.append(time.perf_counter() - t0)
    return float(np.median(times))
